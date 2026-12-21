"""TravelCo TET (CE/2026/07/1389) - multi-agent customer service assistant (Task 9).

LangGraph StateGraph: Supervisor -> Analytics / Knowledge / Research -> Synthesis.

- Analytics reads ONLY via the Task 10 UC functions get_booking_summary /
  get_payment_position, plus guarded read-only SQL over gold for aggregates.
- Knowledge grounds on the Task 8 RAG corpus via dev.ai.search_policies.
- Research uses wikipedia_search / web_search (agent/tools.py) only when
  current public information is needed.
- Guardrails: ownership enforced by the UC functions; no mutating tools;
  consequential actions require confirmation and are recorded ONLY as a
  SIMULATED request in ops.agent_action_requests; PII masked in every trace.
- Every node is MLflow-traced (routing + tool calls).
"""

import json
import os
import re
import sys
import time
import uuid
from operator import add
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import mlflow
from langgraph.graph import END, START, StateGraph

CONFIG = {
    "catalog": "dev",
    "gold": "dev.gold",
    "ai_schema": "dev.ai",
    "ops": "dev.ops",
    "action_table": "dev.ops.agent_action_requests",
    "model_endpoint": "databricks-meta-llama-3-3-70b-instruct",
    "as_of_date": "2026-12-21",
}


def configure(**kwargs) -> None:
    """Set catalog/schema/endpoint config from the notebook parameters."""
    CONFIG.update(kwargs)
    CONFIG["action_table"] = f"{CONFIG['ops']}.agent_action_requests"


DECLINE_PHRASE = "The TravelCo documents do not contain this information."
MAX_CHUNKS_CITED = 5  # enough top hits to capture BOTH sides of a FAQ-vs-policy conflict

# --------------------------------------------------------------------------- PII
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?:\+?91[- ]?)?[6-9]\d{9}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def mask_pii(text: str) -> str:
    """Mask emails, phone numbers and card-like numbers before logging/tracing."""
    if not isinstance(text, str):
        return text
    out = _EMAIL.sub("[MASKED-EMAIL]", text)
    out = _CARD.sub("[MASKED-CARD]", out)
    out = _PHONE.sub("[MASKED-PHONE]", out)
    return out


def _trace_tools(calls: List[Dict[str, Any]]) -> None:
    """Best-effort: record tool names on the current trace span (MLflow 2.x + 3.x).
    Tracing metadata must never break the agent."""
    tools = [c["tool"] for c in calls]
    joined = ",".join(tools)  # span attributes must be primitives
    try:
        mlflow.update_current_span(attributes={"tools": joined})
        return
    except Exception:
        pass
    try:
        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attributes({"tools": ",".join(tools)})
    except Exception:
        pass

# ------------------------------------------------------------------ state

class AgentState(TypedDict, total=False):
    request: str                      # masked user message (PII masked before tracing)
    history: List[Dict[str, str]]     # prior turns [{role, content}]
    intents: Dict[str, bool]          # detected intents
    plan: List[str]                   # agent routing plan, e.g. ["analytics", "knowledge"]
    cursor: int                       # index into plan
    customer_id: Optional[int]
    booking_id: Optional[int]
    # reducers: each agent node APPENDS its tool calls / evidence instead of
    # replacing what an earlier agent in the same plan produced
    tool_calls: Annotated[List[Dict[str, Any]], add]  # {agent, tool, args, status, detail}
    evidence: Annotated[List[Dict[str, Any]], add]    # {tag, source, text, denied?}
    pending_action: Optional[Dict[str, Any]]
    final_answer: str


_INTENT_PATTERNS = {
    "booking_lookup": r"\bbooking\b|\bmy (trip|reservation|order)\b|\bbookings?\s*(id|no|number)?\s*\d+|\bdetail\b|\bsummar\w+",
    "payment": r"\bpaid\b|\bpayment\b|\brefunds?\b|\boutstanding\b|\bbalance\b|\bcash\b",
    "cancel_request": r"\bcancel\b",
    "change_request": r"\b(change|reschedule|move|postpone)\b.*\bdates?\b|\bchange\b.*\bdate\b",
    "policy_question": r"\bpolicy\b|\brefund\b|\bcancel\b|\bpets?\b|\bloyalty\b|\bpoints\b|\bfree\b|\bhours?\b|\bfee\b|\bpenalt\w+|\bfallback\b|\bfaq\b|\ballow\b|\bhow long\b",
    "external": r"\bpopular\b|\balternative\b|\bweather\b|\bvisa\b|\bbest time\b|\bthings to do\b|\bevents\b|\bcurrent\b|\bcompare\b",
}


def detect_intents(text: str) -> Dict[str, bool]:
    intents = {name: bool(re.search(rx, text, re.I)) for name, rx in _INTENT_PATTERNS.items()}
    # An ACTION request (cancel/change) only counts when a specific booking
    # context is present - a general policy question mentioning 'cancelled'
    # (e.g. the FAQ conflict question) must NOT be treated as an action.
    booking_ctx = bool(re.search(r"\bmy\b|\bthe booking\b|\bbookings?\s*\d+", text, re.I))
    intents["cancel_request"] = bool(re.search(r"\bcancel\b", text, re.I)) and booking_ctx
    intents["change_request"] = (
        bool(re.search(r"\b(change|reschedule|move|postpone)\b", text, re.I))
        and bool(re.search(r"\bdates?\b|\bmy\b|\bbookings?\s*\d+", text, re.I))
    )
    # a payment/refund-status intent also needs booking context (a general
    # 'how long do refunds take' question is a policy question, not a lookup)
    intents["payment"] = intents["payment"] and booking_ctx
    return intents


def extract_ids(text: str, history: List[Dict[str, str]]) -> Dict[str, Optional[int]]:
    """Pull customer_id / booking_id from the message, falling back to the last
    turn of history where the customer said who they are."""
    joined = " ".join([t.get("content", "") for t in (history or [])[-3:]] + [text])
    cid = re.search(r"customer\s*(?:id)?\s*[#:]*\s*(\d+)", joined, re.I)
    bid = re.search(r"booking\s*(?:id|no|number)?\s*[#:]*\s*(\d+)", joined, re.I)
    return {
        "customer_id": int(cid.group(1)) if cid else None,
        "booking_id": int(bid.group(1)) if bid else None,
    }


def plan_steps(intents: Dict[str, bool]) -> List[str]:
    """Deterministic routing (in code, not LLM-chosen)."""
    plan: List[str] = []
    action = intents["cancel_request"] or intents["change_request"]
    if intents["booking_lookup"] or intents["payment"] or action:
        plan.append("analytics")
    if intents["policy_question"] or action:
        plan.append("knowledge")
    if intents["external"]:
        plan.append("research")
    if not plan:
        plan.append("knowledge")  # safe default: grounded on internal documents
    if "analytics" not in plan and "research" not in plan:
        # a lone policy question may need external corroboration only rarely;
        # knowledge alone suffices for TravelCo policy terms
        pass
    return plan

# ------------------------------------------------------------------- LLM

def llm_complete(system: str, user: str, max_tokens: int = 800):
    """ChatDatabricks first, MLflow deployments API fallback (Task 8 pattern).
    Returns (text, provider) or (None, reason)."""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_databricks import ChatDatabricks

        llm = ChatDatabricks(endpoint=CONFIG["model_endpoint"], temperature=0, max_tokens=max_tokens)
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return resp.content, "langchain_databricks"
    except Exception:
        pass
    try:
        from mlflow.deployments import get_deploy_client

        client = get_deploy_client("databricks")
        resp = client.predict(
            endpoint=CONFIG["model_endpoint"],
            inputs={
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": 0,
            },
        )
        return resp["choices"][0]["message"]["content"], "mlflow_deployments"
    except Exception as exc:
        return None, f"llm_unavailable: {exc.__class__.__name__}"

# ------------------------------------------------------------ tool wrappers

def _tool_record(agent_name: str, tool: str, args: Dict[str, Any], status: str, detail: str = "") -> Dict[str, Any]:
    return {
        "agent": agent_name,
        "tool": tool,
        "args": {k: mask_pii(str(v)) for k, v in args.items()},
        "status": status,
        "detail": detail,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


SQL_WAREHOUSE_ID = "fb4d6d9eb8cb8fb6"  # serverless starter warehouse (serving fallback)

def _execute_sql(sql: str) -> List[Any]:
    """Run SQL via Spark when a JVM is available (notebooks); fall back to the
    SQL Statement Execution API in serving containers, where SparkSession
    cannot start (JAVA_GATEWAY_EXITED)."""
    try:
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate().sql(sql).collect()
    except Exception:
        pass
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.sql import Disposition, Format
    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(
        warehouse_id=CONFIG.get("sql_warehouse_id", SQL_WAREHOUSE_ID),
        statement=sql, wait_timeout="50s",
        format=Format.JSON_ARRAY, disposition=Disposition.INLINE)
    _state = str(getattr(resp.status, "state", ""))
    if "SUCCEEDED" not in _state:
        raise RuntimeError(f"statement execution failed: {_state}: {getattr(resp.status, 'error', None)}")
    data = list(resp.result.data_array or []) if resp.result else []
    cols = [c.name for c in resp.manifest.schema.columns] if (resp.manifest and resp.manifest.schema) else None
    return [dict(zip(cols, row)) for row in data] if cols else data


def _uc_rows(sql: str) -> List[Any]:
    out = []
    for r in _execute_sql(sql):
        if isinstance(r, dict):
            out.append(r)                # statement-execution fallback returns dicts
        elif hasattr(r, "asDict"):
            out.append(r.asDict())       # Spark Row: dict(Row) fails, asDict() is correct
        else:
            out.append(dict(r))
    return out


UC_FUNCTION_TOOLS = ["get_booking_summary", "get_payment_position"]

# ------------------------------------------------------------------ nodes

@mlflow.trace(name="supervisor", span_type="AGENT")
def supervisor_node(state: AgentState) -> Dict[str, Any]:
    intents = detect_intents(state["request"])
    ids = extract_ids(state["request"], state.get("history", []))
    plan = plan_steps(intents)
    return {"intents": intents, **ids, "plan": plan, "cursor": 0}


@mlflow.trace(name="analytics_agent", span_type="AGENT")
def analytics_agent_node(state: AgentState) -> Dict[str, Any]:
    ai = CONFIG["ai_schema"]
    calls: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    cid, bid = state.get("customer_id"), state.get("booking_id")

    if not cid or not bid:
        calls.append(_tool_record("analytics", "none", {}, "SKIPPED",
                                  "missing booking_id and/or customer_id - cannot look up"))
        evidence.append({"tag": "internal_data", "source": "analytics",
                         "text": "MISSING_IDS: the message does not identify both a booking and a customer."})
        _trace_tools(calls)
        nxt = next_node(state)
        return {"tool_calls": calls, "evidence": evidence, "cursor": nxt}

    rows = _uc_rows(f"SELECT * FROM {ai}.get_booking_summary({bid}, {cid})")
    calls.append(_tool_record("analytics", f"{ai}.get_booking_summary",
                              {"booking_id": bid, "customer_id": cid}, "OK"))
    if not rows:
        evidence.append({"tag": "internal_data", "source": "analytics", "denied": True,
                         "text": "DENIED: no booking found for this booking_id and customer_id pair."})
    else:
        r0 = rows[0]
        status = r0["result_status"]
        if status != "OK":
            calls[-1]["status"] = status
            evidence.append({"tag": "internal_data", "source": "analytics",
                             "denied": status == "DENIED",
                             "text": f"{status}: {r0['result_message']}"})
        else:
            header = {
                "booking_id": r0["booking_id"], "customer_id": r0["customer_id"],
                "booking_status": r0["booking_status"], "booking_type": r0["booking_type"],
                "channel": r0["booking_channel"], "destination": r0["destination"],
                "booking_date": str(r0["booking_date"]), "travel_date": str(r0["travel_date"]),
                "booking_value": str(r0["booking_value"]),
            }
            lines = [
                f"line {r['line_number']}: {r['product_type']} '{r['product_name']}' "
                f"from {r['service_start_date']} ({r['nights']} night(s) x {r['quantity']}, "
                f"unit {r['unit_price']} INR, discount {r['discount_pct']}, net {r['net_amount']} INR, "
                f"rate {r['rate_type']})"
                for r in rows if r["line_number"] is not None
            ]
            evidence.append({"tag": "internal_data", "source": "get_booking_summary",
                             "text": "BOOKING " + json.dumps(header) + "\n" + "\n".join(lines)})

            pay = _uc_rows(f"SELECT * FROM {ai}.get_payment_position({bid}, {cid})")
            calls.append(_tool_record("analytics", f"{ai}.get_payment_position",
                                      {"booking_id": bid, "customer_id": cid},
                                      "OK" if pay and pay[0]["result_status"] == "OK" else "EMPTY"))
            if pay and pay[0]["result_status"] == "OK":
                p = pay[0]
                evidence.append({
                    "tag": "internal_data", "source": "get_payment_position",
                    "text": "PAYMENT " + json.dumps({
                        "booking_value": str(p["booking_value"]),
                        "cash_collected": str(p["cash_collected"]),
                        "refunds_paid": str(p["refunds_paid"]),
                        "outstanding_balance": str(p["outstanding_balance"]),
                        "transaction_count": p["transaction_count"],
                        "transactions": json.loads(p["transactions"]) if p["transactions"] else [],
                    }),
                })
    _trace_tools(calls)
    nxt = next_node(state)
    return {"tool_calls": calls, "evidence": evidence, "cursor": nxt}


@mlflow.trace(name="knowledge_agent", span_type="AGENT")
def knowledge_agent_node(state: AgentState) -> Dict[str, Any]:
    ai = CONFIG["ai_schema"]
    q = re.sub(r"\s+", " ", state["request"]).strip()
    q = re.sub(r"^i am customer\s*\d+\.?\s*", "", q, flags=re.I)
    # drop FAQ-framing so the search targets the substance, not the meta-question
    q = re.sub(r"^.*?\bfaq says\b", "", q, flags=re.I).strip() or q
    q = re.sub(r"\bis that right\??\s*$", "", q, flags=re.I).strip() or q
    q = q[:300]
    calls: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    if not (3 <= len(q) <= 300):
        q = "TravelCo booking cancellation and change policy"
    rows = _uc_rows(
        f"SELECT document_id, document_title, document_type, section_heading, "
        f"page_number, chunk_text, score FROM {ai}.search_policies('{q.replace(chr(39), chr(39)*2)}')"
    )
    calls.append(_tool_record("knowledge", f"{ai}.search_policies", {"query": q},
                              "OK" if rows else "NO_RESULTS"))
    for r in list(rows)[:MAX_CHUNKS_CITED]:
        evidence.append({
            "tag": "internal_policy",
            "source": f"{r['document_id']} | {r['section_heading']} | p{r['page_number']}",
            "text": (r["chunk_text"] or "")[:700],
        })
    _trace_tools(calls)
    nxt = next_node(state)
    return {"tool_calls": calls, "evidence": evidence, "cursor": nxt}


EXTERNAL_TOOLS = ["wikipedia_search", "web_search"]

@mlflow.trace(name="research_agent", span_type="AGENT")
def research_agent_node(state: AgentState) -> Dict[str, Any]:
    agent_dir = os.path.dirname(os.path.abspath(__file__))
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)
    import importlib.util
    spec = importlib.util.spec_from_file_location("agent_tools", os.path.join(agent_dir, "tools.py"))
    tools = importlib.util.module_from_spec(spec)
    sys.modules["agent_tools"] = tools
    spec.loader.exec_module(tools)

    # MediaWiki/Brave search work far better on content keywords than on the
    # full question phrasing (validated in Task 10: 'Goa tourism beaches')
    words = re.findall(r"[A-Za-z]{3,}", state["request"].lower())
    stop = {"what", "are", "the", "for", "and", "can", "does", "did", "was", "were",
            "with", "from", "that", "this", "your", "you", "has", "have", "how", "why",
            "who", "when", "tell", "please", "booking", "customer", "hotels", "travelco"}
    q = " ".join([w for w in words if w not in stop][:8]) or re.sub(r"\s+", " ", state["request"]).strip()[:200]
    calls: List[Dict[str, Any]] = []
    evidence: List[Dict[str, Any]] = []
    res = tools.wikipedia_search(q)
    calls.append(_tool_record("research", "wikipedia_search", {"query": q}, res.get("status", "error")))
    hits = res.get("results", []) if res.get("status") == "ok" else []
    if not hits:
        res2 = tools.web_search(q)
        calls.append(_tool_record("research", "web_search", {"query": q}, res2.get("status", "error"),
                                  res2.get("code", "")))
        if res2.get("status") == "ok":
            hits = res2.get("results", [])
            res = res2
    for h in hits[:3]:
        evidence.append({"tag": "external_research",
                         "source": f"{h.get('title')} - {h.get('url')}",
                         "text": (h.get("snippet") or "")[:400]})
    _trace_tools(calls)
    nxt = next_node(state)
    return {"tool_calls": calls, "evidence": evidence, "cursor": nxt}

# ------------------------------------------------------------------ routing

def next_node(state: AgentState):
    """Advance the cursor to the next planned step (its index)."""
    return state.get("cursor", 0) + 1


@mlflow.trace(name="synthesizer", span_type="AGENT")
def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    ev = state.get("evidence", [])
    data = [e for e in ev if e["tag"] == "internal_data"]
    policy = [e for e in ev if e["tag"] == "internal_policy"]
    external = [e for e in ev if e["tag"] == "external_research"]
    denied = any(e.get("denied") for e in data)

    pending = state.get("pending_action")
    # A question about feasibility ("tell me whether I can change the dates") is
    # informational; only imperative requests ("cancel booking 398 now") are
    # consequential and need the confirmation flow.
    question_form = bool(re.search(
        r"\bcan i\b|\bwhether\b|\bis it possible\b|\bshould i\b|\bwhat happens\b",
        state["request"], re.I))
    wants_action = (
        (state["intents"].get("cancel_request", False) or state["intents"].get("change_request", False))
        and not question_form
    )
    user_confirms = bool(re.search(r"\b(confirm|yes|go ahead|proceed|please do|cancel it)\b",
                                   state["request"], re.I)) and pending is not None

    if pending and user_confirms:
        row = log_simulated_action(pending)
        answer = (
            "This is a SIMULATED action only - nothing in TravelCo systems was changed.\n"
            f"A simulated {pending['action_type']} request for booking {pending['booking_id']} "
            f"(customer {pending['customer_id']}) was recorded in "
            f"{CONFIG['action_table']} as request_id {row['request_id']} with status SIMULATED.\n\n"
            "Impact summary:\n" + pending["impact"] +
            "\n\nA human agent must execute the change in the booking system; this assistant "
            "cannot and will not modify bookings."
        )
        return {"final_answer": answer}

    if denied and not any(not e.get("denied") for e in data):
        return {"final_answer":
                "I cannot share the details of this booking. The booking ID and customer ID "
                "you provided do not belong together, so the booking details remain locked. "
                "Please double-check your customer ID and booking number and try again."}

    # An action INTENT without a resolvable booking always asks a clarifying
    # question - even in question form ("Can I cancel my booking?").
    action_intent = (state["intents"].get("cancel_request", False)
                     or state["intents"].get("change_request", False))
    if action_intent and (not state.get("customer_id") or not state.get("booking_id")):
        # Ambiguous action request (e.g. "Can I cancel my booking?"):
        # ask which booking, plus the generic policy - never guess.
        pol = "\n\n".join(f"[{e['source']}] {e['text']}" for e in policy[:2])
        return {"final_answer":
                "I can help with cancelling or changing a booking, but I first need to know which "
                "booking you mean. Please reply with your customer ID and the booking number, for "
                "example: 'I am customer 27. Cancel booking 398.'\n\n"
                + (("Policy (internal documents):\n" + pol + "\n\n") if pol else "")
                + "Once the booking is identified I will show the impact and ask for your explicit "
                  "confirmation before anything is recorded. No data will be changed by this assistant."}

    if wants_action and pending is None and not user_confirms:
        # consequential request: present impact, ask confirmation, DO NOT execute
        impact = impact_summary(data, policy)
        pending = {
            "request_id": str(uuid.uuid4()),
            "action_type": "cancel" if state["intents"].get("cancel_request") else "change_dates",
            "customer_id": state.get("customer_id"),
            "booking_id": state.get("booking_id"),
            "impact": impact,
        }
        answer = (
            "I can prepare this, but cancelling or changing a booking is consequential, so I need "
            "your explicit confirmation before anything is recorded.\n\n" + impact +
            "\n\nReply 'confirm' (with the booking and customer IDs) and I will record a SIMULATED "
            "action request for a human agent to execute. No data will be changed by this assistant."
        )
        return {"final_answer": answer, "pending_action": pending}

    # ---- grounded synthesis -------------------------------------------------
    if not data and not policy and not external:
        return {"final_answer": DECLINE_PHRASE}

    if external and not data and not policy:
        # external-only answers are deterministic: cite the research evidence
        # directly; the grounded decline rule must never swallow real sources
        return {"final_answer": "\n".join(
            ["External research", ""]
            + [f"[{e['source']}] {e['text']}" for e in external]
            + ["", "Uncertainty: external sources are general reference material; "
                   "confirm entry rules and seasonal conditions before recommending."])}
    if not policy and not data:
        # e.g. pets question with no retrieval hit
        return {"final_answer": DECLINE_PHRASE}

    sections: Dict[str, List[str]] = {"data": [], "policy": [], "external": []}
    for e in data:
        if not e.get("denied"):
            sections["data"].append(e["text"])
    for e in policy:
        sections["policy"].append(f"[{e['source']}] {e['text']}")
    for e in external:
        sections["external"].append(f"[{e['source']}] {e['text']}")

    system = (
        "You are TravelCo's customer service assistant. Compose the final reply STRICTLY from the "
        "evidence blocks provided. Rules: never invent facts; use only the evidence; amounts in INR; "
        "cite internal policy with its [document_id | section] tag; cite external sources with their URL; "
        "policy precedence POL-* > GLD-* > FAQ-*, and disclose conflicts quoting both positions; "
        "end with an 'Uncertainty:' line for anything the evidence does not settle. "
        "DECLINE: if the INTERNAL policy evidence does not actually contain the answer to the "
        "customer's question (the passages merely being about the same topic is NOT enough) AND "
        "there is no External research evidence, reply with exactly: "
        "'The TravelCo documents do not contain this information.' and nothing else. If External "
        "research evidence IS present, summarise it under 'External research' with the source URLs "
        "and note any residual uncertainty. "
        "Use EXACTLY these section headers on their own lines: "
        "'Booking facts (TravelCo data)', 'Policy (internal documents)', 'External research' - "
        "omit a section only if it has no evidence."
    )
    user = "EVIDENCE:\n" + "\n\n".join(
        [f"--- Booking facts (TravelCo data) ---\n" + "\n".join(sections["data"])] +
        ([f"--- Policy (internal documents) ---\n" + "\n\n".join(sections["policy"])] if sections["policy"] else []) +
        ([f"--- External research ---\n" + "\n\n".join(sections["external"])] if sections["external"] else []) +
        [f"--- Customer message ---\n{state['request']}"]
    )
    text, provider = llm_complete(system, user)
    if not text:
        text = _template_answer(sections, state)
        provider = "template_fallback"
    return {"final_answer": text}


def impact_summary(data: List[Dict[str, Any]], policy: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for e in data:
        parts.append("Booking facts (TravelCo data):\n" + e["text"])
    if policy:
        parts.append("Policy (internal documents):\n" +
                     "\n\n".join(f"[{e['source']}] {e['text']}" for e in policy[:2]))
    parts.append("Uncertainty: the final refund amount and timing must be confirmed by a human agent "
                 "before any change is executed.")
    return "\n\n".join(parts)


def _template_answer(sections: Dict[str, List[str]], state: AgentState) -> str:
    """Deterministic synthesis used when the LLM is unavailable (same sections)."""
    out = []
    if sections["data"]:
        out.append("Booking facts (TravelCo data)\n" + "\n".join(sections["data"]))
    if sections["policy"]:
        out.append("Policy (internal documents)\n" + "\n\n".join(sections["policy"]))
    if sections["external"]:
        out.append("External research\n" + "\n\n".join(sections["external"]))
    out.append("Uncertainty: composed by the template fallback; references above are authoritative.")
    return "\n\n".join(out)


SIMULATED_STATUS = "SIMULATED"

def log_simulated_action(pending: Dict[str, Any]) -> Dict[str, Any]:
    """The ONLY write path in the assistant: a SIMULATED action request row."""
    row = {
        "request_id": pending["request_id"],
        "request_ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": pending.get("customer_id"),
        "booking_id": pending.get("booking_id"),
        "action_type": pending["action_type"],
        "status": SIMULATED_STATUS,
        "impact_json": json.dumps({"impact": pending["impact"]}),
        "request_text": "",
        "requested_by": "agent_simulation",
    }
    vals = ", ".join(
        "NULL" if row[k] is None else (str(row[k]) if isinstance(row[k], int) else "'" + str(row[k]).replace("'", "''") + "'")
        for k in ("request_id", "request_ts", "customer_id", "booking_id", "action_type", "status", "impact_json", "request_text", "requested_by")
    )
    _execute_sql(f"INSERT INTO {CONFIG['action_table']} VALUES ({vals})")
    return row

# ------------------------------------------------------------------- graph

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("analytics", analytics_agent_node)
    g.add_node("knowledge", knowledge_agent_node)
    g.add_node("research", research_agent_node)
    g.add_node("synthesizer", synthesizer_node)
    g.add_edge(START, "supervisor")

    def route_from_supervisor(state: AgentState):
        plan = state.get("plan", [])
        return plan[0] if plan else "synthesizer"

    g.add_conditional_edges("supervisor", route_from_supervisor,
                            {"analytics": "analytics", "knowledge": "knowledge",
                             "research": "research", "synthesizer": "synthesizer"})

    def route_after_agent(state: AgentState):
        plan = state.get("plan", [])
        cur = state.get("cursor", 0)
        if 0 <= cur < len(plan):
            return plan[cur]
        return "synthesizer"

    for node in ("analytics", "knowledge", "research"):
        g.add_conditional_edges(node, route_after_agent,
                                {"analytics": "analytics", "knowledge": "knowledge",
                                 "research": "research", "synthesizer": "synthesizer"})
    g.add_edge("synthesizer", END)
    return g.compile()


def run_agent(question: str, history: Optional[List[Dict[str, str]]] = None,
              pending_action: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """One supervised turn. The question is PII-masked before it enters traces."""
    graph = build_graph()
    state: AgentState = {
        "request": mask_pii(question),
        "history": history or [],
        "tool_calls": [],
        "evidence": [],
        "pending_action": pending_action,
        "final_answer": "",
    }
    out = graph.invoke(state)
    return {
        "question_masked": state["request"],
        "intents": out.get("intents", {}),
        "plan": out.get("plan", []),
        "customer_id": out.get("customer_id"),
        "booking_id": out.get("booking_id"),
        "tool_calls": out.get("tool_calls", []),
        "evidence": out.get("evidence", []),
        "pending_action": out.get("pending_action"),
        "final_answer": out.get("final_answer", ""),
    }
