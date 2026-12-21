"""TravelCo Travel & Hospitality Intelligence Assistant - Databricks App (Task 12).

Streamlit chat UI over the deployed MLflow agent serving endpoint.
- Endpoint name is read from the app configuration (env var set in app.yaml).
- No tokens in code: the app authenticates with its own Databricks Apps
  service principal (injected automatically by the Apps runtime).
- Every response shows the answer, sources grouped by evidence type, the
  agents and tools used, and clear status / error messages.
"""
import os
import re
import time

import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError

st.set_page_config(page_title="TravelCo Travel Assistant", page_icon="\U0001f30d", layout="wide")

# ---- app configuration (no secrets / tokens here) -------------------------
ENDPOINT_NAME = os.getenv("SERVING_ENDPOINT_NAME", "travelco-travel-assistant")
QUERY_TIMEOUT_S = 120

EVIDENCE_GROUPS = {
    "POL": "Policy (internal documents)",
    "GLD": "Destination guidelines",
    "FAQ": "Customer FAQ",
}
CITATION_RE = re.compile(r"\[([A-Za-z]{3}-[A-Za-z0-9-]+)\s*\|\s*([^\]|]+?)\s*\|\s*([^\]]+?)\]")
UC_DATA_TOOLS = {"get_booking_summary", "get_payment_position", "dev.ai.get_booking_summary",
                 "dev.ai.get_payment_position"}


@st.cache_resource
def client() -> WorkspaceClient:
    # Databricks Apps injects the app service principal's OAuth credentials;
    # WorkspaceClient picks them up from the environment.
    return WorkspaceClient()


def _sources(content: str) -> dict:
    grouped = {}
    for doc_id, section, page in CITATION_RE.findall(content or ""):
        prefix = doc_id.split("-")[0].upper()
        label = EVIDENCE_GROUPS.get(prefix, "Other sources")
        grouped.setdefault(label, set()).add(f"{doc_id} | {section.strip()} | {page.strip()}")
    return {k: sorted(v) for k, v in grouped.items()}


def _ask(question: str) -> dict:
    out = {"content": "", "plan": [], "tool_calls": [], "sources": {},
           "status": "OK", "error": "", "latency_s": None}
    t0 = time.time()
    try:
        resp = client().serving_endpoints.query(
            name=ENDPOINT_NAME,
            inputs={"messages": [{"role": "user", "content": question}]},
        )
        pred = resp.predictions[0]
        payload = pred.as_dict() if hasattr(pred, "as_dict") else (pred if isinstance(pred, dict) else {"content": str(pred)})
        out["content"] = payload.get("content", "")
        out["plan"] = payload.get("plan", []) or []
        out["tool_calls"] = payload.get("tool_calls", []) or []
        out["sources"] = _sources(out["content"])
        out["latency_s"] = round(time.time() - t0, 1)
        if not out["content"]:
            out["status"] = "EMPTY_RESPONSE"
            out["error"] = "The endpoint returned an empty response."
    except DatabricksError as ex:
        code = getattr(ex, "error_code", "") or type(ex).__name__
        out["status"] = "ERROR"
        out["error"] = f"[{code}] {str(ex)[:400]}"
    except TimeoutError:
        out["status"] = "ERROR"
        out["error"] = f"Endpoint timed out after {QUERY_TIMEOUT_S}s. Please retry."
    except Exception as ex:  # noqa: BLE001 - surface any failure clearly in UI
        out["status"] = "ERROR"
        out["error"] = f"[{type(ex).__name__}] {str(ex)[:400]}"
    out["latency_s"] = round(time.time() - t0, 1)
    return out


def _render(out: dict) -> None:
    if out["status"] != "OK":
        st.error(f"**Status: {out['status']}** - {out['error']}")
        return
    st.markdown(out["content"] or "_(no answer)_")

    col_a, col_b = st.columns(2)
    with col_a:
        with st.expander("Sources by evidence type", expanded=bool(out["sources"])):
            if out["sources"]:
                for group, items in out["sources"].items():
                    st.markdown(f"**{group}** ({len(items)})")
                    for item in items:
                        st.markdown(f"- {item}")
            else:
                st.caption("No document citations in this answer.")
    with col_b:
        with st.expander("Agents and tools used", expanded=True):
            st.markdown("**Agents (plan):** " + (" \u2192 ".join(out["plan"]) or "-"))
            if out["tool_calls"]:
                for tc in out["tool_calls"]:
                    if isinstance(tc, dict):
                        st.markdown(f"- `{tc.get('tool', tc)}` - status: **{tc.get('status', '?')}**")
                    else:
                        st.markdown(f"- `{tc}`")
            else:
                st.caption("No tools used for this answer.")
            data_tools = [tc for tc in out["tool_calls"] if isinstance(tc, dict) and
                          str(tc.get("tool", "")).split(".")[-1] in UC_DATA_TOOLS]
            if data_tools:
                st.caption("Booking figures above come from TravelCo Unity Catalog data (read-only UC functions).")
    st.caption(f"status: {out['status']} | latency: {out['latency_s']} s | endpoint: `{ENDPOINT_NAME}`")


st.title("\U0001f30d TravelCo Travel & Hospitality Intelligence Assistant")
st.caption(f"Chat interface over the deployed agent serving endpoint **{ENDPOINT_NAME}** "
           "(policy Q&A, booking analytics, travel research).")

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    role = msg["role"]
    with st.chat_message(role):
        if role == "assistant":
            _render(msg["payload"])
        else:
            st.markdown(msg["content"])

if prompt := st.chat_input("Ask about TravelCo bookings, policies or destinations..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner(f"Querying endpoint {ENDPOINT_NAME}..."):
            out = _ask(prompt)
        _render(out)
    st.session_state.history.append({"role": "assistant", "content": out["content"], "payload": out})
