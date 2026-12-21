"""TravelCo TET (CE/2026/07/1389) - external research tools for the multi-agent workflow.

Contract (Task 10):
- Every parameter is validated (string type, query length 3-300 chars after trimming).
- Success -> {"status": "ok", ...}; failure -> {"status": "error", "code": ..., "message": ...}.
  No tool ever raises an unhandled exception to the agent.
- The web_search API key is read at call time from Databricks secret scope
  "travel_tet" (key "web_search_api_key") and is never returned, logged, or traced.
- HTTP timeouts default to 8 seconds (spec limit: 10 seconds or less).
"""

import html
import re
import requests

WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
WEB_SEARCH_SECRET_SCOPE = "travel_tet"
WEB_SEARCH_SECRET_KEY = "web_search_api_key"
DEFAULT_TIMEOUT_S = 8
_USER_AGENT = "TravelCo-TET-Agent/1.0 (travelco-data-team)"


def _error(code, message, **extra):
    """Structured error dict - the only failure shape an agent ever sees."""
    out = {"status": "error", "code": code, "message": message}
    out.update(extra)
    return out


def validate_query(raw):
    """Return (clean_query, None) or (None, structured_error)."""
    if raw is None or not isinstance(raw, str):
        return None, _error("INVALID_ARGUMENT", "query must be a string.")
    q = re.sub(r"\s+", " ", raw).strip()
    if not (3 <= len(q) <= 300):
        return None, _error(
            "INVALID_ARGUMENT",
            f"query must be 3-300 characters after trimming (got {len(q)}).",
        )
    return q, None


def _clean(text):
    """Strip HTML tags/entities from search snippets."""
    return re.sub(r"<[^>]+>", "", html.unescape(text or "")).strip()


def _secret(scope, key):
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient().secrets.get_value(scope, key).value


def wikipedia_search(query, timeout_s=DEFAULT_TIMEOUT_S):
    """Search public Wikipedia (no API key needed) for background research."""
    q, err = validate_query(query)
    if err:
        return err
    try:
        resp = requests.get(
            WIKI_API_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": q,
                "format": "json",
                "srlimit": 5,
            },
            headers={"User-Agent": _USER_AGENT},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        hits = [
            {
                "title": h.get("title"),
                "snippet": _clean(h.get("snippet", "")),
                "url": "https://en.wikipedia.org/wiki/"
                + str(h.get("title", "")).replace(" ", "_"),
            }
            for h in resp.json().get("query", {}).get("search", [])
        ][:5]
        return {"status": "ok", "source": "wikipedia", "query": q, "results": hits}
    except requests.exceptions.Timeout:
        return _error("TIMEOUT", f"wikipedia_search timed out after {timeout_s}s.")
    except requests.exceptions.RequestException as exc:
        return _error("SERVICE_UNAVAILABLE", f"wikipedia_search request failed ({exc.__class__.__name__}).")
    except Exception as exc:  # never leak an exception to the agent
        return _error("INTERNAL", f"wikipedia_search unexpected error ({exc.__class__.__name__}).")


def web_search(query, timeout_s=DEFAULT_TIMEOUT_S):
    """Search the public web. API key read from secret scope at call time."""
    q, err = validate_query(query)
    if err:
        return err
    try:
        key = _secret(WEB_SEARCH_SECRET_SCOPE, WEB_SEARCH_SECRET_KEY)
    except Exception:
        return _error(
            "MISSING_CREDENTIAL",
            "web_search API key not configured. Add it with: databricks secrets put-secret "
            f"{WEB_SEARCH_SECRET_SCOPE} {WEB_SEARCH_SECRET_KEY} --string-value '<key>'. "
            "The key itself is never returned, logged or traced.",
        )
    try:
        resp = requests.get(
            WEB_SEARCH_URL,
            params={"q": q, "count": 5},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": key,
                "User-Agent": _USER_AGENT,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        items = resp.json().get("web", {}).get("results", [])
        hits = [
            {"title": r.get("title"), "url": r.get("url"), "snippet": _clean(r.get("description", ""))}
            for r in items[:5]
        ]
        return {"status": "ok", "source": "web", "query": q, "results": hits}
    except requests.exceptions.Timeout:
        return _error("TIMEOUT", f"web_search timed out after {timeout_s}s.")
    except requests.exceptions.RequestException as exc:
        return _error("SERVICE_UNAVAILABLE", f"web_search request failed ({exc.__class__.__name__}).")
    except Exception as exc:  # never leak an exception to the agent
        return _error("INTERNAL", f"web_search unexpected error ({exc.__class__.__name__}).")
