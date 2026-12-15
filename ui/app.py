"""Streamlit demo chat UI, memory inspector, and benchmark viewer talking strictly over HTTP."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

CATEGORIES = (
    "preference",
    "biographical",
    "relationship",
    "plan",
    "skill",
    "trivia",
    "other",
)
STATUSES = ("active", "superseded", "deleted", "archived")

_ACTION_COLORS = {
    "ADD": "green",
    "UPDATE": "blue",
    "SUPERSEDE": "orange",
    "DELETE": "red",
    "NOOP": "gray",
    "EDIT": "blue",
    "ARCHIVE": "violet",
    "RESTORE": "green",
}


class MemLayerAPIError(RuntimeError):
    """Raised when an HTTP call to the MemLayer API fails."""


class MemLayerAPIClient:
    """Thin HTTP client wrapping the MemLayer FastAPI endpoints via `httpx`."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        http_client: Any | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(base_url=self.base_url, timeout=timeout, trust_env=False)
        )

    def close(self) -> None:
        """Close the underlying `httpx` client if owned by this wrapper."""
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except Exception as exc:
            raise MemLayerAPIError(f"Connection error calling {method} {path}: {exc}") from exc

        if response.status_code >= 400:
            detail = response.text
            try:
                body = response.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except Exception:
                pass
            raise MemLayerAPIError(f"HTTP {response.status_code}: {detail}")

        return response.json()

    def health(self) -> dict[str, Any]:
        """Check API health via `GET /health`."""
        return dict(self._request("GET", "/health"))

    def list_users(self) -> list[str]:
        """Return known user namespaces via `GET /users`."""
        data = self._request("GET", "/users")
        return list(data.get("users", []))

    def chat(
        self,
        user_id: str,
        session_id: str,
        message: str,
        *,
        k: int = 8,
        include_history: bool | None = None,
    ) -> dict[str, Any]:
        """Send a chat turn via `POST /users/{user_id}/chat`."""
        payload: dict[str, Any] = {
            "session_id": session_id,
            "message": message,
            "k": k,
        }
        if include_history is not None:
            payload["include_history"] = include_history
        return dict(self._request("POST", f"/users/{user_id}/chat", json=payload))

    def list_memories(
        self,
        user_id: str,
        *,
        status: str | None = None,
        category: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        """List memories via `GET /users/{user_id}/memories`."""
        params: dict[str, str] = {}
        if status:
            params["status"] = status
        if category:
            params["category"] = category
        if q and q.strip():
            params["q"] = q.strip()
        data = self._request("GET", f"/users/{user_id}/memories", params=params)
        return list(data.get("memories", []))

    def get_memory_detail(self, user_id: str, memory_id: str) -> dict[str, Any]:
        """Fetch memory details and event history via `GET /users/{user_id}/memories/{id}`."""
        return dict(self._request("GET", f"/users/{user_id}/memories/{memory_id}"))

    def patch_memory(
        self,
        user_id: str,
        memory_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Edit memory fields via `PATCH /users/{user_id}/memories/{id}`."""
        return dict(
            self._request("PATCH", f"/users/{user_id}/memories/{memory_id}", json=payload)
        )

    def delete_memory(
        self,
        user_id: str,
        memory_id: str,
        *,
        hard: bool = False,
    ) -> dict[str, Any]:
        """Delete memory via `DELETE /users/{user_id}/memories/{id}`."""
        params = {"hard": "true"} if hard else {}
        return dict(
            self._request("DELETE", f"/users/{user_id}/memories/{memory_id}", params=params)
        )


def _badge_md(label: str) -> str:
    color = _ACTION_COLORS.get(label.upper(), "gray")
    return f":{color}[**{label.upper()}**]"


def load_latest_benchmark_report(
    reports_dir: Path | str = Path("reports"),
) -> tuple[Path, dict[str, Any], list[Path]] | None:
    """Load the newest benchmark JSON report and accompanying PNG charts if present."""
    root = Path(reports_dir)
    if not root.exists():
        return None

    candidates = [
        p
        for p in [*root.glob("*.json"), *root.glob("*/summary.json"), *root.glob("*/*.json")]
        if p.is_file()
    ]
    if not candidates:
        return None

    newest = max(candidates, key=lambda p: (p.stat().st_mtime, p.as_posix()))
    try:
        data = json.loads(newest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    chart_dir = newest.parent
    pngs = sorted(chart_dir.glob("*.png"))
    return newest, data, pngs


def _extract_benchmark_rows(report_data: dict[str, Any]) -> list[dict[str, Any]]:
    systems = report_data.get("systems")
    if isinstance(systems, dict):
        rows: list[dict[str, Any]] = []
        for name, metrics in systems.items():
            if isinstance(metrics, dict):
                rows.append({"system": name, **metrics})
        return rows
    if isinstance(systems, list):
        return [item for item in systems if isinstance(item, dict)]
    return []


def _get_client(api_url: str) -> MemLayerAPIClient:
    override = st.session_state.get("api_client_override")
    if override is not None:
        return override  # type: ignore[return-value]
    return MemLayerAPIClient(api_url)


def _init_session_state() -> None:
    if "known_users" not in st.session_state:
        st.session_state["known_users"] = ["demo"]
    if "active_user" not in st.session_state:
        st.session_state["active_user"] = "demo"
    if "session_counter" not in st.session_state:
        st.session_state["session_counter"] = 1
    if "active_session" not in st.session_state:
        st.session_state["active_session"] = "session-1"
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = {}


def _render_sidebar() -> tuple[MemLayerAPIClient, bool, str, str]:
    with st.sidebar:
        st.title("MemLayer")
        st.caption("Agent Memory Inspector & Demo")

        default_url = os.getenv("MEMLAYER_API_URL", "http://127.0.0.1:8000")
        api_url = st.text_input("API URL", value=default_url, key="api_url_input")
        client = _get_client(api_url)

        api_online = False
        try:
            health = client.health()
            if health.get("status") == "ok":
                api_online = True
                st.success("API online")
            else:
                st.warning(f"API status: {health}")
        except MemLayerAPIError as exc:
            st.error(f"API offline: {exc}")
            st.caption("Start with: `uvicorn memlayer.api:app --reload --port 8000`")

        remote_users: list[str] = []
        if api_online:
            try:
                remote_users = client.list_users()
            except MemLayerAPIError:
                remote_users = []

        merged_users = list(
            dict.fromkeys([*remote_users, *st.session_state["known_users"], "demo"])
        )
        st.session_state["known_users"] = merged_users

        current_user = st.session_state["active_user"]
        if current_user not in merged_users:
            current_user = merged_users[0]
            st.session_state["active_user"] = current_user

        selected_user = st.selectbox(
            "User namespace",
            options=merged_users,
            index=merged_users.index(current_user),
            key="user_picker",
        )
        st.session_state["active_user"] = selected_user

        with st.form("new_user_form", clear_on_submit=True):
            new_user = st.text_input("New user namespace", placeholder="e.g. alice")
            if st.form_submit_button("Create / switch user", width="stretch"):
                cleaned = new_user.strip()
                if cleaned:
                    if cleaned not in st.session_state["known_users"]:
                        st.session_state["known_users"].append(cleaned)
                    st.session_state["active_user"] = cleaned
                    st.session_state["selected_memory_id"] = None
                    st.rerun()

        st.divider()
        session_id = st.text_input(
            "Chat session ID",
            value=st.session_state["active_session"],
            key="session_id_input",
        )
        st.session_state["active_session"] = session_id or "session-1"
        if st.button("New chat session", width="stretch"):
            st.session_state["session_counter"] += 1
            st.session_state["active_session"] = f"session-{st.session_state['session_counter']}"
            st.rerun()

    return client, api_online, st.session_state["active_user"], st.session_state["active_session"]


def _render_assistant_extras(
    memories_used: list[dict[str, Any]],
    ingest_actions: list[dict[str, Any]],
) -> None:
    with st.expander(f"Memories used ({len(memories_used)})", expanded=False):
        if not memories_used:
            st.caption("No stored memories matched this query.")
        else:
            for item in memories_used:
                mem = item.get("memory", {})
                scores = item.get("scores", {})
                status = mem.get("status", "active")
                category = mem.get("category", "other")
                statement = mem.get("statement", "")
                score_val = float(item.get("score", 0.0))
                status_tag = f" [{status}]" if status != "active" else ""
                st.markdown(
                    f"- **[{category}]{status_tag}** {statement} "
                    f"(`score={score_val:.3f}` | sim={scores.get('similarity', 0.0):.2f}, "
                    f"rec={scores.get('recency', 0.0):.2f}, "
                    f"imp={scores.get('importance', 0.0):.2f}, "
                    f"kw={scores.get('keyword', 0.0):.2f})"
                )

    with st.expander(f"Memory changes ({len(ingest_actions)})", expanded=bool(ingest_actions)):
        if not ingest_actions:
            st.caption("No new facts stored or modified on this turn.")
        else:
            for act in ingest_actions:
                action_name = str(act.get("action", "NOOP"))
                fact = act.get("fact", {})
                slot = f"{fact.get('subject', 'user')}.{fact.get('attribute', '')}"
                val = fact.get("value", "")
                reason = act.get("reason", "")
                target = act.get("target_id")
                target_note = f" (target `{target[:8]}`)" if target else ""
                st.markdown(
                    f"- {_badge_md(action_name)} `{slot}` = `{val}`{target_note} — {reason}"
                )


def _render_chat_tab(
    client: MemLayerAPIClient,
    api_online: bool,
    user_id: str,
    session_id: str,
) -> None:
    st.subheader(f"Chat with `{user_id}`")
    history: list[dict[str, Any]] = st.session_state["chat_history"].setdefault(user_id, [])

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(
                    msg.get("memories_used", []),
                    msg.get("ingest_actions", []),
                )

    prompt = st.chat_input("Say something (e.g. 'I live in Mumbai' then 'I moved to Pune')...")
    if not prompt:
        return

    if not api_online:
        st.error("Cannot send message while the API is offline.")
        return

    with st.chat_message("user"):
        st.markdown(prompt)
    history.append({"role": "user", "content": prompt})

    try:
        response = client.chat(user_id, session_id, prompt)
    except MemLayerAPIError as exc:
        st.error(f"Chat request failed: {exc}")
        return

    reply = response.get("reply", "")
    memories_used = response.get("memories_used", [])
    ingest_actions = response.get("ingest_actions", [])

    with st.chat_message("assistant"):
        st.markdown(reply)
        _render_assistant_extras(memories_used, ingest_actions)

    history.append(
        {
            "role": "assistant",
            "content": reply,
            "memories_used": memories_used,
            "ingest_actions": ingest_actions,
        }
    )


def _render_inspector_tab(
    client: MemLayerAPIClient,
    api_online: bool,
    user_id: str,
) -> None:
    st.subheader(f"Memory Inspector — `{user_id}`")
    if not api_online:
        st.warning("Connect to the MemLayer API to inspect memories.")
        return

    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.6])
    with c1:
        show_inactive = st.toggle(
            "Show superseded/deleted",
            value=False,
            key="inspector_show_inactive",
        )
    with c2:
        status_options = ["all", *STATUSES] if show_inactive else ["active"]
        status_choice = st.selectbox("Status", options=status_options, key="inspector_status")
    with c3:
        category_choice = st.selectbox(
            "Category",
            options=["all", *CATEGORIES],
            key="inspector_category",
        )
    with c4:
        search_q = st.text_input(
            "Search",
            placeholder="Search statement, slot, or value...",
            key="inspector_search",
        )

    try:
        memories = client.list_memories(
            user_id,
            status=None if status_choice == "all" else status_choice,
            category=None if category_choice == "all" else category_choice,
            q=search_q or None,
        )
    except MemLayerAPIError as exc:
        st.error(f"Failed to load memories: {exc}")
        return

    if not memories:
        st.info("No memories match the current filters.")
        return

    table_rows = [
        {
            "status": m["status"],
            "subject": m["subject"],
            "attribute": m["attribute"],
            "value": m["value"],
            "category": m["category"],
            "importance": round(float(m["importance"]), 2),
            "statement": m["statement"],
            "updated_at": str(m["updated_at"])[:19],
            "id": m["id"],
        }
        for m in memories
    ]

    selection = st.dataframe(
        table_rows,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"inspector_table_{user_id}",
    )

    mem_ids = [m["id"] for m in memories]
    labels = {
        m["id"]: f"[{m['status']}] {m['subject']}.{m['attribute']} = {m['value']} ({m['id'][:8]})"
        for m in memories
    }

    selected_rows = []
    if selection is not None and hasattr(selection, "selection"):
        selected_rows = list(selection.selection.rows)
    if selected_rows:
        row_idx = selected_rows[0]
        if 0 <= row_idx < len(mem_ids):
            st.session_state["inspector_selected_id"] = mem_ids[row_idx]

    current_id = st.session_state.get("inspector_selected_id")
    if current_id not in mem_ids:
        current_id = mem_ids[0]
        st.session_state["inspector_selected_id"] = current_id

    chosen_id = st.selectbox(
        "Inspect memory",
        options=mem_ids,
        index=mem_ids.index(current_id),
        format_func=lambda mid: labels.get(mid, mid),
        key="inspector_select_memory",
    )
    st.session_state["inspector_selected_id"] = chosen_id

    try:
        detail = client.get_memory_detail(user_id, chosen_id)
    except MemLayerAPIError as exc:
        st.error(f"Failed to load memory detail: {exc}")
        return

    mem = detail["memory"]
    history = detail.get("history", [])

    st.divider()
    left, right = st.columns([1.1, 1.0])

    with left:
        st.markdown(f"#### Details (`{mem['id'][:12]}`)")
        st.markdown(
            f"**Status:** `{mem['status']}` · **Slot:** `{mem['subject']}.{mem['attribute']}` · "
            f"**Access count:** `{mem['access_count']}`"
        )
        valid_to = mem.get("valid_to") or "present"
        st.caption(f"Valid: {mem['valid_from']} -> {valid_to}")
        if mem.get("superseded_by"):
            st.caption(f"Superseded by: `{mem['superseded_by']}`")

        with st.form(f"edit_form_{chosen_id}"):
            new_value = st.text_input("Value", value=mem["value"])
            new_statement = st.text_area("Statement", value=mem["statement"], height=80)
            cat_idx = CATEGORIES.index(mem["category"]) if mem["category"] in CATEGORIES else 0
            new_category = st.selectbox("Category", options=list(CATEGORIES), index=cat_idx)
            new_importance = st.slider(
                "Importance",
                min_value=0.0,
                max_value=1.0,
                value=float(mem["importance"]),
                step=0.05,
            )
            edit_reason = st.text_input("Edit reason", value="edited via inspector")
            if st.form_submit_button("Save edits", type="primary", width="stretch"):
                try:
                    client.patch_memory(
                        user_id,
                        chosen_id,
                        {
                            "value": new_value,
                            "statement": new_statement,
                            "category": new_category,
                            "importance": new_importance,
                            "reason": edit_reason or "edited via inspector",
                        },
                    )
                    st.success("Memory updated.")
                    st.rerun()
                except MemLayerAPIError as exc:
                    st.error(f"Update failed: {exc}")

        del_c1, del_c2 = st.columns(2)
        with del_c1:
            if st.button("Soft delete", key=f"soft_del_{chosen_id}", width="stretch"):
                try:
                    client.delete_memory(user_id, chosen_id, hard=False)
                    st.success("Memory soft-deleted.")
                    st.rerun()
                except MemLayerAPIError as exc:
                    st.error(f"Soft delete failed: {exc}")
        with del_c2:
            confirm_hard = st.checkbox("Confirm permanent", key=f"confirm_hard_{chosen_id}")
            if st.button(
                "Hard delete",
                key=f"hard_del_{chosen_id}",
                disabled=not confirm_hard,
                width="stretch",
            ):
                try:
                    client.delete_memory(user_id, chosen_id, hard=True)
                    st.session_state["inspector_selected_id"] = None
                    st.success("Memory permanently deleted.")
                    st.rerun()
                except MemLayerAPIError as exc:
                    st.error(f"Hard delete failed: {exc}")

    with right:
        st.markdown("#### History Timeline")
        if not history:
            st.info("No history events recorded for this memory.")
        else:
            for ev in history:
                ev_name = str(ev.get("event", ""))
                ts = str(ev.get("created_at", ""))[:19]
                old_v = ev.get("old_value")
                new_v = ev.get("new_value")
                actor = ev.get("actor", "system")
                reason = ev.get("reason", "")
                transition = f"`{old_v}` -> `{new_v}`" if old_v is not None else f"`{new_v}`"
                st.markdown(
                    f"- {_badge_md(ev_name)} `{ts}` ({actor}) — {transition}"
                    + (f" — *{reason}*" if reason else "")
                )


def _render_benchmark_tab() -> None:
    st.subheader("Benchmark Summary")
    loaded = load_latest_benchmark_report(Path("reports"))
    if loaded is None:
        st.info(
            "No benchmark report JSON found in `reports/` yet. "
            "Run `python -m bench.run --out reports/` once Phase 8 is built to populate results."
        )
        return

    report_path, data, pngs = loaded
    st.caption(f"Loaded latest report: `{report_path}`")

    rows = _extract_benchmark_rows(data)
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
        numeric_cols = [
            col
            for col in ("accuracy", "llm_accuracy", "hit_at_k", "stale_rate", "abstention_accuracy")
            if all(isinstance(r.get(col), (int, float)) for r in rows)
        ]
        if numeric_cols and all("system" in r for r in rows):
            chart_rows = {
                col: {str(r["system"]): float(r[col]) for r in rows} for col in numeric_cols
            }
            st.bar_chart(chart_rows, width="stretch")
    else:
        st.json(data)

    for png in pngs:
        st.image(str(png), caption=png.name, width="stretch")

    with st.expander("Raw report JSON", expanded=False):
        st.json(data)


def main() -> None:
    """Render the MemLayer Streamlit application."""
    st.set_page_config(page_title="MemLayer — Agent Memory", layout="wide")
    _init_session_state()
    client, api_online, user_id, session_id = _render_sidebar()

    chat_tab, inspector_tab, benchmark_tab = st.tabs(["Chat", "Inspector", "Benchmark"])
    with chat_tab:
        _render_chat_tab(client, api_online, user_id, session_id)
    with inspector_tab:
        _render_inspector_tab(client, api_online, user_id)
    with benchmark_tab:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
