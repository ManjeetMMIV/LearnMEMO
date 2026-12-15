"""Streamlit demo chat UI, memory inspector, and benchmark viewer talking strictly over HTTP."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
    "ACTIVE": "green",
    "UPDATE": "blue",
    "SUPERSEDE": "orange",
    "SUPERSEDED": "orange",
    "DELETE": "red",
    "DELETED": "red",
    "NOOP": "gray",
    "EDIT": "blue",
    "ARCHIVE": "violet",
    "ARCHIVED": "violet",
    "RESTORE": "green",
}
_STARTER_PROMPTS = (
    "Where do I live and work right now?",
    "Where did I live before Pune?",
    "I switched my editor from VS Code to Neovim.",
)


class MemLayerAPIError(RuntimeError):
    """Raised when an HTTP call to the MemLayer API fails."""


def _normalize_api_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return "http://127.0.0.1:8000"
    if "://" not in cleaned:
        return f"http://{cleaned}"
    return cleaned


def _same_origin(url_a: str, url_b: str) -> bool:
    pa = urlparse(_normalize_api_url(url_a))
    pb = urlparse(_normalize_api_url(url_b))
    return (
        pa.scheme.lower() == pb.scheme.lower()
        and pa.netloc.lower() == pb.netloc.lower()
        and pa.path.rstrip("/") == pb.path.rstrip("/")
    )


class MemLayerAPIClient:
    """Thin HTTP client wrapping the MemLayer FastAPI endpoints via `httpx`."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: str | None = None,
        http_client: Any | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = _normalize_api_url(base_url)
        resolved_key = (
            os.getenv("MEMLAYER_API_KEY", "") if api_key is None else api_key
        ).strip()
        self.api_key = resolved_key
        self._owns_client = http_client is None
        headers = {"X-API-Key": self.api_key} if self.api_key else None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self.base_url,
                headers=headers,
                timeout=timeout,
                trust_env=False,
            )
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

    def run_decay(
        self, user_id: str, *, now: datetime | None = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """Run a decay pass via `POST /users/{user_id}/maintenance/decay`."""
        payload: dict[str, Any] = {"dry_run": dry_run}
        if now is not None:
            payload["now"] = now.isoformat()
        return dict(self._request("POST", f"/users/{user_id}/maintenance/decay", json=payload))

    def restore_memory(self, user_id: str, memory_id: str) -> dict[str, Any]:
        """Restore an archived memory via `POST /users/{user_id}/memories/{id}/restore`."""
        return dict(
            self._request(
                "POST",
                f"/users/{user_id}/memories/{memory_id}/restore",
                json={"reason": "restored via inspector"},
            )
        )

    def get_stats(self, user_id: str) -> dict[str, Any]:
        """Fetch namespace counts via `GET /users/{user_id}/stats`."""
        return dict(self._request("GET", f"/users/{user_id}/stats"))

    def delete_namespace(self, user_id: str) -> dict[str, Any]:
        """Delete a whole namespace via `DELETE /users/{user_id}?confirm=<user_id>`."""
        return dict(self._request("DELETE", f"/users/{user_id}", params={"confirm": user_id}))

    def export_user(
        self, user_id: str, *, include_turns: bool = True, include_deleted: bool = False
    ) -> dict[str, Any]:
        """Export a namespace as versioned JSON via `GET /users/{user_id}/export`."""
        params = {
            "include_turns": str(include_turns).lower(),
            "include_deleted": str(include_deleted).lower(),
        }
        return dict(self._request("GET", f"/users/{user_id}/export", params=params))

    def import_user(
        self, user_id: str, bundle: dict[str, Any], *, mode: str = "merge"
    ) -> dict[str, Any]:
        """Import an export file via `POST /users/{user_id}/import?mode=merge|replace`."""
        return dict(
            self._request(
                "POST", f"/users/{user_id}/import", params={"mode": mode}, json=bundle
            )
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

    # Only benchmark summaries count (they have a "systems" table); other JSON written next to
    # them, such as decay_check.json, is ignored. Order by the run timestamp recorded in the
    # summary, since file times are meaningless after a fresh git clone.
    reports: list[tuple[tuple[str, float, str], Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for path in [*root.glob("*.json"), *root.glob("*/summary.json"), *root.glob("*/*.json")]:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("systems"), dict):
            continue
        key = (str(data.get("timestamp", "")), path.stat().st_mtime, path.as_posix())
        reports.append((key, path, data))
    if not reports:
        return None

    _key, newest, data = max(reports, key=lambda item: item[0])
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


def _get_client(api_url: str, api_key: str = "") -> MemLayerAPIClient:
    override = st.session_state.get("api_client_override")
    if override is not None:
        return override  # type: ignore[return-value]
    return MemLayerAPIClient(api_url, api_key=api_key)


def _init_session_state() -> None:
    default_user = os.getenv("MEMLAYER_DEFAULT_USER", "demo").strip() or "demo"
    if "known_users" not in st.session_state:
        st.session_state["known_users"] = [default_user]
    if "active_user" not in st.session_state:
        st.session_state["active_user"] = default_user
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
        st.divider()
        st.caption("CONNECTION")

        default_url = _normalize_api_url(os.getenv("MEMLAYER_API_URL", "http://127.0.0.1:8000"))
        lock_api_url = os.getenv("MEMLAYER_LOCK_API_URL", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        server_key = os.getenv("MEMLAYER_API_KEY", "").strip()
        if lock_api_url:
            api_url = default_url
            st.caption("Connected to configured backend API")
        else:
            api_url = _normalize_api_url(
                st.text_input("API URL", value=default_url, key="api_url_input")
            )

        # Scope the server-side MEMLAYER_API_KEY strictly to the configured default backend URL
        # so editing the URL in a shared browser session can never forward the secret elsewhere.
        using_server_target = _same_origin(api_url, default_url)
        if using_server_target and server_key:
            effective_key = server_key
        else:
            effective_key = st.text_input(
                "API Key (if protected)",
                value="",
                type="password",
                key="manual_api_key_input",
            ).strip()

        client = _get_client(api_url, api_key=effective_key)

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
            except MemLayerAPIError as exc:
                remote_users = []
                if "HTTP 401" in str(exc):
                    api_online = False
                    st.warning("API requires a valid key — set `MEMLAYER_API_KEY` or enter it.")

        merged_users = list(
            dict.fromkeys([*remote_users, *st.session_state["known_users"], "demo"])
        )
        st.session_state["known_users"] = merged_users

        current_user = st.session_state["active_user"]
        if current_user not in merged_users:
            current_user = merged_users[0]
            st.session_state["active_user"] = current_user

        st.divider()
        st.caption("NAMESPACE")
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
        st.caption("CHAT SESSION")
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
                status = str(mem.get("status", "active"))
                category = str(mem.get("category", "other"))
                statement = str(mem.get("statement", ""))
                valid_from = str(mem.get("valid_from", ""))[:10]
                score_val = min(max(float(item.get("score", 0.0)), 0.0), 1.0)
                with st.container(border=True):
                    badge = f"{_badge_md(status)} " if status != "active" else ""
                    date_note = f" *(as of {valid_from})*" if valid_from else ""
                    st.markdown(f"{badge}**[{category}]** {statement}{date_note}")
                    st.progress(
                        score_val,
                        text=(
                            f"Score {score_val:.3f}  |  "
                            f"sim {scores.get('similarity', 0.0):.2f} · "
                            f"rec {scores.get('recency', 0.0):.2f} · "
                            f"imp {scores.get('importance', 0.0):.2f} · "
                            f"kw {scores.get('keyword', 0.0):.2f}"
                        ),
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
                target_note = f" · target `{target[:8]}`" if target else ""
                with st.container(border=True):
                    st.markdown(f"{_badge_md(action_name)} `{slot}` = `{val}`{target_note}")
                    if reason:
                        st.caption(reason)


def _submit_chat_turn(
    client: MemLayerAPIClient,
    api_online: bool,
    user_id: str,
    session_id: str,
    prompt: str,
    history: list[dict[str, Any]],
) -> None:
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


def _render_chat_tab(
    client: MemLayerAPIClient,
    api_online: bool,
    user_id: str,
    session_id: str,
) -> None:
    st.subheader(f"Chat with `{user_id}`")
    history: list[dict[str, Any]] = st.session_state["chat_history"].setdefault(user_id, [])

    selected_starter: str | None = None
    if not history:
        with st.container(border=True):
            st.markdown(
                "**Try a turn or question below.** Watch recalled memories and live "
                "reconciliation actions (`ADD`, `SUPERSEDE`, `UPDATE`, `DELETE`) appear "
                "under every reply."
            )
            cols = st.columns(len(_STARTER_PROMPTS))
            for idx, (col, sample) in enumerate(zip(cols, _STARTER_PROMPTS, strict=True)):
                with col:
                    if st.button(
                        sample,
                        key=f"chat_starter_{user_id}_{idx}",
                        disabled=not api_online,
                        width="stretch",
                    ):
                        selected_starter = sample

    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(
                    msg.get("memories_used", []),
                    msg.get("ingest_actions", []),
                )

    prompt = st.chat_input("Say something (e.g. 'I live in Mumbai' then 'I moved to Pune')...")
    active_prompt = prompt or selected_starter
    if not active_prompt:
        return

    _submit_chat_turn(client, api_online, user_id, session_id, active_prompt, history)


def _render_decay_panel(client: MemLayerAPIClient, user_id: str) -> None:
    with st.expander("Decay: archive stale trivia (simulate time)", expanded=False):
        st.caption(
            "Strength = importance x 0.5^(days since last use / half-life), boosted by use. "
            "Memories below the threshold are archived (never deleted) and can be restored. "
            "Preferences, biographical facts, relationships and skills never decay."
        )
        d1, d2, d3 = st.columns([1.2, 1.0, 1.0])
        with d1:
            days_ahead = st.number_input(
                "Simulate days ahead",
                min_value=0,
                max_value=3650,
                value=30,
                step=7,
                key=f"decay_days_{user_id}",
            )
        with d2:
            dry_run = st.checkbox(
                "Dry run (preview only)", value=True, key=f"decay_dry_{user_id}"
            )
        with d3:
            run_clicked = st.button(
                "Run decay", key=f"decay_run_{user_id}", type="primary", width="stretch"
            )
        if run_clicked:
            when = datetime.now(UTC) + timedelta(days=int(days_ahead))
            try:
                st.session_state[f"decay_report_{user_id}"] = client.run_decay(
                    user_id, now=when, dry_run=dry_run
                )
                if not dry_run:
                    st.rerun()
            except MemLayerAPIError as exc:
                st.error(f"Decay failed: {exc}")

        report = st.session_state.get(f"decay_report_{user_id}")
        if report:
            verb = "would archive" if report.get("dry_run") else "archived"
            st.markdown(
                f"**{verb} {report['archived_count']} of {report['evaluated']}** active "
                f"memories at `{str(report['now'])[:10]}` (threshold `{report['threshold']}`)."
            )
            st.dataframe(
                [
                    {
                        "archive": item["archived"],
                        "strength": item["strength"],
                        "category": item["category"],
                        "half-life (d)": item["half_life_days"],
                        "idle (d)": round(float(item["age_days"]), 1),
                        "uses": item["access_count"],
                        "statement": item["statement"],
                    }
                    for item in report.get("items", [])
                ],
                hide_index=True,
                width="stretch",
            )


def _fetch_namespace_stats(client: MemLayerAPIClient, user_id: str) -> dict[str, Any] | None:
    try:
        if user_id in client.list_users():
            return client.get_stats(user_id)
    except MemLayerAPIError as exc:
        st.error(f"Failed to load namespace stats: {exc}")
    return None


def _render_namespace_panel(
    client: MemLayerAPIClient,
    user_id: str,
    stats: dict[str, Any] | None,
) -> None:
    with st.expander("Namespace: stats, export / import, delete", expanded=False):
        if stats is None:
            st.info("This namespace has no data yet. You can import an export file into it.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Memories", stats["total_memories"])
            m2.metric("Active", stats["by_status"].get("active", 0))
            m3.metric("History events", stats["events"])
            m4.metric("Turns / sessions", f"{stats['turns']} / {stats['sessions']}")
            st.caption(
                "By status: "
                + ", ".join(f"{k}={v}" for k, v in sorted(stats["by_status"].items()))
                + " | active by category: "
                + ", ".join(f"{k}={v}" for k, v in sorted(stats["active_by_category"].items()))
            )

        st.markdown("**Export**")
        e1, e2 = st.columns(2)
        with e1:
            include_turns = st.checkbox("Include turns", value=True, key=f"exp_turns_{user_id}")
        with e2:
            include_deleted = st.checkbox(
                "Include soft-deleted memories",
                value=False,
                key=f"exp_deleted_{user_id}",
                help="Off by default so data the user asked to forget is not exported.",
            )
        if stats is not None:
            try:
                bundle = client.export_user(
                    user_id, include_turns=include_turns, include_deleted=include_deleted
                )
                st.download_button(
                    "Download export (JSON)",
                    data=json.dumps(bundle, indent=2, ensure_ascii=False),
                    file_name=f"memlayer_{user_id}.json",
                    mime="application/json",
                    key=f"exp_download_{user_id}",
                )
            except MemLayerAPIError as exc:
                st.error(f"Export failed: {exc}")

        st.markdown("**Import**")
        uploaded = st.file_uploader(
            "Export file (.json)", type=["json"], key=f"imp_file_{user_id}"
        )
        mode = st.radio(
            "Mode",
            options=["merge", "replace"],
            horizontal=True,
            key=f"imp_mode_{user_id}",
            help="merge keeps existing memories; replace deletes this namespace first.",
        )
        if st.button("Import", key=f"imp_run_{user_id}", disabled=uploaded is None):
            try:
                result = client.import_user(user_id, json.loads(uploaded.getvalue()), mode=mode)
                st.success(
                    f"Imported {result['memories_imported']} memories "
                    f"({result['memories_skipped']} duplicates skipped), "
                    f"{result['events_imported']} events, {result['turns_imported']} turns."
                )
            except (MemLayerAPIError, ValueError) as exc:
                st.error(f"Import failed: {exc}")

        if stats is not None:
            st.markdown("**Delete namespace**")
            typed = st.text_input(
                f"Type `{user_id}` to permanently delete all of its memories, history and turns",
                key=f"ns_confirm_{user_id}",
            )
            if st.button(
                "Delete namespace",
                key=f"ns_delete_{user_id}",
                disabled=typed.strip() != user_id,
            ):
                try:
                    res = client.delete_namespace(user_id)
                    st.session_state["known_users"] = [
                        u for u in st.session_state.get("known_users", []) if u != user_id
                    ]
                    st.session_state["active_user"] = "demo"
                    st.session_state.pop("user_picker", None)
                    st.session_state["ns_deleted_msg"] = (
                        f"Deleted namespace `{user_id}` ({res['deleted_memories']} memories)."
                    )
                    st.rerun()
                except MemLayerAPIError as exc:
                    st.error(f"Delete failed: {exc}")


def _render_inspector_tab(
    client: MemLayerAPIClient,
    api_online: bool,
    user_id: str,
) -> None:
    st.subheader(f"Memory Inspector — `{user_id}`")
    if not api_online:
        st.warning("Connect to the MemLayer API to inspect memories.")
        return

    deleted_msg = st.session_state.pop("ns_deleted_msg", None)
    if deleted_msg:
        st.success(deleted_msg)

    stats = _fetch_namespace_stats(client, user_id)
    if stats is not None:
        by_status = stats.get("by_status", {})
        inactive = (
            by_status.get("superseded", 0)
            + by_status.get("archived", 0)
            + by_status.get("deleted", 0)
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Active", by_status.get("active", 0), border=True)
        k2.metric("Superseded", by_status.get("superseded", 0), border=True)
        k3.metric("Archived / Deleted", inactive - by_status.get("superseded", 0), border=True)
        k4.metric("History Events", stats.get("events", 0), border=True)

    _render_decay_panel(client, user_id)
    _render_namespace_panel(client, user_id, stats)

    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.6])
    with c1:
        show_inactive = st.toggle(
            "Show inactive (superseded/deleted/archived)",
            value=False,
            key="inspector_show_inactive",
        )
    with c2:
        status_options = ["all", *STATUSES] if show_inactive else ["active"]
        # Keyed by the toggle so switching it resets the filter ("all" when showing inactive).
        status_choice = st.selectbox(
            "Status",
            options=status_options,
            key=f"inspector_status_{'all' if show_inactive else 'active'}",
        )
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
            "updated_at": str(m["updated_at"])[:16].replace("T", " "),
            "id": str(m["id"])[:8],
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
        column_config={
            "status": st.column_config.TextColumn("Status", width="small"),
            "subject": st.column_config.TextColumn("Subject", width="small"),
            "attribute": st.column_config.TextColumn("Attribute", width="medium"),
            "value": st.column_config.TextColumn("Value", width="medium"),
            "category": st.column_config.TextColumn("Category", width="small"),
            "importance": st.column_config.ProgressColumn(
                "Importance",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
                width="small",
            ),
            "statement": st.column_config.TextColumn("Statement", width="large"),
            "updated_at": st.column_config.TextColumn("Updated", width="medium"),
            "id": st.column_config.TextColumn("ID", width="small"),
        },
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
        with st.container(border=True):
            st.markdown(f"#### Details (`{mem['id'][:12]}`)")
            st.markdown(
                f"{_badge_md(mem['status'])} &nbsp; `{mem['subject']}.{mem['attribute']}` · "
                f"**{mem['category']}** · Access count: `{mem['access_count']}`"
            )
            valid_to = str(mem.get("valid_to") or "present")[:19].replace("T", " ")
            valid_from = str(mem["valid_from"])[:19].replace("T", " ")
            st.caption(f"Valid: {valid_from} -> {valid_to}")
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

        if mem["status"] == "archived":
            if st.button(
                "Restore from archive",
                key=f"restore_{chosen_id}",
                type="primary",
                width="stretch",
            ):
                try:
                    client.restore_memory(user_id, chosen_id)
                    st.success("Memory restored.")
                    st.rerun()
                except MemLayerAPIError as exc:
                    st.error(f"Restore failed: {exc}")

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
                ts = str(ev.get("created_at", ""))[:19].replace("T", " ")
                old_v = ev.get("old_value")
                new_v = ev.get("new_value")
                actor = ev.get("actor", "system")
                reason = ev.get("reason", "")
                transition = f"`{old_v}` -> `{new_v}`" if old_v is not None else f"`{new_v}`"
                with st.container(border=True):
                    st.markdown(f"{_badge_md(ev_name)} `{ts}` · `{actor}`")
                    st.markdown(transition)
                    if reason:
                        st.caption(reason)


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
    convs = data.get("conversations", "?")
    qs = data.get("questions_per_system", "?")
    model = data.get("chat_model", "n/a")
    st.caption(
        f"Latest report: `{report_path}` · {convs} conversations · "
        f"{qs} questions/system · `{model}`"
    )

    rows = _extract_benchmark_rows(data)
    mem_row = next((r for r in rows if r.get("system") == "memlayer"), None)
    if mem_row is not None:
        b1, b2, b3, b4, b5 = st.columns(5)
        judge_acc = mem_row.get("llm_accuracy", mem_row.get("accuracy"))
        if isinstance(judge_acc, (int, float)):
            b1.metric("MemLayer Accuracy", f"{judge_acc * 100:.1f}%", border=True)
        if isinstance(mem_row.get("updated_fact_accuracy"), (int, float)):
            b2.metric(
                "Updated Fact",
                f"{mem_row['updated_fact_accuracy'] * 100:.1f}%",
                border=True,
            )
        if isinstance(mem_row.get("stale_rate"), (int, float)):
            b3.metric("Stale Rate", f"{mem_row['stale_rate'] * 100:.1f}%", border=True)
        if isinstance(mem_row.get("hit_at_k"), (int, float)):
            b4.metric("Hit@k", f"{mem_row['hit_at_k'] * 100:.1f}%", border=True)
        if isinstance(mem_row.get("abstention_accuracy"), (int, float)):
            b5.metric(
                "Abstention",
                f"{mem_row['abstention_accuracy'] * 100:.1f}%",
                border=True,
            )

    if rows:
        display_rows: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            for pct_key in (
                "accuracy",
                "llm_accuracy",
                "updated_fact_accuracy",
                "stale_rate",
                "hit_at_k",
                "abstention_accuracy",
            ):
                if isinstance(item.get(pct_key), (int, float)):
                    item[pct_key] = round(float(item[pct_key]) * 100.0, 1)
            display_rows.append(item)

        st.dataframe(
            display_rows,
            width="stretch",
            hide_index=True,
            column_config={
                "system": st.column_config.TextColumn("System", width="medium"),
                "accuracy": st.column_config.NumberColumn("Det Acc", format="%.1f%%"),
                "llm_accuracy": st.column_config.NumberColumn("Judge Acc", format="%.1f%%"),
                "updated_fact_accuracy": st.column_config.NumberColumn(
                    "Updated Fact", format="%.1f%%"
                ),
                "stale_rate": st.column_config.NumberColumn("Stale Rate", format="%.1f%%"),
                "hit_at_k": st.column_config.NumberColumn("Hit@k", format="%.1f%%"),
                "abstention_accuracy": st.column_config.NumberColumn(
                    "Abstention", format="%.1f%%"
                ),
                "avg_latency_ms": st.column_config.NumberColumn("Latency", format="%.1f ms"),
                "total_tokens": st.column_config.NumberColumn("Tokens", format="%d"),
                "estimated_cost_usd": st.column_config.NumberColumn("Est. Cost", format="$%.4f"),
            },
        )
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

    if pngs:
        for start in range(0, len(pngs), 2):
            pair = pngs[start : start + 2]
            cols = st.columns(len(pair))
            for col, png in zip(cols, pair, strict=True):
                with col:
                    st.image(str(png), caption=png.name, width="stretch")

    report_md_path = report_path.parent / "report.md"
    if report_md_path.is_file():
        with st.expander("Full Markdown Report", expanded=False):
            st.markdown(report_md_path.read_text(encoding="utf-8"))

    with st.expander("Raw report JSON", expanded=False):
        st.json(data)


def main() -> None:
    """Render the MemLayer Streamlit application."""
    st.set_page_config(page_title="MemLayer — Agent Memory", page_icon="🧠", layout="wide")
    _init_session_state()
    client, api_online, user_id, session_id = _render_sidebar()

    h_left, h_right = st.columns([3.0, 1.4])
    with h_left:
        st.title("MemLayer")
        st.caption(
            "Long-term agent memory with slot extraction, conflict supersession, "
            "hybrid recall & time decay"
        )
    with h_right:
        m1, m2 = st.columns(2)
        m1.metric("Namespace", user_id, border=True)
        m2.metric("Session", session_id, border=True)

    chat_tab, inspector_tab, benchmark_tab = st.tabs(["Chat", "Inspector", "Benchmark"])
    with chat_tab:
        _render_chat_tab(client, api_online, user_id, session_id)
    with inspector_tab:
        _render_inspector_tab(client, api_online, user_id)
    with benchmark_tab:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
