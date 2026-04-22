#!/usr/bin/env python3
"""
sweeper.py — Message-granular miner that catches what the file-level
primary miners dropped.

Algorithm, per session:

    cursor = max(timestamp of sweeper-written drawers for this session_id)
    For each user/assistant message in the jsonl:
        if cursor is not None and message.timestamp < cursor: skip
        else: upsert a drawer keyed by (session_id, message_uuid)

Properties:

  - Idempotent on its own writes: rerunning is a no-op because drawer
    IDs are deterministic and existence is pre-checked before counting.
  - Resume-safe: a crash mid-sweep is recovered on the next run — the
    cursor advances to the last ingested timestamp and re-attempts at
    that boundary are de-duped by the deterministic ID.
  - Tie-break safe: uses ``< cursor`` (not ``<=``), so if multiple
    messages share the max timestamp and only some were ingested, the
    rest are still picked up on re-run.
  - No size caps: each drawer holds one exchange, ~1-5 KB.

Coordination with the primary file-level miners (``miner.py`` /
``convo_miner.py``) is limited: those miners chunk at a fixed char size
and do not currently stamp ``session_id``/``timestamp`` metadata that
the sweeper can key off. In practice the sweeper coordinates with its
own prior runs, and may ingest content that also got chunked into
primary-miner drawers (under different IDs). Follow-up: add uniform
``ingest_mode`` + message metadata to the primary miners so dedup spans
both paths.

Usage:
    from mempalace.sweeper import sweep
    result = sweep("/path/to/session.jsonl", "/path/to/palace")
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .palace import get_collection

logger = logging.getLogger(__name__)


# ── JSONL parsing ────────────────────────────────────────────────────


def _flatten_content(content) -> str:
    """Normalize Claude Code's message content to a plain string.

    User messages are strings already; assistant messages are a list of
    content blocks like [{"type": "text", "text": "..."}, {"type":
    "tool_use", ...}]. All blocks are preserved verbatim — the design
    principle is "verbatim always", so tool inputs and results are
    serialized in full, never truncated.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_use":
                parts.append(
                    f"[tool_use: {block.get('name', '?')} "
                    f"input={json.dumps(block.get('input', {}), default=str)}]"
                )
            elif btype == "tool_result":
                parts.append(f"[tool_result: {json.dumps(block.get('content', ''), default=str)}]")
            else:
                parts.append(f"[{btype}: {json.dumps(block, default=str)}]")
        return "\n".join(p for p in parts if p)
    return str(content)


def parse_claude_jsonl(path: str) -> Iterator[dict]:
    """Yield user/assistant records from a Claude Code .jsonl file.

    Each yield is:
        {
          "session_id": str,
          "uuid":       str,   # per-message UUID
          "timestamp":  str,   # ISO 8601
          "role":       "user" | "assistant",
          "content":    str,   # flattened text
        }

    Non-message records (progress, file-history-snapshot, system,
    queue-operation, last-prompt) are filtered out. Malformed lines are
    skipped silently — data quality is the transcript writer's problem,
    not ours.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            rtype = record.get("type")
            if rtype not in ("user", "assistant"):
                continue
            msg = record.get("message") or {}
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            timestamp = record.get("timestamp")
            if not timestamp:
                continue
            uuid = record.get("uuid")
            if not uuid:
                continue
            session_id = record.get("sessionId") or record.get("session_id")
            if not session_id:
                continue
            content = _flatten_content(msg.get("content", ""))
            if not content.strip():
                continue
            yield {
                "session_id": session_id,
                "uuid": uuid,
                "timestamp": timestamp,
                "role": role,
                "content": content,
            }


def _detect_jsonl_format(path: str) -> Optional[str]:
    """Return the transcript format name for a JSONL file, if recognized."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            if isinstance(record.get("kind"), int):
                return "copilot"
            if record.get("type") in ("user", "assistant"):
                return "claude"
    return None


def _dedupe_adjacent(parts: list[str]) -> list[str]:
    deduped: list[str] = []
    last: Optional[str] = None
    for part in parts:
        text = part.strip()
        if not text or text == last:
            continue
        deduped.append(text)
        last = text
    return deduped


def _normalize_copilot_timestamp(value: Any) -> Optional[str]:
    """Convert Copilot timestamps to ISO-8601 strings."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        # Copilot stores timestamps in epoch milliseconds.
        scale = 1000.0 if value > 10_000_000_000 else 1.0
        dt = datetime.fromtimestamp(value / scale, tz=timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.isoformat()
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return None


def _copilot_message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    text = message.get("text")
    if isinstance(text, str):
        return text
    parts = message.get("parts")
    if not isinstance(parts, list):
        return ""
    texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
    return "".join(text for text in texts if isinstance(text, str))


def _copilot_tool_status_text(item: dict[str, Any]) -> Optional[str]:
    for key in ("pastTenseMessage", "invocationMessage"):
        candidate = item.get(key)
        if isinstance(candidate, dict):
            candidate = candidate.get("value")
        if not isinstance(candidate, str):
            continue
        text = candidate.strip()
        if not text:
            continue
        if text == "Run in Terminal":
            continue
        if text.startswith("$(info) Enable [shell integration]"):
            continue
        return text
    return None


def _flatten_copilot_response(response: Any) -> str:
    """Keep visible Copilot assistant text while dropping state noise."""
    if not isinstance(response, list):
        return ""

    parts: list[str] = []
    for item in response:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind not in (None, "value"):
            continue
        text = item.get("value")
        if isinstance(text, str) and text.strip():
            parts.append(text)

    if not parts:
        for item in response:
            if not isinstance(item, dict) or item.get("kind") != "toolInvocationSerialized":
                continue
            text = _copilot_tool_status_text(item)
            if text:
                parts.append(text)

    return "\n\n".join(_dedupe_adjacent(parts))


def _ensure_copilot_list_size(items: list[Any], index: int) -> None:
    while len(items) <= index:
        items.append(None)


def _copilot_set_path(root: Any, path: list[Any], value: Any) -> None:
    current = root
    for offset, key in enumerate(path[:-1]):
        next_key = path[offset + 1]
        if isinstance(key, int):
            if not isinstance(current, list):
                raise TypeError(f"Expected list at path component {path[: offset + 1]!r}")
            _ensure_copilot_list_size(current, key)
            if current[key] is None:
                current[key] = [] if isinstance(next_key, int) else {}
            current = current[key]
            continue

        if not isinstance(current, dict):
            raise TypeError(f"Expected dict at path component {path[: offset + 1]!r}")
        if key not in current or current[key] is None:
            current[key] = [] if isinstance(next_key, int) else {}
        current = current[key]

    last_key = path[-1]
    if isinstance(last_key, int):
        if not isinstance(current, list):
            raise TypeError(f"Expected list for final path component {path!r}")
        _ensure_copilot_list_size(current, last_key)
        current[last_key] = value
        return

    if not isinstance(current, dict):
        raise TypeError(f"Expected dict for final path component {path!r}")
    current[last_key] = value


def _copilot_get_path(root: Any, path: list[Any], create: bool = False) -> Any:
    current = root
    for offset, key in enumerate(path):
        next_key = path[offset + 1] if offset + 1 < len(path) else None
        if isinstance(key, int):
            if not isinstance(current, list):
                return None
            _ensure_copilot_list_size(current, key)
            if current[key] is None:
                if not create:
                    return None
                current[key] = [] if isinstance(next_key, int) else {}
            current = current[key]
            continue

        if not isinstance(current, dict):
            return None
        if key not in current or current[key] is None:
            if not create:
                return None
            current[key] = [] if isinstance(next_key, int) else {}
        current = current[key]
    return current


def _replay_copilot_state(path: str) -> Optional[dict[str, Any]]:
    state: Optional[dict[str, Any]] = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue

            kind = record.get("kind")
            if kind == 0:
                value = record.get("v")
                state = value if isinstance(value, dict) else None
                continue
            if state is None:
                continue

            path_keys = record.get("k")
            if not isinstance(path_keys, list) or not path_keys:
                continue

            try:
                if kind == 1:
                    _copilot_set_path(state, path_keys, record.get("v"))
                    continue
                if kind == 2:
                    values = record.get("v")
                    if not isinstance(values, list):
                        continue
                    target = _copilot_get_path(state, path_keys, create=True)
                    if not isinstance(target, list):
                        continue
                    insert_at = record.get("i")
                    if isinstance(insert_at, int):
                        target[insert_at:insert_at] = values
                    else:
                        target.extend(values)
            except (TypeError, ValueError, KeyError):
                continue
    return state


def parse_copilot_jsonl(path: str) -> Iterator[dict]:
    """Yield user/assistant records from a GitHub Copilot JSONL session log."""
    state = _replay_copilot_state(path)
    if not isinstance(state, dict):
        return

    session_id = state.get("sessionId")
    requests = state.get("requests")
    if not isinstance(session_id, str) or not isinstance(requests, list):
        return

    for request in requests:
        if not isinstance(request, dict):
            continue
        request_id = request.get("requestId")
        if not isinstance(request_id, str) or not request_id:
            continue

        user_text = _copilot_message_text(request.get("message"))
        user_timestamp = _normalize_copilot_timestamp(request.get("timestamp"))
        if user_text.strip() and user_timestamp:
            yield {
                "session_id": session_id,
                "uuid": f"{request_id}:user",
                "timestamp": user_timestamp,
                "role": "user",
                "content": user_text,
            }

        assistant_text = _flatten_copilot_response(request.get("response"))
        model_state = request.get("modelState")
        completed_at = model_state.get("completedAt") if isinstance(model_state, dict) else None
        assistant_timestamp = _normalize_copilot_timestamp(completed_at) or user_timestamp
        if assistant_text and assistant_timestamp:
            yield {
                "session_id": session_id,
                "uuid": f"{request_id}:assistant",
                "timestamp": assistant_timestamp,
                "role": "assistant",
                "content": assistant_text,
            }


def parse_jsonl(path: str) -> Iterator[dict]:
    """Yield normalized transcript records from the supported JSONL formats."""
    fmt = _detect_jsonl_format(path)
    if fmt == "copilot":
        yield from parse_copilot_jsonl(path)
        return
    yield from parse_claude_jsonl(path)


# ── Cursor resolution ────────────────────────────────────────────────


def get_palace_cursor(collection, session_id: str) -> Optional[str]:
    """Return the max timestamp of drawers for this session_id, or None.

    ISO-8601 strings compare lexically in the right order, so we don't
    need to parse them. Query scans metadatas for the session via the
    backend's where-filter, then reduces.

    Backend errors are logged at WARNING and surface as a `None` cursor —
    which makes the caller treat the session as empty and ingest every
    message. That's intentional: a no-cursor sweep is recovered from on
    the next run by deterministic drawer IDs, so a degraded cursor never
    causes silent data loss.
    """
    try:
        data = collection.get(
            where={"session_id": session_id},
            include=["metadatas"],
        )
    except Exception as exc:
        logger.warning(
            "sweeper: cursor lookup failed for session_id=%s (%s); "
            "treating as empty — drawers will be re-upserted idempotently.",
            session_id,
            exc,
        )
        return None
    metas = data.get("metadatas") or []
    timestamps = [m.get("timestamp") for m in metas if m and m.get("timestamp")]
    if not timestamps:
        return None
    return max(timestamps)


# ── Sweep ────────────────────────────────────────────────────────────


def _drawer_id_for_message(session_id: str, message_uuid: str) -> str:
    """Deterministic drawer ID so upserts at the same message are no-ops.

    Uses the full session_id (not a prefix) to avoid any cross-session
    collision risk if a transcript source ever uses non-UUID session
    identifiers or shares prefixes across sessions.
    """
    return f"sweep_{session_id}_{message_uuid}"


def sweep(jsonl_path: str, palace_path: str, source_label: Optional[str] = None) -> dict:
    """Ingest every user/assistant message not already represented.

    For each message in the jsonl:
      - If timestamp < cursor for that session, skip (strictly earlier
        than anything already in the palace — already covered).
      - At timestamp == cursor we do NOT skip, because multiple messages
        can share the same ISO-8601 timestamp; if only some of them were
        ingested before a crash, a `<= cursor` skip would lose the rest
        forever. Deterministic drawer IDs make re-attempting at the
        cursor boundary safe (existing rows are found via a pre-flight
        `get(ids=...)` and counted as "already present", not "added").
      - Else, upsert a drawer with deterministic ID so reruns dedupe.

    Returns ``{drawers_added, drawers_already_present, drawers_skipped,
    drawers_upserted, cursor_by_session}``:

    * ``drawers_added`` — rows that did not exist before this sweep.
    * ``drawers_already_present`` — rows whose deterministic ID was
      already in the palace and got rewritten idempotently.
    * ``drawers_skipped`` — records skipped by the cursor (strictly
      earlier than what's already stored).
    * ``drawers_upserted`` — total writes = added + already_present.
    """
    collection = get_collection(palace_path, create=True)
    transcript_format = _detect_jsonl_format(jsonl_path) or "claude"
    cursors: dict = {}

    drawers_added = 0
    drawers_already_present = 0
    drawers_skipped = 0

    batch_ids: list[str] = []
    batch_docs: list[str] = []
    batch_metas: list[dict] = []
    BATCH_SIZE = 64

    def _flush():
        nonlocal drawers_added, drawers_already_present
        if not batch_ids:
            return
        # Pre-flight: which IDs in this batch are already present?
        # Upsert is idempotent on data but counts as "added" would lie;
        # this pre-query makes the metric honest (Copilot PR 998 review).
        try:
            existing = collection.get(ids=list(batch_ids), include=[])
            # Chroma returns a dict; typed backends return GetResult — the
            # compat shim makes ``.get("ids")`` work on both.
            present = set(existing.get("ids") or [])
        except Exception as exc:
            logger.warning(
                "sweeper: existence pre-check failed (%s); "
                "counting all batch rows as new (metric may over-count on reruns).",
                exc,
            )
            present = set()
        new_count = sum(1 for rid in batch_ids if rid not in present)
        already_count = len(batch_ids) - new_count

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
        )
        drawers_added += new_count
        drawers_already_present += already_count
        batch_ids.clear()
        batch_docs.clear()
        batch_metas.clear()

    if transcript_format == "copilot":
        records = parse_copilot_jsonl(jsonl_path)
    else:
        records = parse_claude_jsonl(jsonl_path)

    for rec in records:
        sid = rec["session_id"]
        if sid not in cursors:
            cursors[sid] = get_palace_cursor(collection, sid)

        cursor = cursors[sid]
        if cursor is not None and rec["timestamp"] < cursor:
            drawers_skipped += 1
            continue

        drawer_id = _drawer_id_for_message(sid, rec["uuid"])
        document = f"{rec['role'].upper()}: {rec['content']}"
        metadata = {
            "session_id": sid,
            "timestamp": rec["timestamp"],
            "message_uuid": rec["uuid"],
            "role": rec["role"],
            "source_file": source_label or jsonl_path,
            "filed_at": datetime.now().isoformat(),
            "ingest_mode": "sweep",
            "transcript_format": transcript_format,
        }

        batch_ids.append(drawer_id)
        batch_docs.append(document)
        batch_metas.append(metadata)

        if len(batch_ids) >= BATCH_SIZE:
            _flush()

    _flush()

    return {
        "drawers_added": drawers_added,
        "drawers_already_present": drawers_already_present,
        "drawers_upserted": drawers_added + drawers_already_present,
        "drawers_skipped": drawers_skipped,
        "cursor_by_session": cursors,
    }


def sweep_directory(dir_path: str, palace_path: str) -> dict:
    """Sweep every .jsonl file in a directory (recursive).

    Returns aggregated summary across all files. ``files_attempted``
    includes files that raised, so the count reflects discovery rather
    than only successes; ``files_succeeded`` is the subset that
    completed without error.
    """
    dir_p = Path(dir_path).expanduser().resolve()
    files = sorted(dir_p.rglob("*.jsonl"))

    total_added = 0
    total_already_present = 0
    total_skipped = 0
    per_file = []

    failures: list[dict] = []
    for f in files:
        try:
            result = sweep(str(f), palace_path, source_label=str(f))
        except Exception as exc:
            logger.error("sweeper: sweep failed on %s: %s", f, exc)
            print(f"  WARNING: sweep failed on {f}: {exc}", file=sys.stderr)
            failures.append({"file": str(f), "error": str(exc)})
            continue
        total_added += result["drawers_added"]
        total_already_present += result.get("drawers_already_present", 0)
        total_skipped += result["drawers_skipped"]
        per_file.append(
            {
                "file": str(f),
                "added": result["drawers_added"],
                "already_present": result.get("drawers_already_present", 0),
                "skipped": result["drawers_skipped"],
            }
        )

    return {
        "files_attempted": len(files),
        "files_succeeded": len(per_file),
        "drawers_added": total_added,
        "drawers_already_present": total_already_present,
        "drawers_skipped": total_skipped,
        "per_file": per_file,
        "failures": failures,
    }
