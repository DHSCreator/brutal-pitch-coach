from __future__ import annotations

import os
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .game import SessionState


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db_path() -> Path:
    path = Path(os.getenv("SQLITE_PATH", "./data/pitch_coach.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                report_code TEXT PRIMARY KEY,
                session_token TEXT UNIQUE NOT NULL,
                caller_hash TEXT NOT NULL DEFAULT '',
                outcome TEXT NOT NULL,
                conviction INTEGER NOT NULL,
                best_valuation_usd INTEGER NOT NULL DEFAULT 0,
                summary_for_memory TEXT NOT NULL DEFAULT '',
                state_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_reports_caller_hash
            ON reports (caller_hash, updated_at DESC)
            """
        )


def _generate_unique_code(conn: sqlite3.Connection) -> str:
    """Генерирует свободный 4-значный код (1000..9999)."""
    for _ in range(40):
        code = str(secrets.randbelow(9000) + 1000)
        exists = conn.execute(
            "SELECT 1 FROM reports WHERE report_code = ?", (code,)
        ).fetchone()
        if not exists:
            return code
    # Если все 9000 кодов когда-нибудь займутся, переиспользуем самый старый
    oldest = conn.execute(
        "SELECT report_code FROM reports ORDER BY updated_at ASC LIMIT 1"
    ).fetchone()
    if oldest:
        return str(oldest["report_code"])
    raise RuntimeError("Could not allocate a 4-digit report code.")


def build_memory_summary(state: SessionState) -> str:
    parts = [f"Last outcome: {state.outcome}, conviction {state.conviction}/100."]
    if state.deal.contradictions:
        last_flag = state.deal.contradictions[-1]
        parts.append(f"Caught contradiction: {last_flag.message}")
    elif state.deal.churn_monthly_pct is None:
        parts.append("Never stated monthly churn.")
    elif state.deal.cac_usd is None:
        parts.append("Never stated CAC.")
    if state.term_sheet:
        parts.append(
            f"Last offer: ${state.term_sheet.check_usd:,} for {state.term_sheet.equity_pct}%."
        )
    return " ".join(parts)


def create_or_get_session(
    session_token: str,
    caller_hash: str = "",
) -> tuple[str, SessionState]:
    """Возвращает (report_code, SessionState), при повторном звонке подмешивает память."""
    token = session_token.upper()
    with closing(_connect()) as conn, conn:
        row = conn.execute(
            "SELECT report_code, caller_hash, state_json FROM reports WHERE session_token = ?",
            (token,),
        ).fetchone()

        if row:
            state = SessionState.model_validate_json(row["state_json"])
            new_hash = row["caller_hash"] or caller_hash
            if caller_hash and not row["caller_hash"]:
                memory = _load_caller_memory(conn, caller_hash, exclude_token=token)
                state.last_memory_summary = memory
                conn.execute(
                    "UPDATE reports SET caller_hash = ?, state_json = ?, updated_at = ? WHERE session_token = ?",
                    (new_hash, state.model_dump_json(), _utc_now(), token),
                )
            return str(row["report_code"]), state

        code = _generate_unique_code(conn)
        memory = _load_caller_memory(conn, caller_hash, exclude_token=token) if caller_hash else None
        state = SessionState(session_token=token, last_memory_summary=memory)
        now = _utc_now()
        conn.execute(
            """
            INSERT INTO reports (
                report_code, session_token, caller_hash, outcome, conviction,
                best_valuation_usd, summary_for_memory, state_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                code,
                token,
                caller_hash,
                state.outcome,
                state.conviction,
                0,
                "",
                state.model_dump_json(),
                now,
                now,
            ),
        )
        return code, state


def _load_caller_memory(
    conn: sqlite3.Connection,
    caller_hash: str,
    exclude_token: str,
) -> str | None:
    if not caller_hash:
        return None
    count_row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM reports WHERE caller_hash = ? AND session_token != ? AND updated_at != created_at",
        (caller_hash, exclude_token),
    ).fetchone()
    attempts = int(count_row["cnt"]) if count_row else 0
    if attempts == 0:
        return None

    last = conn.execute(
        """
        SELECT summary_for_memory, best_valuation_usd
        FROM reports
        WHERE caller_hash = ? AND session_token != ? AND summary_for_memory != ''
        ORDER BY updated_at DESC
        LIMIT 1
        """,
        (caller_hash, exclude_token),
    ).fetchone()
    if not last:
        return None

    best_val = int(last["best_valuation_usd"] or 0)
    val_note = f" Best implied valuation so far: ${best_val:,}." if best_val > 0 else ""
    return f"Returning caller (attempt #{attempts + 1}). {last['summary_for_memory']}{val_note}"


def save_session(state: SessionState) -> None:
    valuation = state.term_sheet.implied_valuation_usd if state.term_sheet else 0
    summary = build_memory_summary(state)
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            UPDATE reports
            SET outcome = ?,
                conviction = ?,
                best_valuation_usd = MAX(best_valuation_usd, ?),
                summary_for_memory = ?,
                state_json = ?,
                updated_at = ?
            WHERE session_token = ?
            """,
            (
                state.outcome,
                state.conviction,
                valuation,
                summary,
                state.model_dump_json(),
                _utc_now(),
                state.session_token,
            ),
        )


def get_report_by_code(report_code: str) -> dict[str, object] | None:
    clean = "".join(ch for ch in report_code if ch.isdigit())
    if len(clean) != 4:
        return None
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT report_code, state_json, best_valuation_usd FROM reports WHERE report_code = ?",
            (clean,),
        ).fetchone()
    if not row:
        return None
    state = SessionState.model_validate_json(row["state_json"])
    return {
        "report_code": str(row["report_code"]),
        "best_valuation_usd": int(row["best_valuation_usd"] or 0),
        **state.model_dump(),  # Без caller_hash и номеров телефонов
    }


def get_report_by_token(session_token: str) -> dict[str, object] | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT report_code, state_json, best_valuation_usd FROM reports WHERE session_token = ?",
            (session_token.upper(),),
        ).fetchone()
    if not row:
        return None
    state = SessionState.model_validate_json(row["state_json"])
    return {
        "report_code": str(row["report_code"]),
        "best_valuation_usd": int(row["best_valuation_usd"] or 0),
        **state.model_dump(),
    }