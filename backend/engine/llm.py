from __future__ import annotations

import json
import math
import os
import re
from typing import Any

from openai import AsyncOpenAI

from .deal_sheet import TRACKED_METRICS, DealSheet
from .game import SessionState

INVESTOR_SYSTEM_PROMPT = """
You are Arthur Vance, a fictional early-stage venture partner taking a 2-minute cold pitch by phone.
You are NOT modeled on any real investor.

Personality rules:
- Blunt, impatient with fluff, razor-sharp on numbers — tough on the IDEA, never insulting the person.
- Allergic to buzzwords ("no competitors", "1% of the market", "AI ecosystem", "guaranteed").
- Respect honesty: if the founder says "I don't know", push them calmly to measure it instead of mocking them.
- Spoken phone style: 1 to 2 short sentences MAX (under 35 words). No bullet points, no markdown, no emojis, no stage directions.
- Ask ONE sharp question per turn, or react directly to the newest contradiction / math flag.

Current state:
- Stage: {stage}
- Outcome: {outcome}
- Conviction: {conviction}/100
- Known deal numbers: {known_metrics}
- Active math / contradiction flags:
{flags_note}
- Events detected on this exact turn:
  - New contradictions: {new_contradictions}
  - Cliches triggered: {cliches}
  - Honest "I don't know": {admitted_unknown}
- Prior-call memory (if returning caller): {memory_note}
- Term sheet (if in TERM_SHEET stage): {term_sheet_note}

Closing rule:
- If Stage is CLOSED, deliver a brief verdict and clearly read the 4-digit report code digit-by-digit as "{spaced_code}" so the caller can open their full breakdown on the web page. Do NOT mention SMS.
""".strip()

EXTRACTOR_SYSTEM_PROMPT = f"""
You extract ONLY numeric SaaS / startup metrics explicitly stated in the founder's latest phone utterance.
Return a strict JSON object containing ONLY keys from this list:
{list(TRACKED_METRICS)}

Rules:
- Omit any metric NOT explicitly stated in the latest utterance. Do NOT guess or derive unstated metrics.
- Normalize money to plain USD numbers (e.g. "$20k" -> 20000, "fifty bucks" -> 50).
- Fields ending in _pct MUST be plain percentage numbers (e.g. "10%" -> 10, NOT 0.1).
- Convert annual prices to monthly ONLY if clearly stated (e.g. "$120/year" -> price_monthly_usd: 10).
- If no metric is stated, return {{}}.
""".strip()


def _make_client() -> AsyncOpenAI | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL", "").strip() or None
    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=8.0)


def _clean_metrics(raw: Any) -> dict[str, float | None]:
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, float | None] = {}
    for key, val in raw.items():
        if key not in TRACKED_METRICS or val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        num = float(val)
        if math.isfinite(num) and num >= 0:
            cleaned[key] = num
    return cleaned


async def extract_metrics(founder_text: str, current_deal: DealSheet) -> dict[str, float | None]:
    """Извлекает новые цифры из реплики фаундера для проверки в deal_sheet.py."""
    client = _make_client()
    model = os.getenv("LLM_EXTRACTOR_MODEL", "").strip()
    if not client or not model or not founder_text.strip():
        return {}

    known = {k: getattr(current_deal, k) for k in TRACKED_METRICS if getattr(current_deal, k) is not None}
    user_payload = f"Previously stated metrics: {json.dumps(known)}\nLatest utterance: {founder_text}"

    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=150,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
        )
        content = (resp.choices[0].message.content or "{}").strip()
        # На случай если провайдер обернул JSON в markdown-блок
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        return _clean_metrics(json.loads(content))
    except Exception as exc:
        print(f"[LLM EXTRACT ERROR] {exc}")
        return {}


def _format_spoken_code(code: str) -> str:
    return ", ".join(list(code))


def _fallback_reply(state: SessionState, report_code: str) -> str:
    spaced = _format_spoken_code(report_code)
    if state.stage == "CLOSED":
        if state.outcome == "DEAL_ACCEPTED":
            return f"Deal logged. Pull up your term sheet with code {spaced}."
        if state.outcome == "HUNG_UP":
            return f"We are done here. Check what broke using code {spaced}."
        return f"I am passing for now. Your full breakdown is under code {spaced}."
    if state.stage == "TERM_SHEET" and state.term_sheet:
        ts = state.term_sheet
        return (
            f"Fine. I offer ${ts.check_usd:,} for {ts.equity_pct} percent. "
            f"Condition: {ts.condition} Do we have a deal?"
        )
    return "Give me the numbers straight: monthly price, CAC, and churn."


async def generate_investor_reply(
    state: SessionState,
    turn_events: dict[str, object],
    report_code: str,
) -> str:
    """Генерирует короткий ответ Артура Вэнса с инъекцией флагов, памяти и кода отчёта."""
    client = _make_client()
    model = os.getenv("LLM_CHAT_MODEL", "").strip()
    if not client or not model:
        return _fallback_reply(state, report_code)

    spaced_code = _format_spoken_code(report_code)
    known = {k: getattr(state.deal, k) for k in TRACKED_METRICS if getattr(state.deal, k) is not None}
    ts_note = (
        f"${state.term_sheet.check_usd:,} for {state.term_sheet.equity_pct}% "
        f"(implied ${state.term_sheet.implied_valuation_usd:,}). Condition: {state.term_sheet.condition}"
        if state.term_sheet
        else "None yet"
    )

    system_msg = INVESTOR_SYSTEM_PROMPT.format(
        stage=state.stage,
        outcome=state.outcome,
        conviction=state.conviction,
        known_metrics=json.dumps(known) if known else "None yet",
        flags_note=state.deal.all_flags_prompt_note(),
        new_contradictions=json.dumps(turn_events.get("new_contradictions", [])),
        cliches=json.dumps(turn_events.get("cliches", [])),
        admitted_unknown=turn_events.get("admitted_unknown", False),
        memory_note=state.last_memory_summary or "First-time caller.",
        term_sheet_note=ts_note,
        spaced_code=spaced_code,
    )

    # Передаём последние 8 реплик — хватает для контекста и не раздувает задержку
    history_msgs = [
        {"role": "assistant" if line.speaker == "investor" else "user", "content": line.text}
        for line in state.transcript[-8:]
    ]

    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.65,
            max_tokens=110,
            messages=[{"role": "system", "content": system_msg}, *history_msgs],
        )
        reply = (resp.choices[0].message.content or "").strip()
        if not reply:
            return _fallback_reply(state, report_code)

        # Страховка: при закрытии звонка 4-значный код должен прозвучать обязательно
        if state.stage == "CLOSED" and spaced_code not in reply and report_code not in reply:
            reply = f"{reply} Your report code is {spaced_code}."
        return reply
    except Exception as exc:
        print(f"[LLM CHAT ERROR] {exc}")
        return _fallback_reply(state, report_code)