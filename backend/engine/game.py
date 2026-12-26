from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field

from .deal_sheet import AuditFlag, DealSheet

CallStage = Literal["INTRO", "INTERROGATION", "TERM_SHEET", "CLOSED"]
Outcome = Literal["IN_PROGRESS", "HUNG_UP", "PASSED", "DEAL_ACCEPTED", "OFFER_EXPIRED"]

CLICHE_PATTERNS: dict[str, re.Pattern[str]] = {
    "no_competitors": re.compile(r"\bno (real )?competitors?\b", re.I),
    "one_percent_market": re.compile(r"\b(just|only)?\s*1\s*%\s*of\b", re.I),
    "ai_ecosystem": re.compile(r"\bai[- ]ecosystem\b|\ball[- ]in[- ]one ai\b", re.I),
    "guaranteed": re.compile(r"\bguaranteed\b|\bcan'?t fail\b", re.I),
    "go_viral": re.compile(r"\bjust go viral\b|\bword of mouth only\b", re.I),
}


class TermSheet(BaseModel):
    check_usd: int
    equity_pct: float
    implied_valuation_usd: int
    condition: str


class TranscriptLine(BaseModel):
    speaker: Literal["founder", "investor"]
    text: str


class SessionState(BaseModel):
    session_token: str
    stage: CallStage = "INTRO"
    outcome: Outcome = "IN_PROGRESS"
    conviction: int = 50
    turn_count: int = 0
    negotiation_rounds: int = 0
    cliches_caught: list[str] = Field(default_factory=list)
    honest_admissions: int = 0
    deal: DealSheet = Field(default_factory=DealSheet)
    term_sheet: TermSheet | None = None
    transcript: list[TranscriptLine] = Field(default_factory=list)
    last_memory_summary: str | None = None

    def adjust_conviction(self, delta: int) -> None:
        self.conviction = max(0, min(100, self.conviction + delta))


def detect_cliches(text: str) -> list[str]:
    return [name for name, pat in CLICHE_PATTERNS.items() if pat.search(text)]


def is_honest_dont_know(text: str) -> bool:
    return bool(
        re.search(
            r"\b(don'?t know|haven'?t calculated|not sure yet|need to measure)\b",
            text,
            re.I,
        )
    )


def generate_term_sheet(state: SessionState) -> TermSheet:
    d = state.deal
    mrr = d.mrr_usd
    if mrr is None and d.price_monthly_usd is not None and d.customers is not None:
        mrr = d.price_monthly_usd * d.customers

    arr = (mrr or 0.0) * 12.0
    ask = d.ask_usd or 100_000.0

    # Оценочный мультипликатор от conviction и штрафа за пойманные противоречия
    base_mult = 2.0 + (state.conviction / 100.0) * 4.0
    penalty = 0.25 * len(d.contradictions)
    mult = max(0.8, base_mult - penalty)

    if arr > 0:
        valuation = int(max(arr * mult, ask * 1.8))
    else:
        # До выручки — жёсткий якорь
        valuation = int(max(ask * (2.2 + state.conviction / 100.0), 300_000))

    valuation = round(valuation, -4)
    check = int(round(ask, -3))
    equity = round(min((check / max(valuation, 1)) * 100.0, 45.0), 1)

    if d.cac_usd is not None and d.cac_usd > 0:
        target_cac = int(round(d.cac_usd * 0.7))
        condition = f"Prove CAC drops below ${target_cac:,} within 60 days."
    elif d.churn_monthly_pct is not None and d.churn_monthly_pct > 5:
        target_churn = round(d.churn_monthly_pct * 0.6, 1)
        condition = f"Bring monthly churn under {target_churn}% before tranche two."
    else:
        condition = "Bring 10 signed paying pilots before wire transfer."

    return TermSheet(
        check_usd=check,
        equity_pct=equity,
        implied_valuation_usd=valuation,
        condition=condition,
    )


def apply_turn_rules(
    state: SessionState,
    founder_text: str,
    extracted_metrics: dict[str, float | None],
) -> dict[str, object]:
    """Прогоняет один ход через детерминированные правила."""
    state.turn_count += 1
    state.transcript.append(TranscriptLine(speaker="founder", text=founder_text))

    new_contradictions: list[AuditFlag] = state.deal.apply_updates(extracted_metrics)
    cliches = detect_cliches(founder_text)
    admitted_unknown = is_honest_dont_know(founder_text)

    if new_contradictions:
        state.adjust_conviction(-18 * len(new_contradictions))
    elif extracted_metrics:
        # За конкретные непротиворечивые цифры начисляем очки
        state.adjust_conviction(+6)

    if cliches:
        state.cliches_caught.extend(cliches)
        state.adjust_conviction(-8 * len(cliches))

    if admitted_unknown:
        state.honest_admissions += 1
        state.adjust_conviction(-3)  # Мягкий штраф за честность вместо вранья

    # Переходы конечной машины
    if state.conviction <= 0:
        state.stage = "CLOSED"
        state.outcome = "HUNG_UP"
    elif state.stage == "INTRO" and state.turn_count >= 1:
        state.stage = "INTERROGATION"
    elif state.stage == "INTERROGATION":
        if state.deal.known_count() >= 3 and state.turn_count >= 4:
            if state.conviction >= 55:
                state.stage = "TERM_SHEET"
                state.term_sheet = generate_term_sheet(state)
            elif state.turn_count >= 8:
                state.stage = "CLOSED"
                state.outcome = "PASSED"
    elif state.stage == "TERM_SHEET":
        state.negotiation_rounds += 1
        if state.negotiation_rounds >= 3:
            state.stage = "CLOSED"
            state.outcome = "OFFER_EXPIRED"

    return {
        "new_contradictions": [f.model_dump() for f in new_contradictions],
        "cliches": cliches,
        "admitted_unknown": admitted_unknown,
        "stage": state.stage,
        "conviction": state.conviction,
    }