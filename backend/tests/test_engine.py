from engine.deal_sheet import DealSheet
from engine.game import SessionState, apply_turn_rules


def test_cac_contradiction_penalty() -> None:
    """Скачок CAC с $20 до $50 должен ловить противоречие и снимать 18 баллов."""
    state = SessionState(session_token="T1")  # старт: conviction = 50

    r1 = apply_turn_rules(state, "Our CAC is $20 right now.", {"cac_usd": 20})
    assert r1["new_contradictions"] == []
    assert state.conviction == 56  # +6 за конкретную цифру
    assert state.stage == "INTERROGATION"

    r2 = apply_turn_rules(state, "Actually our CAC is $50.", {"cac_usd": 50})
    assert len(r2["new_contradictions"]) == 1
    assert r2["new_contradictions"][0]["code"] == "CONTRADICTION"
    assert state.conviction == 38  # 56 - 18


def test_mrr_arithmetic_mismatch() -> None:
    """100 клиентов по $50 = $5 000/мес, а не $20 000/мес."""
    sheet = DealSheet()
    sheet.apply_updates(
        {"price_monthly_usd": 50, "customers": 100, "mrr_usd": 20000}
    )

    codes = [f.code for f in sheet.math_flags]
    assert "ARITHMETIC_MRR" in codes
    assert sheet.computed["expected_mrr_usd"] == 5000.0


def test_retention_mismatch_vs_churn() -> None:
    """При оттоке 10%/мес средний срок жизни — 10 мес, а не 36."""
    sheet = DealSheet()
    sheet.apply_updates(
        {"churn_monthly_pct": 10, "stated_retention_months": 36}
    )

    codes = [f.code for f in sheet.math_flags]
    assert "RETENTION_MISMATCH" in codes
    assert sheet.computed["implied_lifetime_months"] == 10.0


def test_negative_unit_economics() -> None:
    """Если LTV ($800) ниже CAC ($1 000), бизнес теряет деньги на каждом клиенте."""
    sheet = DealSheet()
    sheet.apply_updates(
        {
            "price_monthly_usd": 100,
            "gross_margin_pct": 80,
            "churn_monthly_pct": 10,
            "cac_usd": 1000,
        }
    )

    assert sheet.computed["ltv_usd"] == 800.0
    assert sheet.computed["ltv_cac_ratio"] == 0.8
    assert sheet.computed["payback_months"] == 12.5
    assert "NEGATIVE_UNIT_ECONOMICS" in [f.code for f in sheet.math_flags]


def test_cliche_detection_and_honest_admission() -> None:
    """Штампы бьют по интересу сильно, а честное 'не знаю' — мягко."""
    state = SessionState(session_token="T2")

    r1 = apply_turn_rules(
        state,
        "We have no competitors and want just 1% of the market.",
        {},
    )
    assert set(r1["cliches"]) == {"no_competitors", "one_percent_market"}
    assert state.conviction == 34  # 50 - 2*8

    r2 = apply_turn_rules(state, "Honestly, I don't know our churn yet.", {})
    assert r2["admitted_unknown"] is True
    assert state.honest_admissions == 1
    assert state.conviction == 31  # 34 - 3


def test_term_sheet_and_hang_up() -> None:
    """Проверка двух финалов: выход на оффер (Term Sheet) и сброс трубки."""
    state = SessionState(session_token="T3")
    apply_turn_rules(state, "Price is $50/mo.", {"price_monthly_usd": 50})
    apply_turn_rules(state, "We have 20 customers.", {"customers": 20})
    apply_turn_rules(state, "MRR is $1000.", {"mrr_usd": 1000})
    apply_turn_rules(state, "CAC is $200.", {"cac_usd": 200})

    assert state.stage == "TERM_SHEET"
    assert state.term_sheet is not None
    assert state.term_sheet.condition == "Prove CAC drops below $140 within 60 days."

    state2 = SessionState(session_token="T4", conviction=10)
    apply_turn_rules(state2, "CAC is $20.", {"cac_usd": 20})   # 10 + 6 = 16
    apply_turn_rules(state2, "Actually $50.", {"cac_usd": 50}) # 16 - 18 -> 0

    assert state2.conviction == 0
    assert state2.stage == "CLOSED"
    assert state2.outcome == "HUNG_UP"