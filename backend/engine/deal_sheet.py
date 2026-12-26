from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

Severity = Literal["INFO", "WARNING", "CRITICAL"]

TRACKED_METRICS = (
    "price_monthly_usd",
    "customers",
    "mrr_usd",
    "cac_usd",
    "churn_monthly_pct",
    "gross_margin_pct",
    "stated_retention_months",
    "ask_usd",
    "runway_months",
)


class AuditFlag(BaseModel):
    code: str
    severity: Severity
    field: str
    message: str
    previous_value: float | None = None
    new_value: float | None = None


class DealSheet(BaseModel):
    price_monthly_usd: float | None = None
    customers: float | None = None
    mrr_usd: float | None = None
    cac_usd: float | None = None
    churn_monthly_pct: float | None = None       # e.g. 8.0 means 8% / month
    gross_margin_pct: float | None = None        # e.g. 75.0 means 75%
    stated_retention_months: float | None = None
    ask_usd: float | None = None
    runway_months: float | None = None

    history: dict[str, list[float]] = Field(default_factory=dict)
    contradictions: list[AuditFlag] = Field(default_factory=list)
    math_flags: list[AuditFlag] = Field(default_factory=list)
    computed: dict[str, float] = Field(default_factory=dict)

    def known_count(self) -> int:
        return sum(1 for k in TRACKED_METRICS if getattr(self, k) is not None)

    def apply_updates(
        self,
        updates: dict[str, float | None],
        drift_threshold: float = 0.25,
    ) -> list[AuditFlag]:
        """Обновляет цифры и возвращает НОВЫЕ противоречия этого хода."""
        new_contradictions: list[AuditFlag] = []

        for field, raw_val in updates.items():
            if field not in TRACKED_METRICS or raw_val is None:
                continue
            new_val = float(raw_val)
            old_val = getattr(self, field)

            if old_val is not None:
                changed_from_zero = old_val == 0 and new_val > 0
                pct_drift = abs(new_val - old_val) / max(abs(old_val), 1e-9)
                if changed_from_zero or pct_drift > drift_threshold:
                    flag = AuditFlag(
                        code="CONTRADICTION",
                        severity="CRITICAL",
                        field=field,
                        previous_value=old_val,
                        new_value=new_val,
                        message=(
                            f"{field} jumped from {old_val:g} to {new_val:g} "
                            f"({pct_drift * 100:.0f}% shift)."
                        ),
                    )
                    self.contradictions.append(flag)
                    new_contradictions.append(flag)

            setattr(self, field, new_val)
            self.history.setdefault(field, []).append(new_val)

        self.recompute_math()
        return new_contradictions

    def recompute_math(self) -> None:
        """Пересчитывает юнит-экономику и ловит сломанную арифметику."""
        flags: list[AuditFlag] = []
        calc: dict[str, float] = {}

        # 1. Сверка MRR с price * customers
        if (
            self.price_monthly_usd is not None
            and self.customers is not None
            and self.mrr_usd is not None
        ):
            expected_mrr = self.price_monthly_usd * self.customers
            calc["expected_mrr_usd"] = round(expected_mrr, 2)
            if expected_mrr > 0:
                diff = abs(self.mrr_usd - expected_mrr) / expected_mrr
                if diff > 0.25:
                    flags.append(
                        AuditFlag(
                            code="ARITHMETIC_MRR",
                            severity="CRITICAL",
                            field="mrr_usd",
                            previous_value=round(expected_mrr, 2),
                            new_value=self.mrr_usd,
                            message=(
                                f"{self.customers:g} customers x ${self.price_monthly_usd:g} "
                                f"= ${expected_mrr:,.0f}/mo, not ${self.mrr_usd:,.0f}/mo."
                            ),
                        )
                    )

        # 2. Сверка заявленного удержания с оттоком
        if self.churn_monthly_pct is not None and self.churn_monthly_pct > 0:
            implied_lifetime = 100.0 / self.churn_monthly_pct
            calc["implied_lifetime_months"] = round(implied_lifetime, 1)
            if (
                self.stated_retention_months is not None
                and self.stated_retention_months > implied_lifetime * 1.4
            ):
                flags.append(
                    AuditFlag(
                        code="RETENTION_MISMATCH",
                        severity="CRITICAL",
                        field="stated_retention_months",
                        previous_value=round(implied_lifetime, 1),
                        new_value=self.stated_retention_months,
                        message=(
                            f"At {self.churn_monthly_pct:g}% monthly churn, average lifetime "
                            f"is {implied_lifetime:.1f} months — not {self.stated_retention_months:g}."
                        ),
                    )
                )

        # 3. LTV, LTV/CAC и Payback (только если известны цена, маржа и отток)
        if (
            self.price_monthly_usd is not None
            and self.gross_margin_pct is not None
            and self.churn_monthly_pct is not None
            and self.gross_margin_pct > 0
            and self.churn_monthly_pct > 0
        ):
            margin = self.gross_margin_pct / 100.0
            churn = self.churn_monthly_pct / 100.0
            gross_profit_mo = self.price_monthly_usd * margin
            ltv = gross_profit_mo / churn
            calc["ltv_usd"] = round(ltv, 2)

            if self.cac_usd is not None and self.cac_usd > 0:
                ltv_cac = ltv / self.cac_usd
                payback_mo = self.cac_usd / gross_profit_mo
                calc["ltv_cac_ratio"] = round(ltv_cac, 2)
                calc["payback_months"] = round(payback_mo, 1)

                if ltv_cac < 1.0:
                    flags.append(
                        AuditFlag(
                            code="NEGATIVE_UNIT_ECONOMICS",
                            severity="CRITICAL",
                            field="cac_usd",
                            message=(
                                f"LTV (${ltv:,.0f}) is below CAC (${self.cac_usd:,.0f}). "
                                f"You lose money on every customer."
                            ),
                        )
                    )
                elif ltv_cac < 3.0:
                    flags.append(
                        AuditFlag(
                            code="WEAK_LTV_CAC",
                            severity="WARNING",
                            field="cac_usd",
                            message=(
                                f"LTV:CAC is {ltv_cac:.1f}x — below the healthy 3x bar."
                            ),
                        )
                    )
                if payback_mo > 18:
                    flags.append(
                        AuditFlag(
                            code="SLOW_PAYBACK",
                            severity="WARNING",
                            field="cac_usd",
                            message=f"CAC payback takes {payback_mo:.1f} months (>18 mo).",
                        )
                    )
        elif (
            self.cac_usd is not None
            and self.price_monthly_usd is not None
            and self.price_monthly_usd > 0
            and self.cac_usd > self.price_monthly_usd * 12
        ):
            flags.append(
                AuditFlag(
                    code="HIGH_CAC_VS_PRICE",
                    severity="WARNING",
                    field="cac_usd",
                    message=(
                        f"CAC (${self.cac_usd:,.0f}) exceeds a full year of "
                        f"gross revenue (${self.price_monthly_usd * 12:,.0f})."
                    ),
                )
            )

        self.computed = calc
        self.math_flags = flags

    def all_flags_prompt_note(self) -> str:
        """Короткая заметка для вставки в system prompt следующего хода."""
        items = self.contradictions[-2:] + self.math_flags[:2]
        if not items:
            return "No math contradictions detected yet."
        return "\n".join(f"- [{f.severity}] {f.message}" for f in items)