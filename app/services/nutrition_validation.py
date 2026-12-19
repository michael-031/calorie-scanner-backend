"""Atwater energy sanity validator (flag-only, never silently auto-repairs)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_EXEMPT_TERMS_RE = re.compile(
    r"\b(alcohol|ethanol|erythritol|sorbitol|xylitol|maltitol|mannitol|isomalt|polyols?|sugar\s+alcohols?)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class AtwaterResult:
    valid: bool
    skipped: bool
    expected_kcal: float
    reported_kcal: float
    warning: Optional[str] = None
    skip_reason: Optional[str] = None


def validate_atwater(
    kcal: float,
    protein_g: float,
    carbs_g: float,
    fat_g: float,
    fiber_g: float = 0.0,
    *,
    raw_text: str = "",
) -> AtwaterResult:
    """Validate reported calories against the Atwater equation (with v1.2 exemptions).

    Equation:
        expected = 4*P + 4*max(0, C - Fiber) + 2*Fiber + 9*F
        valid iff abs(kcal - expected) <= max(0.25 * kcal, 20.0)

    Exemptions: kcal < 40, or raw_text mentions alcohol / polyols / sugar alcohols.
    """
    reported = max(0.0, float(kcal))
    p = max(0.0, float(protein_g))
    c = max(0.0, float(carbs_g))
    f = max(0.0, float(fat_g))
    fib = max(0.0, float(fiber_g))
    expected = round(4.0 * p + 4.0 * max(0.0, c - fib) + 2.0 * fib + 9.0 * f, 1)

    if reported < 40.0:
        return AtwaterResult(
            valid=True,
            skipped=True,
            expected_kcal=expected,
            reported_kcal=reported,
            skip_reason="low_kcal_exemption",
        )

    if raw_text and _EXEMPT_TERMS_RE.search(raw_text):
        return AtwaterResult(
            valid=True,
            skipped=True,
            expected_kcal=expected,
            reported_kcal=reported,
            skip_reason="alcohol_or_polyol_exemption",
        )

    tolerance = max(0.25 * reported, 20.0)
    diff = abs(reported - expected)
    if diff <= tolerance:
        return AtwaterResult(
            valid=True,
            skipped=False,
            expected_kcal=expected,
            reported_kcal=reported,
        )

    ratio_note = ""
    if expected > 10.0 and 3.5 <= (reported / expected) <= 4.8:
        ratio_note = " Possible kJ entered as kcal (~4.18× ratio)."
    elif expected > 10.0 and (reported / expected >= 8.0 or reported / expected <= 0.125):
        ratio_note = " Possible 10× decimal/typo mismatch."

    warning = (
        f"Atwater check flagged: reported {reported:g} kcal vs macro-implied {expected:g} kcal "
        f"(diff {diff:g} > tol {tolerance:.1f}). Please verify label.{ratio_note}"
    )
    return AtwaterResult(
        valid=False,
        skipped=False,
        expected_kcal=expected,
        reported_kcal=reported,
        warning=warning,
    )
