"""Safe, deterministic numerical reasoning using Python Decimal (never uses eval).

Supports a strict whitelist of operations with unit compatibility checks and
division-by-zero protection.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, getcontext
from typing import Optional

from app.schemas import (
    CalculationOperand,
    CalculationOperation,
    CalculationTrace,
    ModelOperand,
)

getcontext().prec = 28

_NUMBER_RE = re.compile(r"([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)")

# Scale groups allow safe deterministic conversion within the same base family.
_UNIT_CANONICAL: dict[str, tuple[str, Decimal]] = {
    "%": ("percent", Decimal("1")),
    "percent": ("percent", Decimal("1")),
    "percentage": ("percent", Decimal("1")),
    "pct": ("percent", Decimal("1")),
    "lakh": ("scale_in", Decimal("100000")),
    "lakhs": ("scale_in", Decimal("100000")),
    "inr lakh": ("inr", Decimal("100000")),
    "inr lakhs": ("inr", Decimal("100000")),
    "rs lakh": ("inr", Decimal("100000")),
    "rs lakhs": ("inr", Decimal("100000")),
    "crore": ("scale_in", Decimal("10000000")),
    "crores": ("scale_in", Decimal("10000000")),
    "inr crore": ("inr", Decimal("10000000")),
    "inr crores": ("inr", Decimal("10000000")),
    "inr": ("inr", Decimal("1")),
    "rs": ("inr", Decimal("1")),
    "rupee": ("inr", Decimal("1")),
    "rupees": ("inr", Decimal("1")),
    "usd": ("usd", Decimal("1")),
    "$": ("usd", Decimal("1")),
    "usd thousand": ("usd", Decimal("1000")),
    "usd thousands": ("usd", Decimal("1000")),
    "usd million": ("usd", Decimal("1000000")),
    "usd millions": ("usd", Decimal("1000000")),
    "usd billion": ("usd", Decimal("1000000000")),
    "usd billions": ("usd", Decimal("1000000000")),
    "eur": ("eur", Decimal("1")),
    "€": ("eur", Decimal("1")),
    "eur million": ("eur", Decimal("1000000")),
    "eur millions": ("eur", Decimal("1000000")),
    "gbp": ("gbp", Decimal("1")),
    "£": ("gbp", Decimal("1")),
    "thousand": ("count", Decimal("1000")),
    "thousands": ("count", Decimal("1000")),
    "million": ("count", Decimal("1000000")),
    "millions": ("count", Decimal("1000000")),
    "billion": ("count", Decimal("1000000000")),
    "billions": ("count", Decimal("1000000000")),
    "kw": ("power_w", Decimal("1000")),
    "mw": ("power_w", Decimal("1000000")),
    "w": ("power_w", Decimal("1")),
    "v": ("volt", Decimal("1")),
    "kv": ("volt", Decimal("1000")),
    "ms": ("time_s", Decimal("0.001")),
    "s": ("time_s", Decimal("1")),
    "sec": ("time_s", Decimal("1")),
    "seconds": ("time_s", Decimal("1")),
    "hour": ("time_s", Decimal("3600")),
    "hours": ("time_s", Decimal("3600")),
    "kg": ("mass_g", Decimal("1000")),
    "g": ("mass_g", Decimal("1")),
}


class CalculationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def parse_decimal(raw: str) -> Decimal:
    """Parse a numeric string (handling currency signs, commas, parentheses negatives, %)."""
    s = raw.strip()
    if not s:
        raise CalculationError("EMPTY_OPERAND", "Operand value is empty.")
    negative_paren = s.startswith("(") and s.endswith(")")
    if negative_paren:
        s = s[1:-1].strip()
    s = s.replace("−", "-")  # unicode minus
    m = _NUMBER_RE.search(s)
    if not m:
        raise CalculationError("INVALID_NUMBER", f"Could not parse numeric value from {raw!r}.")
    token = m.group(1).replace(",", "")
    try:
        val = Decimal(token)
    except InvalidOperation as exc:
        raise CalculationError("INVALID_NUMBER", f"Invalid decimal {token!r}.") from exc
    if negative_paren and val > 0:
        val = -val
    return val


def _normalize_unit_string(unit: Optional[str]) -> str:
    if not unit:
        return ""
    clean = re.sub(r"[₹]", "inr ", unit.lower())
    clean = re.sub(r"[^a-z0-9$€£%\s]", " ", clean)
    clean = " ".join(clean.split())
    return clean


def _unit_info(unit: Optional[str]) -> tuple[str, Decimal, str]:
    norm = _normalize_unit_string(unit)
    if not norm:
        return ("", Decimal("1"), "")
    if norm in _UNIT_CANONICAL:
        fam, mult = _UNIT_CANONICAL[norm]
        return (fam, mult, norm)
    # Match compound phrases like "inr lakhs per year" -> base unit if unambiguous
    for key in sorted(_UNIT_CANONICAL.keys(), key=len, reverse=True):
        if key == norm:
            fam, mult = _UNIT_CANONICAL[key]
            return (fam, mult, norm)
    return (norm, Decimal("1"), norm)


def _format_decimal(val: Decimal, places: int = 2) -> str:
    q = Decimal(10) ** -places
    rounded = val.quantize(q, rounding=ROUND_HALF_UP)
    s = f"{rounded:,f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def execute_calculation(
    operation: CalculationOperation,
    raw_operands: list[ModelOperand],
) -> CalculationTrace:
    """Execute a whitelisted deterministic Decimal computation with unit validation."""
    if not raw_operands:
        raise CalculationError("NO_OPERANDS", "Calculation requires at least one operand.")
    if operation in {"difference", "ratio", "percentage_change"} and len(raw_operands) != 2:
        raise CalculationError(
            "OPERAND_COUNT",
            f"Operation '{operation}' requires exactly 2 operands, got {len(raw_operands)}.",
        )
    if operation in {"average", "min", "max", "comparison", "sum", "product"} and len(raw_operands) < 2:
        if operation not in {"sum", "min", "max"}:
            raise CalculationError(
                "OPERAND_COUNT",
                f"Operation '{operation}' requires at least 2 operands, got {len(raw_operands)}.",
            )

    parsed_operands: list[CalculationOperand] = []
    values: list[Decimal] = []
    unit_infos: list[tuple[str, Decimal, str]] = []

    for op in raw_operands:
        dec = parse_decimal(op.raw_value)
        info = _unit_info(op.unit)
        values.append(dec)
        unit_infos.append(info)
        parsed_operands.append(
            CalculationOperand(
                label=op.label,
                raw_value=op.raw_value,
                value=str(dec),
                unit=op.unit.strip() or None,
                evidence_id=op.evidence_id,
                page=op.page,
            )
        )

    # Validate unit compatibility for additive/comparative/ratio operations
    families = {fam for fam, _, _ in unit_infos if fam}
    scaled_values = list(values)
    result_unit: Optional[str] = next((u.strip() for u in [o.unit for o in raw_operands] if u and u.strip()), None)

    if operation != "product":
        # Allow pure unit + scaled unit mismatch check (e.g., USD vs EUR -> error; lakhs vs crores -> convert!)
        if len(families) > 1:
            # Allow generic scale_in <-> inr if one says "lakhs" and another says "INR lakhs"
            if families == {"scale_in", "inr"}:
                pass
            else:
                raise CalculationError(
                    "UNIT_MISMATCH",
                    f"Incompatible operand units: {sorted(families)}.",
                )
        if families:
            # Convert all operands to the first specified operand's unit scale
            ref_idx = next(i for i, (f, _, _) in enumerate(unit_infos) if f)
            ref_fam, ref_mult, _ = unit_infos[ref_idx]
            result_unit = raw_operands[ref_idx].unit.strip() or None
            for i, (fam, mult, _) in enumerate(unit_infos):
                if fam and mult != ref_mult and (fam == ref_fam or {fam, ref_fam} == {"scale_in", "inr"}):
                    scaled_values[i] = (values[i] * mult) / ref_mult
                    parsed_operands[i].value = str(scaled_values[i])

    # Compute result
    if operation == "sum":
        res = sum(scaled_values, Decimal("0"))
        formula = " + ".join(f"{o.label} ({_format_decimal(v)})" for o, v in zip(parsed_operands, scaled_values))
        formatted = f"{_format_decimal(res)}" + (f" {result_unit}" if result_unit else "")
    elif operation == "average":
        res = sum(scaled_values, Decimal("0")) / Decimal(len(scaled_values))
        formula = f"sum({', '.join(_format_decimal(v) for v in scaled_values)}) / {len(scaled_values)}"
        formatted = f"{_format_decimal(res)}" + (f" {result_unit}" if result_unit else "")
    elif operation == "min":
        idx = min(range(len(scaled_values)), key=lambda i: scaled_values[i])
        res = scaled_values[idx]
        formula = f"min({', '.join(f'{o.label}={_format_decimal(v)}' for o, v in zip(parsed_operands, scaled_values))})"
        formatted = f"{parsed_operands[idx].label}: {_format_decimal(res)}" + (f" {result_unit}" if result_unit else "")
    elif operation == "max":
        idx = max(range(len(scaled_values)), key=lambda i: scaled_values[i])
        res = scaled_values[idx]
        formula = f"max({', '.join(f'{o.label}={_format_decimal(v)}' for o, v in zip(parsed_operands, scaled_values))})"
        formatted = f"{parsed_operands[idx].label}: {_format_decimal(res)}" + (f" {result_unit}" if result_unit else "")
    elif operation == "difference":
        a, b = scaled_values[0], scaled_values[1]
        res = a - b
        formula = f"{parsed_operands[0].label} ({_format_decimal(a)}) - {parsed_operands[1].label} ({_format_decimal(b)})"
        formatted = f"{_format_decimal(res)}" + (f" {result_unit}" if result_unit else "")
    elif operation == "ratio":
        a, b = scaled_values[0], scaled_values[1]
        if b == 0:
            raise CalculationError("DIVISION_BY_ZERO", "Cannot compute ratio with zero denominator.")
        res = a / b
        result_unit = "ratio"
        formula = f"{_format_decimal(a)} / {_format_decimal(b)}"
        formatted = f"{_format_decimal(res, places=4)}"
    elif operation == "percentage_change":
        # Convention: operand[0] = baseline/old value, operand[1] = new value
        old_val, new_val = scaled_values[0], scaled_values[1]
        if old_val == 0:
            raise CalculationError("DIVISION_BY_ZERO", "Cannot compute percentage change from zero baseline.")
        res = ((new_val - old_val) / abs(old_val)) * Decimal("100")
        result_unit = "%"
        formula = f"(({_format_decimal(new_val)} - {_format_decimal(old_val)}) / |{_format_decimal(old_val)}|) * 100"
        formatted = f"{_format_decimal(res, places=2)}%"
    elif operation == "comparison":
        a, b = scaled_values[0], scaled_values[1]
        diff = a - b
        res = diff
        if len(scaled_values) > 2:
            hi = max(range(len(scaled_values)), key=lambda i: scaled_values[i])
            lo = min(range(len(scaled_values)), key=lambda i: scaled_values[i])
            res = scaled_values[hi] - scaled_values[lo]
            formula = f"max({parsed_operands[hi].label}={_format_decimal(scaled_values[hi])}) vs min({parsed_operands[lo].label}={_format_decimal(scaled_values[lo])})"
            formatted = (
                f"Highest: {parsed_operands[hi].label} ({_format_decimal(scaled_values[hi])}"
                + (f" {result_unit}" if result_unit else "")
                + f"); Lowest: {parsed_operands[lo].label} ({_format_decimal(scaled_values[lo])}"
                + (f" {result_unit}" if result_unit else "")
                + f"); Spread: {_format_decimal(res)}"
                + (f" {result_unit}" if result_unit else "")
            )
        else:
            rel = "equal to" if diff == 0 else ("greater than" if diff > 0 else "less than")
            formula = f"compare({parsed_operands[0].label}={_format_decimal(a)}, {parsed_operands[1].label}={_format_decimal(b)})"
            formatted = (
                f"{parsed_operands[0].label} ({_format_decimal(a)}) is {rel} "
                f"{parsed_operands[1].label} ({_format_decimal(b)}); difference = {_format_decimal(abs(diff))}"
                + (f" {result_unit}" if result_unit else "")
            )
    elif operation == "product":
        res = Decimal("1")
        for v in values:
            res *= v
        formula = " * ".join(f"{o.label} ({_format_decimal(v)})" for o, v in zip(parsed_operands, values))
        formatted = f"{_format_decimal(res)}"
    else:
        raise CalculationError("UNSUPPORTED_OPERATION", f"Operation '{operation}' is not permitted.")

    return CalculationTrace(
        operation=operation,
        operands=parsed_operands,
        result=str(res.normalize()) if res != 0 else "0",
        unit=result_unit,
        formula=formula,
        formatted_result=formatted,
    )
