"""Unit tests for the deterministic Python Decimal calculator."""

from __future__ import annotations

import pytest

from app.reasoning.calculator import CalculationError, execute_calculation, parse_decimal
from app.schemas import ModelOperand


def _op(label: str, raw: str, unit: str = "", eid: str = "p3-table1-r1-c1", page: int = 3) -> ModelOperand:
    return ModelOperand(label=label, raw_value=raw, unit=unit, evidence_id=eid, page=page)


def test_parse_decimal_variants() -> None:
    assert str(parse_decimal("₹1,234.50 lakhs")) == "1234.50"
    assert str(parse_decimal("(42.5)")) == "-42.5"
    assert str(parse_decimal("−18.2%")) == "-18.2"
    assert str(parse_decimal("0.1")) == "0.1"


def test_exact_decimal_sum_no_float_drift() -> None:
    trace = execute_calculation("sum", [_op("A", "0.1"), _op("B", "0.2")])
    assert trace.result == "0.3"
    assert trace.formatted_result == "0.3"


def test_percentage_change_financial() -> None:
    trace = execute_calculation(
        "percentage_change",
        [_op("Q3", "75.0", "INR lakhs"), _op("Q4", "89.0", "INR lakhs")],
    )
    assert trace.formatted_result == "18.67%"
    assert trace.unit == "%"


def test_average_and_difference_with_scale_conversion() -> None:
    # 1 INR crore == 100 INR lakhs
    trace = execute_calculation(
        "sum",
        [_op("Domestic", "50", "INR lakhs"), _op("Bonus", "1", "INR crore")],
    )
    assert trace.formatted_result == "150 INR lakhs"

    diff = execute_calculation(
        "difference",
        [_op("West", "64.5", "INR lakhs"), _op("APAC", "20.5", "INR lakhs")],
    )
    assert diff.formatted_result == "44 INR lakhs"

    avg = execute_calculation("average", [_op("A", "10"), _op("B", "20"), _op("C", "30")])
    assert avg.formatted_result == "20"


def test_min_max_ratio_comparison_product() -> None:
    ops = [_op("North", "47.5", "INR lakhs"), _op("West", "64.5", "INR lakhs"), _op("APAC", "20.5", "INR lakhs")]
    assert "West" in execute_calculation("max", ops).formatted_result
    assert "APAC" in execute_calculation("min", ops).formatted_result
    assert "Spread: 44" in execute_calculation("comparison", ops).formatted_result
    assert execute_calculation("ratio", [_op("Q4", "89"), _op("Q3", "75")]).formatted_result == "1.1867"
    assert execute_calculation("product", [_op("Units", "10"), _op("Price", "2.5")]).formatted_result == "25"


def test_unit_mismatch_raises() -> None:
    with pytest.raises(CalculationError) as exc:
        execute_calculation("sum", [_op("US", "10", "USD"), _op("EU", "10", "EUR")])
    assert exc.value.code == "UNIT_MISMATCH"


def test_division_by_zero_guards() -> None:
    with pytest.raises(CalculationError) as exc:
        execute_calculation("ratio", [_op("A", "10"), _op("B", "0")])
    assert exc.value.code == "DIVISION_BY_ZERO"

    with pytest.raises(CalculationError) as exc2:
        execute_calculation("percentage_change", [_op("Old", "0"), _op("New", "10")])
    assert exc2.value.code == "DIVISION_BY_ZERO"


def test_invalid_inputs_raise() -> None:
    with pytest.raises(CalculationError):
        execute_calculation("sum", [])
    with pytest.raises(CalculationError):
        execute_calculation("difference", [_op("OnlyOne", "10")])
    with pytest.raises(CalculationError):
        parse_decimal("not a number")
