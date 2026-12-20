from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rateattest.money import MoneyError, is_rounding_unit, round_money, to_decimal


@pytest.mark.parametrize("value,expected", [("1530", "1530"), ("1,530.50", "1530.50"), (7, "7"), (Decimal("0.1"), "0.1")])
def test_to_decimal_accepts_exact_inputs(value, expected):
    assert to_decimal(value) == Decimal(expected)


@pytest.mark.parametrize("value", [0.1, 1530.0, True, "", "abc", "NaN", "Infinity", None])
def test_to_decimal_refuses_floats_and_junk(value):
    with pytest.raises(MoneyError):
        to_decimal(value)


@pytest.mark.parametrize(
    "amount,unit,expected",
    [
        ("2.5", "1", "3"),  # half-up, not banker's rounding (which would give 2)
        ("3.5", "1", "4"),
        ("-2.5", "1", "-3"),  # half away from zero
        ("0.125", "0.01", "0.13"),
        ("0.124", "0.01", "0.12"),
        ("1530.4999", "1", "1530"),
    ],
)
def test_round_half_up(amount, unit, expected):
    assert round_money(Decimal(amount), Decimal(unit)) == Decimal(expected)


@pytest.mark.parametrize("unit", ["0.05", "10", "0", "-1"])
def test_round_rejects_odd_units(unit):
    assert not is_rounding_unit(Decimal(unit))
    with pytest.raises(MoneyError):
        round_money(Decimal("1"), Decimal(unit))


amounts = st.decimals(min_value=-10**9, max_value=10**9, allow_nan=False, allow_infinity=False, places=6)
units = st.sampled_from([Decimal("1"), Decimal("0.1"), Decimal("0.01")])


@given(amounts, units)
def test_rounding_is_idempotent_and_close(amount, unit):
    once = round_money(amount, unit)
    assert round_money(once, unit) == once
    assert abs(once - amount) <= unit / 2


@given(st.lists(amounts, min_size=1, max_size=50), units)
def test_total_of_rounded_lines_is_exact(lines, unit):
    # Proposal section 8: totals are the sum of rounded lines, so a worksheet adds up exactly.
    rounded = [round_money(x, unit) for x in lines]
    total = sum(rounded, Decimal(0))
    assert round_money(total, unit) == total
