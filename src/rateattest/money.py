"""Money and exact-decimal helpers.

Rules (from the proposal, section 8):
- Every amount is a decimal.Decimal. Floats are refused, because 0.1 + 0.2 != 0.3 in floating point.
- Rounding is half-up to the unit the approved rule names, and it happens only through round_money().
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = ["to_decimal", "round_money", "is_rounding_unit", "MoneyError"]


class MoneyError(ValueError):
    """Raised when a value cannot be treated as an exact decimal amount."""


def to_decimal(value: object) -> Decimal:
    """Convert a value to Decimal without ever passing through a float.

    Accepts Decimal, int and str (the way amounts arrive in CSV exports).
    Refuses float and bool, and refuses NaN or infinity.
    """
    if isinstance(value, bool):  # bool is a subclass of int; True must not become 1
        raise MoneyError(f"booleans are not amounts: {value!r}")
    if isinstance(value, float):
        raise MoneyError(
            f"float {value!r} refused: pass amounts as str or Decimal to keep them exact"
        )
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            raise MoneyError("empty string is not an amount")
        try:
            result = Decimal(text)
        except InvalidOperation as exc:
            raise MoneyError(f"not a number: {value!r}") from exc
    else:
        raise MoneyError(f"unsupported type for an amount: {type(value).__name__}")

    if not result.is_finite():
        raise MoneyError(f"amount must be finite: {value!r}")
    return result


def is_rounding_unit(unit: Decimal) -> bool:
    """True for 1, 0.1, 0.01, ... (a power of ten no larger than one)."""
    if not isinstance(unit, Decimal) or not unit.is_finite() or unit <= 0:
        return False
    exponent = unit.normalize().as_tuple().exponent
    return exponent <= 0 and unit.normalize() == Decimal(1).scaleb(exponent)


def round_money(amount: Decimal, unit: Decimal) -> Decimal:
    """Round half-up to the given unit, e.g. Decimal("1") or Decimal("0.01").

    This is the only rounding function in RateAttest.
    """
    if not isinstance(amount, Decimal) or not isinstance(unit, Decimal):
        raise MoneyError("round_money takes Decimal amount and Decimal unit")
    if not is_rounding_unit(unit):
        raise MoneyError(f"rounding unit must be 1, 0.1, 0.01 ...: {unit}")
    return amount.quantize(unit, rounding=ROUND_HALF_UP)
