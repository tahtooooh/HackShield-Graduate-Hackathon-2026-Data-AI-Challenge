"""Monetary validation and deductible calculations."""

from decimal import Decimal, InvalidOperation
from typing import Any


def parse_amount(value: Any) -> float:
    """Accept a finite, nonnegative amount with at most two decimal places."""
    # bool is a subclass of int, but True must never become a one-euro amount.
    if isinstance(value, bool):
        raise ValueError("A monetary amount cannot be a boolean.")

    try:
        amount = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Invalid monetary amount.") from error

    if not amount.is_finite() or amount < 0:
        raise ValueError("A monetary amount must be finite and nonnegative.")
    if amount != amount.quantize(Decimal("0.01")):
        raise ValueError("A monetary amount must have at most two decimal places.")

    return float(amount)


def calculate_payment(repair_amount: float, deductible: float) -> float:
    """Subtract the deductible without authorizing a negative payment."""
    # Decimal avoids binary floating-point rounding during subtraction.
    payment = Decimal(str(repair_amount)) - Decimal(str(deductible))
    return float(max(Decimal("0"), payment))
