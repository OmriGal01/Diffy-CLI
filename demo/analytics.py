"""Pure calculation functions over expense records.

These helpers never touch the filesystem; they take the list of
expense records and return computed values.
"""
from typing import Dict, List, Union

Expense = Dict[str, Union[float, str]]


def calculate_total(expenses: List[Expense]) -> float:
    """Sum of all expense amounts, rounded to 2 decimal places."""
    return round(sum(expense['amount'] for expense in expenses), 2)


def calculate_average(expenses: List[Expense]) -> float:
    """Mean expense amount rounded to 2 decimals (0.0 when empty)."""
    if not expenses:
        return 0.0
    return round(sum(expense['amount'] for expense in expenses) / len(expenses), 2)


def calculate_min(expenses: List[Expense]) -> float:
    """Smallest single expense amount (0.0 when there are no expenses)."""
    if not expenses:
        return 0.0
    return round(min(expense['amount'] for expense in expenses), 2)


def calculate_by_category(expenses: List[Expense]) -> Dict[str, float]:
    """Total per category, keyed alphabetically and rounded to 2 decimals."""
    categories: Dict[str, float] = {}
    for expense in expenses:
        category = expense['category']
        amount = expense['amount']
        categories[category] = categories.get(category, 0) + amount
    return {k: round(v, 2) for k, v in sorted(categories.items())}
