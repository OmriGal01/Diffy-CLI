"""JSON persistence for expense records."""
import json
import os
from typing import Dict, List, Union

Expense = Dict[str, Union[float, str]]


def load_expenses(file_path: str) -> List[Expense]:
    """Load expenses from a JSON file.

    Returns an empty list if the file does not exist or cannot be
    parsed (missing/corrupt data is treated as "no expenses yet").
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def save_expenses(file_path: str, expenses: List[Expense]) -> None:
    """Write the given expense records to a JSON file."""
    with open(file_path, 'w') as f:
        json.dump(expenses, f, indent=2)
