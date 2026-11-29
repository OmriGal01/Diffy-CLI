"""Unit tests for the demo ExpenseTracker program."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from expenses import ExpenseTracker

EXPENSES_SCRIPT = Path(__file__).resolve().parent.parent / "expenses.py"


def test_add_and_calculate_total_persists_to_disk(tmp_path: Path) -> None:
    data_file = tmp_path / "expenses.json"
    tracker = ExpenseTracker(str(data_file))

    tracker.add_expense(10.50, "food", "lunch")
    tracker.add_expense(5.25, "transport", "bus")

    assert tracker.calculate_total() == 15.75

    # Reload from disk to confirm expenses were persisted properly.
    reloaded = ExpenseTracker(str(data_file))
    assert len(reloaded.expenses) == 2
    assert reloaded.calculate_total() == 15.75


def test_calculate_by_category_groups_and_sorts_alphabetically(tmp_path: Path) -> None:
    data_file = tmp_path / "expenses.json"
    tracker = ExpenseTracker(str(data_file))

    tracker.add_expense(12.00, "transport", "train")
    tracker.add_expense(8.50, "food", "sandwich")
    tracker.add_expense(4.25, "food", "coffee")

    by_category = tracker.calculate_by_category()
    assert list(by_category.keys()) == ["food", "transport"]
    assert by_category == {"food": 12.75, "transport": 12.00}


def test_calculate_min_handles_empty_and_non_empty(tmp_path: Path) -> None:
    data_file = tmp_path / "expenses.json"
    tracker = ExpenseTracker(str(data_file))

    assert tracker.calculate_min() == 0.0

    tracker.add_expense(19.99, "books", "novel")
    tracker.add_expense(3.50, "food", "tea")
    tracker.add_expense(8.00, "food", "snack")

    assert tracker.calculate_min() == 3.50


def test_cli_commands_end_to_end(tmp_path: Path) -> None:
    data_file = tmp_path / "cli_expenses.json"

    def run_cli(*args: str) -> str:
        completed = subprocess.run(
            [sys.executable, str(EXPENSES_SCRIPT), str(data_file), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout.strip()

    assert run_cli("min") == "Min: 0.00"
    assert run_cli("count") == "Count: 0"

    run_cli("add", "14.50", "food", "dinner")
    run_cli("add", "4.00", "transport", "metro")
    run_cli("add", "5.50", "food", "coffee")

    assert run_cli("total") == "Total: 24.00"
    assert run_cli("count") == "Count: 3"
    assert run_cli("min") == "Min: 4.00"
    assert run_cli("by-category") == "food: 20.00\ntransport: 4.00"
