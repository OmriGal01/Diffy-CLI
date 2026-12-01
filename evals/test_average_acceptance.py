"""Hidden acceptance test for the Milestone 5/7 'average' CLI feature.

Kept strictly outside demo/, prompts, and the semantic search index so neither
compared model ever sees this test during development. Tests the black-box CLI
contract (not internal helper names) on new inputs requiring 2-decimal rounding.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Resolves to /workspace/expenses.py when staged into the Docker sandbox under tests/,
# or demo/expenses.py if invoked locally.
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
EXPENSES_SCRIPT = WORKSPACE_ROOT / "expenses.py"


def _run_expenses(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(EXPENSES_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def test_average_acceptance_empty_rounding_and_usage(tmp_path: Path) -> None:
    data_file = tmp_path / "hidden_acceptance_expenses.json"

    # 1. Empty expense file must report 0.00.
    empty_run = _run_expenses(str(data_file), "average")
    assert empty_run.stdout.strip() == "Average: 0.00"

    # 2. New input testing repeating-decimal rounding up: (1.00 + 2.00 + 2.00) / 3 = 1.6666... -> 1.67.
    _run_expenses(str(data_file), "add", "1.00", "food", "apple")
    _run_expenses(str(data_file), "add", "2.00", "food", "bagel")
    _run_expenses(str(data_file), "add", "2.00", "transport", "ticket")

    rounded_up = _run_expenses(str(data_file), "average")
    assert rounded_up.stdout.strip() == "Average: 1.67"

    # 3. Adding 4.33 tests rounding down: (1.00 + 2.00 + 2.00 + 4.33) / 4 = 2.3325 -> 2.33.
    _run_expenses(str(data_file), "add", "4.33", "books", "notebook")

    rounded_down = _run_expenses(str(data_file), "average")
    assert rounded_down.stdout.strip() == "Average: 2.33"

    # 4. Usage output with missing arguments must list the 'average' command.
    usage_run = _run_expenses(check=False)
    combined_usage = (usage_run.stdout + "\n" + usage_run.stderr).lower()
    assert "average" in combined_usage
