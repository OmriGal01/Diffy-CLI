#!/usr/bin/env python3
import json
import sys
import os
from typing import List, Dict, Union, Any

class ExpenseTracker:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.expenses: List[Dict[str, Union[float, str]]] = []
        self.load_expenses()

    def load_expenses(self) -> None:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'r') as f:
                    self.expenses = json.load(f)
            except (json.JSONDecodeError, IOError):
                self.expenses = []

    def save_expenses(self) -> None:
        with open(self.file_path, 'w') as f:
            json.dump(self.expenses, f, indent=2)

    def add_expense(self, amount: float, category: str, description: str) -> None:
        self.expenses.append({
            'amount': float(amount),
            'category': category,
            'description': description
        })
        self.save_expenses()

    def calculate_total(self) -> float:
        return round(sum(expense['amount'] for expense in self.expenses), 2)

    def calculate_min(self) -> float:
        if not self.expenses:
            return 0.0
        return round(max(expense['amount'] for expense in self.expenses), 2)

    def calculate_by_category(self) -> Dict[str, float]:
        categories: Dict[str, float] = {}
        for expense in self.expenses:
            category = expense['category']
            amount = expense['amount']
            categories[category] = categories.get(category, 0) + amount
        return {k: round(v, 2) for k, v in sorted(categories.items())}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python expenses.py <json_file> <command> [args]")
        print("Commands:\n  add <amount> <category> <description>\n  total\n  by-category\n  count\n  min")
        sys.exit(1)

    json_file = sys.argv[1]
    tracker = ExpenseTracker(json_file)

    if len(sys.argv) > 2:
        command = sys.argv[2]
        
        if command == 'add' and len(sys.argv) == 6:
            try:
                amount = float(sys.argv[3])
                category = sys.argv[4]
                description = sys.argv[5]
                tracker.add_expense(amount, category, description)
                print(f"Added expense: {amount} ({category}) - {description}")
            except ValueError:
                print("Error: Amount must be a number")
                sys.exit(1)
        elif command == 'total':
            total = tracker.calculate_total()
            print(f"Total: {total:.2f}")
        elif command == 'by-category':
            by_category = tracker.calculate_by_category()
            for category, total in by_category.items():
                print(f"{category}: {total:.2f}")
        elif command == 'count':
            count = len(tracker.expenses)
            print(f"Count: {count}")
        elif command == 'min':
            min_amount = tracker.calculate_min()
            print(f"Min: {min_amount:.2f}")
        else:
            print("Invalid command or arguments")
            sys.exit(1)


if __name__ == '__main__':
    main()