"""Fictional recruiter demo, recreated only on entry or explicit reset."""
from dataclasses import replace
from random import Random

import pandas as pd

from .categorization import STARTER_DATA, starter_model
from .database import GuestDatabase
from .transactions import Expense, today

RECURRING = (
    ("Apartment rent", "Bills", 1850000), ("Home broadband", "Bills", 89900),
    ("Netflix subscription", "Entertainment", 49900), ("Metro commute pass", "Transport", 115000),
)


def create_demo():
    db = GuestDatabase()
    try:
        db.initialize()
        with db.connect(write=True) as conn:
            conn.execute("INSERT INTO users VALUES (1, ?, ?, ?)", ("fictional-demo", b"", b""))
        current = pd.Period(today(), freq="M")
        rng = Random(42)
        expenses = []
        for offset in range(24, -1, -1):
            month = current - offset
            last_day = today().day if offset == 0 else 28
            entries = [(1, "Design studio salary", "Salary", 6450000 + (24 - offset) * 35000, "Income")]
            if offset % 4 == 0:
                entries.append((8, "Freelance design project", "Freelance", rng.randint(650000, 1200000), "Income"))
            for index, (description, category, amount) in enumerate(RECURRING, 2):
                entries.append((index, description, category, amount, "Expense"))
            for index, (category, examples) in enumerate(STARTER_DATA.items(), 1):
                for item in range(2 if category in ("Food", "Transport") else 1):
                    description = examples[(offset + item * 3) % len(examples)]
                    entries.append((index * 3 + item, description, category, rng.randint(150, 2400) * 100, "Expense"))
            if offset in (4, 14):
                entries.append((18, "Electronics repair", "Shopping", 4799900, "Expense"))
            for day, description, category, paise, kind in entries:
                if day <= last_day:
                    expenses.append(Expense(f"{month}-{day:02d}", description, paise, category, kind))
        classifier, _ = starter_model()
        expense_rows = [item for item in expenses if item.kind == "Expense"]
        predictions = iter(classifier.predict_many([item.description for item in expense_rows]))
        # Earlier fictional rows provide hand-labeled feedback. The latest months
        # remain available for trying corrections and illustrate prediction volume.
        cutoff = str(current - 6)
        batch = [(replace(item, prediction=next(predictions), reviewed=item.date[:7] < cutoff), 1)
                 if item.kind == "Expense" else (item, 1) for item in expenses]
        db.import_expenses(1, batch)
        for offset in range(25):
            for category, budget in {"Bills": 2100000, "Food": 550000, "Transport": 500000,
                                     "Entertainment": 250000, "Shopping": 380000}.items():
                db.save_budget(1, str(current - offset), category, budget)
        return db
    except BaseException:
        db.close()
        raise

