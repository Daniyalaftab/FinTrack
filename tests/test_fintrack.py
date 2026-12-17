import csv
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from fintrack.analytics import anomaly_labels, forecast, month_totals, records_frame, sample_csv
from fintrack.auth import ACCOUNT_LIMIT, RateLimited, login, register, reserve_attempt, session_expired
from fintrack.database import Database
from fintrack.transactions import ValidationError, categorize, export_csv, parse_csv, validate_expense

HEADER = b"date,description,amount\n"
EXPENSE = b"2025-01-01,Metro ticket,35.10\n"
PASSWORD = "FinTrack test passphrase"


class ValidationTests(unittest.TestCase):
    def test_validation_and_categorization(self):
        expense = validate_expense("2024-02-29", "  Home   broadband ", "999.01")
        self.assertEqual((expense.description, expense.paise, expense.category), ("Home broadband", 99901, "Bills"))
        self.assertEqual(categorize("business service"), "Other")
        self.assertEqual(categorize("Paid water bill via Amazon"), "Bills")
        self.assertEqual(validate_expense("2025-01-01", "Cafe", "120", "Other").category, "Other")
        for bad in ("NaN", "1e3", "-2", "0", "1.001", "1000000.01", "₹50"):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                validate_expense("2025-01-01", "Taxi", bad)
        for bad in ("2025-02-29", "01/01/2025", "1999-12-31", "2100-01-01"):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                validate_expense(bad, "Taxi", "15")

    def test_csv_validates_entire_file_and_reports_bad_line(self):
        self.assertEqual(parse_csv(b"\xef\xbb\xbf" + HEADER + EXPENSE)[0][0].paise, 3510)
        with self.assertRaisesRegex(ValidationError, "Line 3"):
            parse_csv(HEADER + EXPENSE + b"2025-01-02,Invalid,NaN\n")
        for payload in (b"", b"x" * (2 * 1024 * 1024 + 1), HEADER + b"\xff", HEADER + EXPENSE * 10_001,
                        b"date,description,amount,amount\n", b"date,description,amount,unexpected\n",
                        HEADER + b'2025-01-01,"unterminated,10'):
            with self.subTest(length=len(payload)), self.assertRaises(ValidationError):
                parse_csv(payload)

    def test_report_escapes_spreadsheet_formulas(self):
        data = export_csv([dict(date="2025-01-01", description="=1+1", paise=1234,
                                category="Other", anomaly=True)])
        record = next(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(record["description"], "'=1+1")
        self.assertEqual(record["amount"], "12.34")
        self.assertEqual(record["anomaly"], "yes")


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Database(Path(self.temp.name) / "test.sqlite3")
        self.database.initialize()

    def test_password_hash_and_account_normalization(self):
        account = register(self.database, " Alice@Example.com ", PASSWORD, PASSWORD)
        self.assertEqual(login(self.database, "alice@example.com", PASSWORD), account)
        self.assertIsNone(login(self.database, "alice@example.com", "Wrong password"))
        self.assertIsNone(login(self.database, "missing@example.com", PASSWORD))
        with self.database.connect() as connection:
            stored = connection.execute("SELECT salt, password_hash FROM users").fetchone()
        self.assertEqual(len(stored["salt"]), 16)
        self.assertEqual(len(stored["password_hash"]), 32)
        self.assertNotEqual(stored["password_hash"], PASSWORD.encode())
        with self.assertRaisesRegex(ValidationError, "match"):
            register(self.database, "bob@example.com", PASSWORD, "Another password")
        with self.assertRaisesRegex(ValidationError, "Could not create"):
            register(self.database, "ALICE@example.com", PASSWORD, PASSWORD)

    def test_expenses_are_isolated_and_reimports_are_idempotent(self):
        first = register(self.database, "first@example.com", PASSWORD, PASSWORD)
        second = register(self.database, "second@example.com", PASSWORD, PASSWORD)
        batch = parse_csv(HEADER + EXPENSE * 2)
        self.assertEqual(self.database.import_expenses(first.id, batch), (2, 0))
        self.assertEqual(self.database.import_expenses(first.id, batch), (0, 2))
        self.assertEqual(self.database.import_expenses(second.id, batch), (2, 0))
        item = self.database.expenses(first.id)[0]
        expense = validate_expense("2025-01-02", "Cafe", "91.00")
        self.assertFalse(self.database.edit_expense(second.id, item["id"], expense))
        self.assertFalse(self.database.delete_expense(second.id, item["id"]))
        self.assertTrue(self.database.edit_expense(first.id, item["id"], expense))
        self.assertEqual(self.database.import_expenses(first.id, batch), (0, 2))
        self.assertTrue(self.database.delete_expense(first.id, item["id"]))
        self.assertEqual(self.database.import_expenses(first.id, batch), (1, 1))
        self.assertEqual(len(self.database.expenses(second.id)), 2)
        self.database.add_expense(second.id, expense)
        self.assertEqual(len(self.database.expenses(second.id)), 3)

    def test_batch_limit_is_atomic(self):
        account = register(self.database, "capacity@example.com", PASSWORD, PASSWORD)
        with patch("fintrack.database.MAX_TRANSACTIONS", 1):
            with self.assertRaises(ValidationError):
                self.database.import_expenses(account.id, parse_csv(HEADER + EXPENSE * 2))
        self.assertEqual(len(self.database.expenses(account.id)), 0)

    def test_attempt_limit_is_atomic_persistent_and_expires(self):
        def attempt(_):
            try:
                reserve_attempt(self.database, {"user": ACCOUNT_LIMIT}, now=1000)
                return True
            except RateLimited:
                return False

        with ThreadPoolExecutor(max_workers=8) as executor:
            self.assertEqual(sum(executor.map(attempt, range(12))), ACCOUNT_LIMIT)
        fresh_instance = Database(self.database.path)
        with self.assertRaises(RateLimited) as error:
            reserve_attempt(fresh_instance, {"user": ACCOUNT_LIMIT}, now=1001)
        self.assertEqual(error.exception.retry_after, 899)
        reserve_attempt(fresh_instance, {"user": ACCOUNT_LIMIT}, now=1900)

    def test_aggregate_login_limit_blocks_new_scope(self):
        reserve_attempt(self.database, {"login": 1, "user-a": 5}, now=1000)
        with self.assertRaises(RateLimited):
            reserve_attempt(self.database, {"login": 1, "user-b": 5}, now=1001)
        with self.database.connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM auth_attempts").fetchone()[0], 2)


class AnalyticsTests(unittest.TestCase):
    def test_sample_is_valid_across_months_and_has_working_models(self):
        for current in pd.period_range("2024-01", "2025-12", freq="M"):
            with self.subTest(current=current):
                expenses = parse_csv(sample_csv(current))
                self.assertEqual(len(expenses), 122)
        current = pd.Period("2025-11", freq="M")
        expenses = parse_csv(sample_csv(current))
        frame = records_frame([(index, row.date, row.description, row.paise, row.category)
                               for index, (row, _) in enumerate(expenses)])
        model = anomaly_labels(frame["paise"])
        self.assertTrue(model[frame["description"] == "Electronics repair"].all())
        self.assertTrue(model[frame["description"] == "Metro ticket adjustment"].all())
        self.assertEqual(forecast(month_totals(frame), current).month, current + 1)

    def test_forecast_excludes_partial_month_and_refuses_gaps(self):
        months = pd.period_range("2025-01", "2025-04", freq="M")
        monthly = pd.Series([10_000, 20_000, 30_000, 900_000], index=months)
        current = months[-1]
        prediction = forecast(monthly, current)
        self.assertEqual(prediction.paise, 50_000)
        self.assertEqual(prediction.history_months, 3)
        self.assertIsNone(forecast(monthly.drop(months[1]), current))
        self.assertEqual(forecast(monthly, pd.Period("2025-07")).month, pd.Period("2025-05"))
        self.assertFalse(anomaly_labels(pd.Series([500] * 21)).any())

    def test_session_timeouts(self):
        self.assertFalse(session_expired(0, 9, 10))
        self.assertTrue(session_expired(0, 10, 1810))
        self.assertTrue(session_expired(0, 28799, 28800))


if __name__ == "__main__":
    unittest.main()
