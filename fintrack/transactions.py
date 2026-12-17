"""Server-side validation, categorization, and CSV parsing."""
import csv
import io
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 10_000
MAX_TRANSACTIONS = 25_000
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))
RULES = {
    "Food": ("zomato", "swiggy", "cafe", "restaurant", "grocery", "groceries", "coffee", "pizza", "bigbasket", "milk", "canteen"),
    "Shopping": ("amazon", "flipkart", "myntra", "clothing", "shoes", "stationery", "electronics"),
    "Transport": ("uber", "ola", "rapido", "fuel", "petrol", "parking", "metro", "train", "bus"),
    "Healthcare": ("pharmacy", "hospital", "clinic", "doctor", "medicine", "diagnostics"),
    "Entertainment": ("netflix", "spotify", "cinema", "movie", "concert", "hotstar", "gaming"),
    "Bills": ("rent", "electricity", "internet", "broadband", "recharge", "water bill", "insurance", "utility"),
}
CATEGORIES = (*RULES, "Other")
KINDS = ("Expense", "Income")
INCOME_CATEGORIES = ("Salary", "Freelance", "Other")
TRANSACTION_FIELDS = ("date", "description", "amount")


class ValidationError(ValueError):
    """A validation message safe to display in the application."""


@dataclass(frozen=True)
class Prediction:
    category: str
    source: str
    confidence: float | None
    version: str


@dataclass(frozen=True)
class Expense:
    date: str
    description: str
    paise: int
    category: str
    kind: str = "Expense"
    reviewed: bool = False
    prediction: Prediction | None = None


def today() -> date:
    return datetime.now(INDIA_TIME).date()


def categorize(description: str) -> str:
    # Prefer a phrase match over a generic word, then use rule order for ties.
    tokens = " " + " ".join(re.findall(r"\w+", description.casefold())) + " "
    category, score = "Other", 0
    for name, keywords in RULES.items():
        for keyword in keywords:
            words = keyword.count(" ") + 1
            if words > score and f" {keyword} " in tokens:
                category, score = name, words
    return category


def validate_expense(raw_date: str, description: str, amount: str, category: str = "Auto",
                     kind: str = "Expense", *, predictor=None, reviewed=False) -> Expense:
    if kind not in KINDS:
        raise ValidationError("Choose Expense or Income.")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", raw_date):
        raise ValidationError("Date must use YYYY-MM-DD.")
    try:
        parsed_date = date.fromisoformat(raw_date)
    except ValueError:
        raise ValidationError("Date must be a valid calendar date.") from None
    if not date(2000, 1, 1) <= parsed_date <= today():
        raise ValidationError("Date must be between 2000-01-01 and today (IST).")

    normalized = unicodedata.normalize("NFKC", description.strip())
    if len(description) > 500 or any(unicodedata.category(c).startswith("C") for c in normalized):
        raise ValidationError("Description must be plain text on a single line.")
    normalized = " ".join(normalized.split())
    if not 1 <= len(normalized) <= 120:
        raise ValidationError("Description must contain 1–120 characters.")

    paise = parse_amount(amount)
    prediction = None
    if category == "Auto":
        reviewed = False
        if kind == "Income":
            category = "Other"
        elif predictor:
            prediction = predictor(normalized)
            category = prediction.category
        else:
            category = categorize(normalized)
    if category not in (CATEGORIES if kind == "Expense" else INCOME_CATEGORIES):
        raise ValidationError("Choose a valid category for this transaction type.")
    return Expense(raw_date, normalized, paise, category, kind, bool(reviewed and kind == "Expense"), prediction)


def parse_amount(amount: str) -> int:
    amount = amount.strip()
    if not re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,2})?", amount):
        raise ValidationError("Amount must be a plain INR number with up to two decimal places.")
    paise = int(Decimal(amount) * 100)
    if not 1 <= paise <= 100_000_000:
        raise ValidationError("Amount must be between ₹0.01 and ₹10,00,000.")

    return paise


def normalized_identity(expense: Expense) -> tuple:
    identity = (expense.date, expense.description.casefold(), expense.paise)
    return identity if expense.kind == "Expense" else (*identity, expense.kind)


def parse_csv(content: bytes) -> list[tuple[Expense, int]]:
    if not content or len(content) > MAX_CSV_BYTES:
        raise ValidationError("Upload a nonempty CSV up to 2 MiB.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationError("Save the CSV as UTF-8 and upload it again.") from None
    reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    try:
        header = [cell.strip().lower() for cell in next(reader, [])]
        allowed = {*TRANSACTION_FIELDS, "category"}
        if (len(header) != len(set(header)) or not set(TRANSACTION_FIELDS) <= set(header)
                or not set(header) <= allowed):
            raise ValidationError("Expected date, description, amount, and optionally category.")
        imported = []
        occurrences = Counter()
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(imported) >= MAX_CSV_ROWS:
                raise ValidationError(f"CSV can contain at most {MAX_CSV_ROWS:,} transactions.")
            if len(row) != len(header):
                raise ValidationError(f"Line {reader.line_num} has the wrong number of columns.")
            values = dict(zip(header, row))
            category = values.get("category", "").strip().title() or "Auto"
            try:
                expense = validate_expense(values["date"].strip(), values["description"], values["amount"], category)
            except ValidationError as error:
                raise ValidationError(f"Line {reader.line_num} — {error}") from None
            identity = normalized_identity(expense)
            occurrences[identity] += 1
            imported.append((expense, occurrences[identity]))
    except csv.Error:
        raise ValidationError(f"Invalid CSV formatting near line {reader.line_num}.") from None
    if not imported:
        raise ValidationError("The CSV has no transactions.")
    return imported


def format_amount(paise: int) -> str:
    return f"{Decimal(int(paise)) / 100:.2f}"


def safe_sheet_text(value):
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


def export_csv(records) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow((*TRANSACTION_FIELDS, "kind", "category", "anomaly"))
    for record in records:
        description = safe_sheet_text(record["description"])
        writer.writerow((record["date"], description, format_amount(record["paise"]), record.get("kind", "Expense"),
                         record["category"], "yes" if record["anomaly"] else "no"))
    return output.getvalue().encode("utf-8-sig")
