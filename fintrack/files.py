"""Bounded CSV/XLSX import and account-scoped report formatting."""
import csv
import io
import re
import zipfile
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, time
from pathlib import PureWindowsPath

from .transactions import (
    MAX_CSV_BYTES, MAX_CSV_ROWS, TRANSACTION_FIELDS, ValidationError,
    format_amount, normalized_identity, safe_sheet_text, validate_expense,
)

MAX_COLUMNS = 24
MAX_XLSX_EXPANDED = 16 * 1024 * 1024
IMPORT_FIELDS = (*TRANSACTION_FIELDS, "kind", "category")
ALIASES = {"date": ("date", "transaction date"), "description": ("description", "details", "narration"),
           "amount": ("amount", "amount (inr)", "inr"), "kind": ("kind", "type", "transaction type"),
           "category": ("category",)}


def _xlsx_rows(content):
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException
    from defusedxml.common import DefusedXmlException

    source = io.BytesIO(content)
    try:
        with zipfile.ZipFile(source) as archive:
            manifest = archive.infolist()
            if (len(manifest) > 128 or sum(item.file_size for item in manifest) > MAX_XLSX_EXPANDED
                    or len({item.filename for item in manifest}) != len(manifest)):
                raise ValidationError("The Excel workbook exceeds safe structure limits.")
            if any(item.flag_bits & 1 or item.filename.lower().startswith(
                    ("xl/vbaproject", "xl/externallinks/", "xl/embeddings/", "xl/macrosheets/")
            ) for item in manifest):
                raise ValidationError("Use an unencrypted XLSX without macros, external links, or embedded objects.")
        workbook = load_workbook(source, read_only=True, data_only=False, keep_links=False)
        try:
            if len(workbook.worksheets) != 1:
                raise ValidationError("Upload an XLSX with one worksheet.")
            sheet = workbook.worksheets[0]
            if (sheet.max_column or 0) > MAX_COLUMNS or (sheet.max_row or 0) > MAX_CSV_ROWS + 1:
                raise ValidationError("The Excel worksheet exceeds the row or column limit.")
            sheet.reset_dimensions()
            for index, row in enumerate(sheet.iter_rows(max_col=MAX_COLUMNS + 1), 1):
                if any(cell.data_type in ("f", "e") for cell in row):
                    raise ValidationError(f"Row {index:,} contains a formula or an Excel error. Paste values before uploading.")
                values = [cell.value for cell in row]
                while values and values[-1] is None:
                    values.pop()
                yield values
        finally:
            workbook.close()
    except ValidationError:
        raise
    except (zipfile.BadZipFile, InvalidFileException, DefusedXmlException, KeyError, ValueError,
            TypeError, OSError, AttributeError, IndexError, OverflowError, SyntaxError, RuntimeError, NotImplementedError):
        raise ValidationError("Could not read the XLSX workbook.") from None


def read_upload(filename, content):
    if (not 1 <= len(filename) <= 120 or PureWindowsPath(filename).name != filename
            or not re.fullmatch(r"[\w .()-]+\.(csv|xlsx)", filename, re.IGNORECASE)):
        raise ValidationError("Choose a CSV or XLSX with a plain filename.")
    if not content or len(content) > MAX_CSV_BYTES:
        raise ValidationError("Upload a nonempty file up to 2 MiB.")
    if filename.lower().endswith(".xlsx"):
        reader = _xlsx_rows(content)
    else:
        try:
            reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        except UnicodeDecodeError:
            raise ValidationError("Save the CSV as UTF-8 and upload it again.") from None
    try:
        header = [str(value or "").strip() for value in next(reader, [])]
        if (not header or len(header) > MAX_COLUMNS or any(not name or len(name) > 100 for name in header)
                or len({name.casefold() for name in header}) != len(header)):
            raise ValidationError("Use a header with 1–24 distinct, nonempty column names.")
        rows = []
        for index, values in enumerate(reader, 2):
            if index > MAX_CSV_ROWS + 1:
                raise ValidationError(f"Upload at most {MAX_CSV_ROWS:,} data rows.")
            if not any(value is not None and str(value).strip() for value in values):
                continue
            rows.append((index, values))
    except csv.Error:
        raise ValidationError(f"Invalid CSV syntax near line {reader.line_num}.") from None
    if not rows:
        raise ValidationError("The file has no transaction rows.")
    return header, rows


def suggested_mapping(header):
    normalized = {name.casefold(): index for index, name in enumerate(header)}
    return {field: next((normalized[name] for name in names if name in normalized), None)
            for field, names in ALIASES.items()}


def preview_import(header, rows, mapping, classifier):
    required = [mapping.get(field) for field in TRANSACTION_FIELDS]
    selected = [index for index in mapping.values() if index is not None]
    if None in required or len(set(selected)) != len(selected) or any(not 0 <= i < len(header) for i in selected):
        raise ValidationError("Map date, description, and amount to different columns. Optional mappings must also be unique.")
    batch = []
    errors = []
    auto_indices = []
    occurrences = Counter()
    for line, values in rows:
        if len(values) > len(header):
            errors.append((line, "Too many columns."))
            continue
        entry = {field: values[index] for field, index in mapping.items() if index is not None and index < len(values)}
        raw_date = entry.get("date")
        if isinstance(raw_date, datetime) and raw_date.time() != time():
            errors.append((line, "The date must have no time component."))
            continue
        if isinstance(raw_date, date):
            raw_date = raw_date.date().isoformat() if isinstance(raw_date, datetime) else raw_date.isoformat()
        category = str(entry.get("category") or "").strip().title() or "Auto"
        kind = str(entry.get("kind") or "").strip().title() or "Expense"
        try:
            expense = validate_expense(str(raw_date or "").strip(), str(entry.get("description") or ""),
                                       str(entry.get("amount") if entry.get("amount") is not None else ""), category, kind)
        except ValidationError as error:
            errors.append((line, str(error)))
            continue
        if category == "Auto" and kind == "Expense":
            auto_indices.append(len(batch))
        identity = normalized_identity(expense)
        occurrences[identity] += 1
        batch.append((expense, occurrences[identity]))
    if classifier and auto_indices and not errors:
        predictions = classifier.predict_many([batch[index][0].description for index in auto_indices])
        for index, prediction in zip(auto_indices, predictions):
            expense, occurrence = batch[index]
            batch[index] = replace(expense, category=prediction.category, prediction=prediction), occurrence
    return batch, errors


def export_xlsx(records):
    from openpyxl import Workbook

    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Transactions")
    sheet.append(["Date", "Description", "Amount (INR)", "Kind", "Category", "Unusual"])
    for record in records:
        sheet.append([str(record["date"]), safe_sheet_text(record["description"]), int(record["paise"]) / 100,
                      record["kind"], record["category"], bool(record["anomaly"])])
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


def export_pdf(frame, scope="Selected transactions"):
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen.canvas import Canvas

    from .planning import totals

    out = io.BytesIO()
    pdf = Canvas(out, pagesize=A4)
    pdf.setTitle("FinTrack AI | Financial summary")
    pdf.setFillColor(HexColor("#651c24"))
    pdf.rect(42, 680, 510, 122, fill=1, stroke=0)
    pdf.setFillColor(white)
    pdf.setFont("Helvetica-Bold", 26)
    pdf.drawString(62, 745, "FinTrack AI")
    pdf.setFont("Helvetica", 13)
    pdf.drawString(62, 718, "Financial summary")
    pdf.setFillColor(HexColor("#321d1b"))
    pdf.drawString(62, 649, scope)
    if not frame.empty:
        pdf.drawString(62, 628, f"{frame['date'].min()} to {frame['date'].max()} | {len(frame):,} transactions")
    income, expenses, savings = totals(frame)
    lines = [("Income", income), ("Expenses", expenses), ("Net savings", savings)]
    grouped = frame.loc[frame["kind"] == "Expense"].groupby("category")["paise"].sum()
    lines.extend((str(category), amount) for category, amount in grouped.sort_values(ascending=False).items())
    for index, (label, amount) in enumerate(lines):
        y = 582 - index * 32
        pdf.drawString(62, y, label)
        pdf.drawRightString(530, y, "INR " + format_amount(amount))
        pdf.setStrokeColor(HexColor("#ecdbd3"))
        pdf.line(62, y - 9, 530, y - 9)
    pdf.save()
    return out.getvalue()

