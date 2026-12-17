# FinTrack AI

FinTrack AI is an INR personal finance dashboard and ledger built with Streamlit, Pandas, Plotly, scikit-learn, and SQLite or PostgreSQL. Select **Explore Demo** to use a fictional ledger with 24 completed months of activity, or sign in to manage a private workspace.

![FinTrack AI overview with fictional demo transactions](docs/screenshots/overview.png)

## Upload to GitHub and deploy

1. Create a GitHub repository named `FinTrack-AI`. **Public** is suitable for a portfolio demo. Upload the contents of this project folder so `app.py`, `requirements.txt`, `fintrack/`, `.streamlit/`, and `.github/` are at the repository root. Git or GitHub Desktop can include the hidden configuration folders and respect `.gitignore`. If uploading through the GitHub website, explicitly exclude virtual environments, real database files, financial exports, and secret files.
2. In Streamlit Community Cloud, create an app from your GitHub repository. Select branch `main` (or your actual branch), main file path **`app.py`**, and **Python 3.12** under **Advanced settings**. [Streamlit Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
3. For a public recruiter demo, enter only this in the app’s **Secrets** field. Permanent account forms remain unavailable while guest mode works.

   ```toml
   FINTRACK_CLOUD = "1"
   ```

4. To enable permanent accounts, add `FINTRACK_DATABASE_URL` in the same field with your dedicated PostgreSQL connection URL. Use a dedicated database role, a TLS connection (prefer `sslmode=verify-full`), and a database or schema where that role can create tables and indexes for migrations. Use `.streamlit/secrets.example.toml` as a layout reference. [Streamlit secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
5. After deployment, open the landing page in a private window. Explore the demo, change a simulator input, visit AI Insights, and download a fictional report. If PostgreSQL is enabled, verify a fictional account and transaction survive signing out and back in.

**Free PostgreSQL option.** Neon’s published free tier requires no credit card and includes 1 GB of storage and 100 compute-unit hours per project per month, subject to provider changes. Public demo mode works without a provider account. Local SQLite data stays in the local file. Cloud accounts start in the configured PostgreSQL database. [Neon pricing](https://neon.com/pricing)

## Run locally

Use Python 3.12. An existing environment built with Python 3.10 needs a fresh Python 3.12 environment for the versions in `requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Open [FinTrack AI locally](http://127.0.0.1:8501).

Local accounts use `data/fintrack.sqlite3` by default. Set `FINTRACK_DB` for a different SQLite file or `FINTRACK_DATABASE_URL` for PostgreSQL. The first account action initializes the configured database and applies an additive migration to legacy SQLite. Existing expense rows, import fingerprints, account IDs, and scrypt hashes remain usable. Local storage should be backed up privately before upgrading.

## Try the workflows

- **Overview and budgets** show recorded balance, filtered cash flow, savings, expense mix, previous-month comparisons, and category limits.
- **Transactions** supports income and expenses, editing, confirmed deletion, filters, sorting, and pagination. Select **Auto** for categorization. In the edit form, choose the correct category and mark it as reviewed to submit feedback.
- **Analytics & simulator** shows recurring expenses and a what-if projection. Change monthly income, category spending cuts, extra expenses, starting balance, or the horizon. Baselines average the selected completed months that have activity. All scenario amounts use integer paise.
- **AI insights** includes a forecast and rolling-origin error estimates, unusual expense scores, and versioned categorization metrics.
- **Import & export** maps CSV/XLSX columns, previews valid data, reports invalid rows, and writes valid batches atomically. The date, description, and positive INR amount are required. Kind defaults to Expense and category can be blank. Use ISO dates or native Excel dates. Limits are 2 MiB, 10,000 rows and 24 columns per file, and 25,000 stored transactions per workspace. Matching reimports are skipped while separately listed same-file occurrences can be preserved.
- **Reports** export selected records to CSV or Excel, or aggregate them into a PDF summary. The sample CSV is included at [data/template.csv](data/template.csv).

## Models and evaluation

| Model | Method and limits |
| --- | --- |
| Expense categories | TF-IDF plus Logistic Regression, with a keyword or unclassified fallback below confidence thresholds. Starter training uses 56 hand-authored fictional descriptions and 14 held-out fictional descriptions. Metrics are computed each process from that holdout and describe the starter’s synthetic examples. |
| Account retraining | Button-triggered, account-scoped, one concurrent fit per worker. At most 1,000 recent reviewed transactions enter preparation. Conflicting labels are excluded. Long numeric references are stripped before grouping matching descriptions, and a stable hash keeps each group in the same training or holdout partition across versions. A run needs 30 eligible descriptions, at least two supported categories, and a holdout of at least six descriptions spanning two categories. |
| Versioning and monitoring | Subsequent fits require a 24-hour cooldown and 10 new or changed eligible labels. Promotion requires holdout macro F1 ≥ 40% and at least the keyword baseline F1, with accuracy within 10 percentage points of the baseline. The active artifact is structured JSON. Up to 12 recent runs retain their metrics. Review agreement, ML coverage, and uncalibrated confidence use saved predictions for the selected version. Changes in prediction mix are measured between two groups of 50 and indicate possible drift. |
| Unusual expenses | Isolation Forest uses log amount and log amount relative to the category median. It needs 20 expenses and three distinct amounts. The model uses 5% contamination, and scores support review. |
| Spending forecast | Linear Regression uses the latest consecutive run of completed months. With current data it projects next calendar month, skipping the month in progress. Rolling-origin evaluation uses the same horizon and compares against the last completed month baseline. MAE and RMSE require at least three holdout months. |

Repeatedly consulted holdouts can overstate generalization, and sparse or incomplete ledgers can produce volatile forecasts. Personal ML artifacts, model reports, prediction metadata, and labels are stored in the account’s database. Guest workspaces are private, temporary, and resettable.

## Checks and project layout

```sh
python -m unittest discover -s tests -v
python -m pip check
python -m pip install pip-audit==2.10.1
python -m pip_audit -r requirements.txt --progress-spinner off
```

To run the PostgreSQL integration test locally, set `FINTRACK_TEST_POSTGRES_URL` to a disposable test database whose role can create a test schema. GitHub Actions starts its own PostgreSQL service for the same test. See [Security review](SECURITY_AUDIT.md) for findings and verification scope.

| Path | Purpose |
| --- | --- |
| `app.py`, `fintrack/views.py`, `fintrack/ui.py`, `fintrack/styles.css` | Session-based Streamlit UI, ledger, overview, and budgets |
| `fintrack/tools_view.py`, `fintrack/insights_view.py` | Simulator, file tools, and model performance |
| `fintrack/database.py`, `fintrack/auth.py` | Additive migrations, storage, credential and session checks |
| `fintrack/analytics.py`, `fintrack/planning.py`, `fintrack/categorization.py` | Ledger calculations and ML |
| `fintrack/files.py`, `fintrack/transactions.py`, `fintrack/demo.py` | File handling, validation, and fictional data |
| `.streamlit/`, `.github/workflows/checks.yml` | Streamlit settings, placeholder secrets, and CI |

[Landing screen](docs/screenshots/landing.png) · [Mobile dark mode](docs/screenshots/overview-mobile-dark.png) · [Design inspiration by Nixtio](https://dribbble.com/shots/27627802-Banking-Dashboard-UI-Design)

