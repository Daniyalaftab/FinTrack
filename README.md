# 💸 FinTrack AI

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fintrack-ai-09.streamlit.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)

> Track your spending, plan your budgets, and see how everyday decisions change your savings.

FinTrack AI is a personal finance dashboard for managing income and expenses in INR. Import bank statements, compare spending against budgets, and explore forecasts and what-if scenarios from one workspace.

**Live demo** · [fintrack-ai-09.streamlit.app](https://fintrack-ai-09.streamlit.app/)

Choose **Explore Demo** to try 24 completed months of fictional transactions and budgets. Each guest gets a separate, temporary workspace.

![FinTrack AI dashboard showing cash flow and spending categories](docs/screenshots/overview.png)

[Landing page](docs/screenshots/landing.png) · [Mobile dark mode](docs/screenshots/overview-mobile-dark.png)

## ✨ Features

| Feature | What you can do |
| --- | --- |
| **Financial dashboard** | View income, expenses, balance, net savings, savings rate, and month-over-month spending. Explore recurring expenses in Analytics. |
| **Transactions and budgets** | Add or edit income and expenses, filter the ledger, confirm deletions, and track monthly category limits. |
| **What-if simulator** | Change income, spending cuts, extra expenses, starting balance, or projection length. Compare savings and ending balance with a baseline from your completed months. |
| **AI insights** | Forecast monthly expenses, review unusual transactions, and view model performance. |
| **Automatic categorization** | Review suggested categories and train an account-specific model when enough labeled transactions are available. |
| **Import and export** | Map and preview CSV or Excel uploads. Download a filtered CSV, Excel workbook, or PDF summary. |
| **Private accounts and guest demo** | Sign in to a persistent workspace or explore the resettable demo with fictional data. |

## 🚀 Quick start

Install **Python 3.12** and run these commands in **Windows Command Prompt**. If you already have a copy of the project, start from the folder containing `app.py`.

```cmd
git clone https://github.com/Daniyalaftab/FinTrack-AI.git
cd FinTrack-AI
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the install and run commands.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Choose **Explore Demo** to try the app or create an account to save your own transactions in local SQLite.

## ☁️ Deploy to Streamlit Community Cloud

1. Push the project files to GitHub. Keep `app.py` and `requirements.txt` at the repository root. Use `.gitignore` to keep the virtual environment, local database, and credentials private.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and select **Create app**. Choose `Daniyalaftab/FinTrack-AI`, branch `main`, and main file path `app.py`.
3. Under **Advanced settings**, select **Python 3.12** and paste the following into **Secrets** for a demo-only deployment:

   ```toml
   FINTRACK_CLOUD = "1"
   ```

4. Click **Save**, then **Deploy**. Open the live app and select **Explore Demo**. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

For permanent cloud accounts, add `FINTRACK_DATABASE_URL` in [Streamlit Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). Use a dedicated PostgreSQL database or schema and a role permitted to run migrations. Use a TLS connection and prefer `sslmode=verify-full`. The [example secrets file](.streamlit/secrets.example.toml) shows the format. [Neon pricing](https://neon.com/pricing) lists a free PostgreSQL plan.

## 🗄️ Data and storage

| Source | How it works |
| --- | --- |
| **Guest demo** | Session-local, in-memory SQLite workspace with fictional transactions and budgets. |
| **Local accounts** | SQLite at `data/fintrack.sqlite3` by default. The first account action initializes the database. An additive migration preserves legacy expenses, account IDs, import fingerprints, and scrypt password hashes. |
| **Cloud accounts** | Persistent PostgreSQL storage when a connection string is configured. Each account has its own transactions, budgets, and categorization history. |
| **CSV and XLSX imports** | Date, description, and positive INR amount are required. Transaction kind and category are optional. Previews show invalid rows and duplicates before a valid batch is written. |
| **Reports** | Export selected records as CSV or Excel, or download a PDF financial summary. |

Start with the [sample CSV](data/template.csv). Use ISO dates like `2025-01-06` or native Excel dates. Upload limits are **2 MiB**, **10,000 rows**, and **24 columns** per file. The app stores money in integer paise and caps each workspace at **25,000 transactions**.

## 🤖 Models and evaluation

| Model | How it works |
| --- | --- |
| **Expense categorization** | TF-IDF and Logistic Regression suggest categories. Keyword rules and an unclassified result handle descriptions the model is less confident about. The starter model uses 56 fictional training descriptions and 14 fictional holdout descriptions. |
| **Unusual expenses** | Isolation Forest compares the amount and its ratio to the category median. It needs at least 20 expenses and three distinct amounts. Flags highlight transactions for review. |
| **Spending forecast** | Linear Regression uses the latest consecutive run of completed months. Rolling-origin evaluation compares it with a last-completed-month baseline and shows MAE and RMSE when sufficient history is available. |

To train a personal categorizer, mark corrected categories as reviewed in **Transactions**, then go to **AI Insights → Categorization**. A run requires at least **30 eligible descriptions**, **two supported categories**, and enough holdout examples. Later runs require **10 new or changed eligible labels** and a **24-hour cooldown**. A candidate must meet holdout accuracy and macro F1 thresholds before it becomes the active version.

The monitoring view reports coverage, confidence, and agreement on reviewed predictions by model version. It checks for a shift in prediction mix when a version has at least 100 saved predictions. Starter evaluation measures performance on fictional examples. Forecast and model results depend on the amount and quality of the available data.

## ⚙️ Configuration

| Setting | Purpose |
| --- | --- |
| `FINTRACK_CLOUD` | Set to `"1"` in Streamlit Secrets for a cloud deployment. Guest mode works independently of the account database. |
| `FINTRACK_DATABASE_URL` | PostgreSQL connection URL. Set it in Streamlit Secrets or as a server environment variable. Required for permanent cloud accounts. |
| `FINTRACK_DB` | Optional local SQLite file path, set as an environment variable. |
| `FINTRACK_TEST_POSTGRES_URL` | Optional connection URL for a disposable PostgreSQL database used by integration tests. |

## 📁 Project structure

```text
FinTrack-AI/
├── app.py                       Streamlit entry point
├── fintrack/
│   ├── views.py, ui.py          Dashboard, ledger, and interface components
│   ├── tools_view.py            Simulator, imports, and reports
│   ├── insights_view.py         Forecasts and model performance
│   ├── analytics.py, planning.py, categorization.py
│   ├── database.py, auth.py     Storage, migrations, and sessions
│   └── files.py, transactions.py, demo.py
├── data/template.csv            Example import file
├── docs/screenshots/            Desktop and mobile previews
├── tests/                       Unit and integration tests
├── .streamlit/                  App settings and example secrets
├── .github/workflows/checks.yml  Tests and dependency audit
├── README.md
├── requirements.txt
└── SECURITY_AUDIT.md
```

## 🧪 Tests and security

Run these commands from the project folder with the project’s Python environment active.

```sh
python -m unittest discover -s tests -v
python -m pip check
python -m pip install pip-audit==2.10.1
python -m pip_audit -r requirements.txt --progress-spinner off
```

The PostgreSQL integration test runs when `FINTRACK_TEST_POSTGRES_URL` is configured. GitHub Actions starts a temporary PostgreSQL service for the test. See the [security audit](SECURITY_AUDIT.md) for verification results and deployment checks.

Design inspiration from [Nixtio’s Banking Dashboard UI Design](https://dribbble.com/shots/27627802-Banking-Dashboard-UI-Design).

