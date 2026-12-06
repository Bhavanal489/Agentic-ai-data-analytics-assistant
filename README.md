# Agentic AI-Powered Data Analytics Assistant

An end-to-end **Data Analytics & Agentic AI** application built with **Python, Streamlit, LangGraph, SQLite, SQLGlot, Pandas, Plotly, and optional Google Gemini**.

Designed as a production-structured portfolio project for **Data Analytics / Data Engineering** and **Agentic AI / LLM Application Engineering** roles, the application lets users explore an automatically generated relational e-commerce database, upload custom CSV datasets, profile data quality deterministically, and ask natural-language analytical questions backed by verified SQL execution.

---

## Key Capabilities

- **Zero-Setup Synthetic Dataset & SQLite Database:** Automatically generates 6 relational tables (`customers`, `sellers`, `products`, `orders`, `order_items`, `payments`) with 1,200+ orders, enforced primary/foreign keys, reproducible seed (`42`), and consistent order/payment totals — plus a separate intentionally imperfect dataset (`dq_imperfect_orders`) for data-quality testing.
- **Real LangGraph Stateful Multi-Agent Workflow:** Orchestrates intent classification, schema inspection, conditional routing, SQL generation, SQLGlot AST validation, bounded self-correction retries, read-only SQL execution, Pandas analysis, Plotly chart recommendation, and grounded explanation.
- **Defense-in-Depth SQL Security:** Every generated or console SQL query is parsed via **SQLGlot** (single-statement `SELECT` / `WITH` only, blocking `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`, `DETACH`, `PRAGMA`, system tables, and multi-statement payloads) and executed over a separate SQLite `mode=ro` + `PRAGMA query_only = ON` connection with row caps and query timeouts.
- **Demo Mode & Optional Gemini Live AI Mode:** Works out-of-the-box **without any API key** using deterministic Demo Mode analytical templates and Pandas quality checks. When `GEMINI_API_KEY` is configured, enables Live AI natural-language SQL generation, self-healing SQL retries, and grounded business explanations.
- **Multi-CSV Upload & Profiling:** Upload single or multiple related CSV files (such as the Brazilian E-Commerce Olist dataset), inspect data types, missing values, and duplicates before importing into SQLite without overwriting existing tables without confirmation.
- **Observability & Evaluation:** Persists query history and LangGraph execution traces in SQLite (never storing API keys) and includes a **16-question deterministic evaluation benchmark** verified against independent Pandas ground truth.

---

## System Architecture

```
Streamlit Multipage UI (Light-Only SaaS Theme)
 ├── Overview Dashboard         ──▶ services/analytics_service.py (Parameterized SQL KPIs & Plotly)
 ├── AI Analytics Assistant     ──▶ agents/graph.py (LangGraph StateGraph)
 ├── Dataset Manager            ──▶ services/dataset_service.py & doc_retrieval_service.py
 ├── Data Quality               ──▶ tools/profiling_tool.py (Deterministic Pandas/NumPy checks)
 ├── Database Explorer          ──▶ tools/schema_tool.py & sql_executor.py (Read-Only SQL Console)
 ├── Query History              ──▶ services/history_service.py (_app_query_history)
 ├── Agent Execution Logs       ──▶ services/history_service.py (_app_agent_logs)
 ├── Evaluation Report          ──▶ scripts/evaluate_agent.py (16 Ground-Truth SQL & Security Checks)
 └── Settings                   ──▶ Optional GEMINI_API_KEY & Model Configuration
```

---

## LangGraph Agent Workflow

```mermaid
flowchart TD
    Q[User Question] --> IC[Intent Classification]
    IC --> SI[Database Schema & Doc Inspection]
    SI -->|sql_analytics| SG[SQL Analyst: SQL Generation]
    SI -->|data_quality| DQ[Data Quality Agent: Pandas Analysis]
    SG --> SV[SQLGlot AST Validation]
    SV -->|Invalid & Retries Left| SR[SQL Retry with Error Feedback]
    SR --> SG
    SV -->|Valid| SE[Read-Only SQLite Execution]
    SE -->|Error & Retries Left| SR
    SE -->|Success| DA[Data Analyst: KPIs & Trend Summary]
    DQ --> DA
    DA --> VZ[Plotly Visualization Recommendation]
    VZ --> EX[AI / Deterministic Business Explanation]
    EX --> RP[Structured Response & Trace Logging]
```

---

## Relational Database Schema

| Table | Primary Key | Foreign Keys | Purpose |
|---|---|---|---|
| `customers` | `customer_id` | — | Customer master records (`city`, `state`, `signup_date`) |
| `sellers` | `seller_id` | — | Marketplace seller directory (`city`, `state`) |
| `products` | `product_id` | `seller_id -> sellers.seller_id` | Product catalog (`category`, `price`) |
| `orders` | `order_id` | `customer_id -> customers.customer_id` | Order headers (`order_date`, `order_status`) |
| `order_items` | `order_item_id` | `order_id -> orders.order_id`, `product_id -> products.product_id` | Line items (`quantity`, `unit_price`) |
| `payments` | `payment_id` | `order_id -> orders.order_id` | Payment transactions (`payment_type`, `payment_value`) |
| `dq_imperfect_orders` | — | — | Separate test dataset with injected nulls, duplicates, negatives, outliers, and type mismatches |

**Business Revenue Rule:** Recognized revenue is computed from `order_items` joined with `orders` where `order_status != 'cancelled'`. Payment records are aggregated separately per order to avoid double-counting when orders have split payments.

---

## Project Structure

```text
Agentic_Data_Analytics_Assistant/
├── app.py                        # Main Streamlit entrypoint & navigation
├── config.py                     # Paths, limits, seed, and Gemini configuration
├── database.py                   # SQLite RW/RO connections & initialization
├── models.py                     # Pydantic data schemas
├── ui_helpers.py                 # Shared Plotly & response card renderers
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml               # Locked Light-Only theme configuration
├── agents/
│   ├── graph.py                  # Compiled LangGraph StateGraph
│   ├── state.py                  # Shared TypedDict state
│   ├── router.py                 # Intent classification & schema routing
│   ├── sql_agent.py              # SQL generation, validation, retry, execution
│   ├── data_quality_agent.py     # Pandas profiling agent node
│   ├── data_analyst_agent.py     # KPIs, visualization, explanation, response
│   ├── llm_client.py             # Gemini wrapper with safe error classification
│   └── prompts.py                # System prompts & Demo Mode query catalog
├── tools/
│   ├── schema_tool.py            # SQLite schema & FK inspection
│   ├── sql_validator.py          # SQLGlot AST security validator
│   ├── sql_executor.py           # Read-only SQLite executor with timeout & row cap
│   ├── profiling_tool.py         # Pandas data-quality analysis
│   └── visualization_tool.py     # Plotly chart recommendation & rendering
├── services/
│   ├── dataset_service.py        # CSV validation, profiling, SQLite import
│   ├── analytics_service.py      # Filtered dashboard SQL KPIs & charts
│   ├── history_service.py        # SQLite persistence for query history & logs
│   └── doc_retrieval_service.py  # Lightweight keyword document retrieval
├── app_pages/                    # Streamlit multipage modules
├── scripts/
│   ├── generate_dataset.py       # Synthetic data generator & SQLite loader
│   └── evaluate_agent.py         # 16-question deterministic evaluation suite
└── tests/                        # Automated Pytest test suite
```

---

## Windows Setup & Running Locally

Open PowerShell in the project root folder and run:

```powershell
# 1. Create a local Python virtual environment
python -m venv .venv

# 2. Upgrade pip
.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Install dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. (Optional) Configure Gemini API key for Live AI Mode
copy .env.example .env
# Edit .env and add your free-tier GEMINI_API_KEY from Google AI Studio

# 5. Launch the Streamlit application
.venv\Scripts\python.exe -m streamlit run app.py
```

On first launch, the application automatically generates the synthetic CSV files under `data/generated/` and populates `data/database/ecommerce_analytics.db`.

---

## Testing & Evaluation

Run the automated Pytest suite:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Run the 16-question deterministic SQL & security evaluation script:

```powershell
.venv\Scripts\python.exe -m scripts.evaluate_agent
```

Or open the **Evaluation Report** page directly inside the running Streamlit app to view pass/fail checks, unsafe SQL rejection rates, data-quality detection metrics, and optional Live AI benchmarks.

---

## Uploading to GitHub

`.gitignore` is pre-configured to exclude `.venv/`, `.env`, `__pycache__/`, `.pytest_cache/`, local SQLite database binaries, and uploaded user files.

```powershell
git init
git add .
git commit -m "Initial commit: Agentic AI-Powered Data Analytics Assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/Agentic-Data-Analytics-Assistant.git
git push -u origin main
```

---

## Free Deployment Guide (Streamlit Community Cloud)

1. Push this repository to a public or private GitHub repository (ensure `.env` is **not** committed).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository, branch `main`, and main file path `app.py`.
4. *(Optional)* In **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_google_ai_studio_key"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Click **Deploy**. On first startup in the cloud container, `ensure_database_initialized()` automatically builds the SQLite database from `scripts/generate_dataset.py` with zero manual setup.
