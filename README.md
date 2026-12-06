#  Agentic AI-Powered Data Analytics Assistant

> An intelligent, multi-agent analytics platform that transforms business questions into actionable data insights using Agentic AI, LangGraph, Gemini, and SQL.

<p align="center">

** [LIVE DEMO](https://agentic-ai-data-analytics-assistant.onrender.com) · [GitHub Repository](https://github.com/Bhavanal489/Agentic-ai-data-analytics-assistant)**

</p>

##  Overview

The Agentic AI-Powered Data Analytics Assistant is an interactive analytics platform that enables users to explore datasets, execute analytical queries, identify data quality issues, and generate insights using natural language.

Instead of manually writing SQL queries or Python scripts, users can interact with an AI-powered assistant that routes analytical requests to specialized agents and executes data operations through dedicated tools.

The application combines LLM-based reasoning with deterministic data processing to make analytics more accessible, structured, and reliable.

##  Key Features

- **Agentic AI Workflow:** LangGraph-based orchestration for routing analytical tasks between specialized agents.
- **Natural Language Analytics:** Ask questions about datasets using conversational queries.
- **SQL-Based Analysis:** Generate, validate, and execute analytical SQL queries.
- **Data Quality Analysis:** Identify missing values, duplicate records, and potential data anomalies.
- **Automated Data Profiling:** Explore dataset structures, column information, and statistical summaries.
- **Interactive Visualizations:** Generate analytical charts using Plotly.
- **Database Explorer:** Inspect available datasets and database information.
- **Query History:** Review previous analytical interactions.
- **Execution Monitoring:** Inspect agent execution logs and analytical workflows.
- **Evaluation Framework:** Evaluate agent behavior using dedicated evaluation scripts and tests.

##  Agentic Architecture

The application follows a modular agent-based architecture.

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Agent Router]
    C --> D[LangGraph Workflow]

    D --> E[Data Analyst Agent]
    D --> F[SQL Agent]
    D --> G[Data Quality Agent]

    E --> H[Analytics Tools]
    F --> I[SQL Validator]
    I --> J[SQL Executor]
    G --> K[Profiling Tools]

    H --> L[Database / Dataset]
    J --> L
    K --> L

    L --> M[Results and Insights]
    M --> N[Plotly Visualizations]
    N --> B
```

### Agent Responsibilities

| Component | Responsibility |
|---|---|
| Agent Router | Routes incoming analytical requests |
| Data Analyst Agent | Handles analytical reasoning and insights |
| SQL Agent | Handles SQL-oriented analytical requests |
| Data Quality Agent | Performs data quality checks |
| LangGraph | Coordinates agent execution and workflow state |
| SQL Validator | Validates SQL queries before execution |
| SQL Executor | Executes validated analytical queries |

##  Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| AI / LLM | Google Gemini |
| Agent Framework | LangGraph, LangChain |
| Data Analysis | Pandas, NumPy |
| Database | SQLite, SQL |
| Visualization | Plotly |
| Frontend | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Deployment | Render |

##  Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bhavanal489/Agentic-ai-data-analytics-assistant.git

cd Agentic_Data_Analytics_Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as the template.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
APP_ENV=development
MAX_QUERY_ROWS=500
QUERY_TIMEOUT_SECONDS=10
RANDOM_SEED=42
```

Never commit your actual API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

##  Testing

Run the test suite using:

```bash
pytest -v
```

The repository includes tests covering agent workflows, data quality, database operations, dataset handling, evaluation, SQL execution, and SQL validation.

##  Deployment

The application is deployed using Render and connected to the GitHub repository.

**Live Application:**  
https://agentic-ai-data-analytics-assistant.onrender.com

GitHub integration enables automatic deployment when changes are pushed to the configured branch.

##  Security and Configuration

- API credentials are managed through environment variables.
- Sensitive configuration files are excluded using `.gitignore`.
- SQL validation is performed before query execution.
- Application query limits and timeouts are configurable.

## Project Objectives

This project demonstrates practical implementation of:

- Agentic AI and multi-agent orchestration.
- LLM integration and prompt engineering.
- Natural-language-to-SQL workflows.
- Data engineering and analytical processing.
- Modular Python application architecture.
- Interactive data visualization.
- Software testing and cloud deployment.
