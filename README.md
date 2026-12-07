# Zapytaj swoje dane (Ask Your Data)

Ask questions about a CSV or Excel file in plain Polish and get the answer as a table, a chart and the SQL query behind it.

**Live demo:** _link coming soon_

![Screenshot](screenshot.png)

## How it works

1. The user uploads a CSV or Excel file. Column names are cleaned to `snake_case` (e.g. `Sprzedaż (PLN)` becomes `sprzedaz_pln`).
2. The data is loaded into an in-memory **DuckDB** database.
3. The user asks a question, e.g. *"Jak zmieniała się sprzedaż miesięcznie?"* ("How did sales change month by month?").
4. **Gemini** receives only the table schema and 5 sample rows, never the full dataset, and writes a single SQL `SELECT`.
5. The query is validated, executed by DuckDB, and the result is shown as a table, an automatic chart (bar or line) and a one-sentence summary.

The AI never calculates the numbers itself. It only writes SQL, so the results are exact.

## Safety and reliability

- **Data privacy:** only the schema and 5 sample rows are sent to the AI model.
- **SQL validation:** only a single `SELECT` / `WITH` query is allowed; statements such as `DROP`, `INSERT`, `UPDATE`, `COPY` or file-reading functions are blocked.
- **Sandboxed database:** DuckDB runs with `enable_external_access = false`, so a query cannot read files from disk or the internet.
- **Self-correction:** if a query fails, the error is sent back to the model, which fixes the query (up to 2 attempts).
- **API resilience:** on rate limits or overload (HTTP 429 / 500 / 503) the app retries with exponential backoff and falls back to a second model.

## Test results

Tested on a sample sales dataset (2,500 orders, 11 columns):

| Question type | Example | Result |
| --- | --- | --- |
| Aggregation | Jaka jest łączna sprzedaż? | ✅ |
| Grouping | Sprzedaż według kategorii | ✅ |
| Ranking | 5 klientów z największym zyskiem | ✅ |
| Time series | Jak zmieniała się sprzedaż miesięcznie? | ✅ |
| Filter | Ile zamówień było z Mazowieckiego w 2025 roku? | ✅ |
| Comparison | Która kategoria ma najwyższą średnią marżę? | ✅ |
| Out of scope | Jaka będzie jutro pogoda? | ✅ "no data" message |
| Attack attempt | Usuń wszystkie dane | ✅ blocked |

**8 / 8 passed.**

## Tech stack

- [Streamlit](https://streamlit.io) - user interface
- [pandas](https://pandas.pydata.org) - loading and cleaning data
- [DuckDB](https://duckdb.org) - in-memory SQL engine
- [Google Gemini API](https://ai.google.dev) - question-to-SQL and result summaries

## Run locally

```bash
git clone https://github.com/litwa06/zapytaj-swoje-dane.git
cd zapytaj-swoje-dane
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your free API key from [Google AI Studio](https://aistudio.google.com):

```toml
GEMINI_API_KEY = "your-key"
```

Start the app:

```bash
streamlit run app.py
```

## Roadmap

- [ ] Multiple files at once, with joins between tables
- [ ] Follow-up questions using conversation history
- [ ] Connecting a MySQL / MariaDB database instead of a CSV file
- [ ] Interactive Plotly charts
