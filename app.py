import re
import unicodedata
from pathlib import Path
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from google import genai
from google.genai import types
import time
from google.genai import errors
from sqlalchemy import URL, create_engine, text
MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"] 
HISTORY_TURNS = 3 
MAX_ROWS_SHOWN = 1000

st.set_page_config(page_title="Zapytaj swoje dane", layout="wide")


#  Etap 1: wczytanie i czyszczenie danych 

def clean_column(name: str) -> str:
    """'Data sprzedaży (PLN)' -> 'data_sprzedazy_pln'"""
    name = str(name).strip().lower().replace("ł", "l")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    if not name:
        name = "kolumna"
    if name[0].isdigit():
        name = "k_" + name
    return name

def table_names(files) -> list[str]:
    """'Sprzedaż 2025.csv' -> 'sprzedaz_2025'; przy powtórzeniach _2, _3."""
    return clean_columns(Path(f.name).stem for f in files)

def clean_columns(columns) -> list[str]:
    """Czyści nazwy i dokleja _2, _3 przy powtórzeniach."""
    result, seen = [], {}
    for col in columns:
        base = clean_column(col)
        seen[base] = seen.get(base, 0) + 1
        result.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return result


@st.cache_data
def load_file(file) -> pd.DataFrame:
    if file.name.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(file)
    else:
        df = pd.read_csv(file, sep=None, engine="python")  
    df.columns = clean_columns(df.columns)
    return df


#  Etap 2: DuckDB 

def run_sql(tables: dict[str, pd.DataFrame], sql: str) -> pd.DataFrame:
    con = duckdb.connect(config={"enable_external_access": False})
    for name, df in tables.items():
        con.register(name, df)
    try:
        return con.execute(sql).df()
    finally:
        con.close()

# ---------- Baza danych (MySQL/MariaDB) ----------

@st.cache_resource
def get_engine(db_name: str):
    """Jedno połączenie (pula) na bazę, tworzone raz na całą sesję serwera."""
    cfg = st.secrets["bazy"][db_name]
    url = URL.create(
        "mysql+pymysql",
        username=cfg["user"],
        password=cfg["password"],
        host=cfg.get("host", "127.0.0.1"),
        port=int(cfg.get("port", 3306)),
        database=cfg["database"],
        query={"charset": "utf8mb4"},
    )
    # MariaDB: przerwij zapytanie po 10 s (w MySQL: SET SESSION max_execution_time=10000)
    return create_engine(url, pool_pre_ping=True,
                         connect_args={"init_command": "SET SESSION max_statement_time=10"})


def run_sql_db(db_name: str, sql: str) -> pd.DataFrame:
    with get_engine(db_name).connect() as conn:
        return pd.read_sql(text(sql), conn)


@st.cache_data(ttl=600)
def db_schema(db_name: str, sample_rows: int = 3) -> tuple[str, dict[str, pd.DataFrame]]:
    """Opis tabel z information_schema + kilka przykładowych wierszy z każdej."""
    with get_engine(db_name).connect() as conn:
        cols = pd.read_sql(text(
            "SELECT table_name AS tabela, column_name AS kolumna, column_type AS typ "
            "FROM information_schema.columns WHERE table_schema = DATABASE() "
            "ORDER BY table_name, ordinal_position"), conn)
        counts = pd.read_sql(text(
            "SELECT table_name AS tabela, table_rows AS wiersze "
            "FROM information_schema.tables WHERE table_schema = DATABASE()"), conn)
        samples = {
            t: pd.read_sql(text(f"SELECT * FROM `{t}` LIMIT {sample_rows}"), conn)
            for t in cols["tabela"].unique()
        }
    rows = dict(zip(counts["tabela"], counts["wiersze"]))
    parts = []
    for t, group in cols.groupby("tabela", sort=False):
        col_lines = "\n".join(f"- {r.kolumna} ({r.typ})" for r in group.itertuples())
        parts.append(f"Tabela {t} (ok. {rows.get(t, '?')} wierszy), kolumny:\n{col_lines}\n"
                     f"Przykładowe wiersze (CSV):\n{samples[t].to_csv(index=False)}")
    return "\n".join(parts), samples

#  Etap 3: pytanie -> SQL 

SYSTEM_PROMPT = SQL_PROMPT_TEMPLATE = """Jesteś ekspertem SQL i piszesz zapytania w dialekcie {dialect}.
Zasady:
- Używaj wyłącznie funkcji dostępnych w dialekcie {dialect} (zwłaszcza przy datach).
- Gdy pytanie dotyczy danych z kilku tabel, łącz je JOIN-em po kolumnach,
  które mają takie same nazwy i pasujące wartości w przykładowych wierszach.
- Przy JOIN-ach zawsze poprzedzaj nazwy kolumn nazwą tabeli lub aliasem.
- Zwracasz WYŁĄCZNIE jedno zapytanie SELECT, bez komentarzy i wyjaśnień.
- Nigdy nie modyfikujesz danych (żadnych INSERT, UPDATE, DELETE, DROP, CREATE).
- Wyniki sortuj sensownie i dodawaj LIMIT 100, chyba że pytanie wymaga więcej.
- Kolumnom wynikowym nadawaj czytelne aliasy po polsku w snake_case.
- Jeśli pytania nie da się odpowiedzieć na podstawie danych, zwróć:
  SELECT 'Brak danych do odpowiedzi na to pytanie' AS komunikat
"""

def sql_system_prompt(dialect: str) -> str:
    return SQL_PROMPT_TEMPLATE.format(dialect=dialect)

def schema_description(tables: dict[str, pd.DataFrame], sample_rows: int = 3) -> str:
    parts = []
    for name, df in tables.items():
        cols = "\n".join(f"- {c} ({t})" for c, t in df.dtypes.astype(str).items())
        sample = df.head(sample_rows).to_csv(index=False)
        parts.append(f"Tabela {name} ({len(df)} wierszy), kolumny:\n{cols}\n"
                     f"Przykładowe wiersze (CSV):\n{sample}")
    return "\n".join(parts)


def extract_sql(text: str) -> str:
    """Wyciąga SQL z odpowiedzi modelu (także z bloku ```sql ... ```)."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    sql = match.group(1) if match else text
    return sql.strip().rstrip(";").strip()


@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def ask_model(prompt: str, system: str) -> str:
    last_error = None
    for model in MODELS:
        for attempt in range(3):
            try:
                response = get_client().models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=system, temperature=0),
                )
                return response.text or ""
            except errors.APIError as e:
                last_error = e
                if e.code in (429, 500, 503):  
                    time.sleep(2 ** attempt)   
                    continue
                raise                          
    raise last_error


def question_to_sql(source: dict, question: str, history: list[dict] | None = None) -> str:
    prompt = build_prompt(source, question, history)
    return extract_sql(ask_model(prompt, sql_system_prompt(source["dialect"])))

def history_description(history: list[dict] | None) -> str:
    """Ostatnie udane pytania i ich SQL, żeby model rozumiał pytania typu 'a w kwietniu?'."""
    if not history:
        return ""
    lines = ["Wcześniejsze pytania w tej rozmowie (od najstarszego):"]
    for i, turn in enumerate(history[-HISTORY_TURNS:], start=1):
        lines.append(f"{i}. Pytanie: {turn['question']}\n   SQL: {turn['sql']}")
    lines.append(
        "Jeśli nowe pytanie jest niepełne (np. 'a w kwietniu?', 'a dla Śląskiego?', "
        "'posortuj malejąco'), potraktuj je jako zmianę ostatniego zapytania."
    )
    return "\n".join(lines) + "\n\n"


def build_prompt(source: dict, question: str, history: list[dict] | None = None) -> str:
    return f"{source['schema']}\n\n{history_description(history)}Pytanie użytkownika: {question}"

# ---------- Etap 4: bezpieczeństwo i samonaprawianie ----------

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|"
    r"install|load|pragma|call|set|grant|truncate)\b|read_\w+\s*\("
    r"|into\s+(outfile|dumpfile)|load_file\s*\(|sleep\s*\(|benchmark\s*\(",
    re.IGNORECASE,
)


def check_sql(sql: str) -> str | None:
    """Zwraca opis problemu albo None, gdy zapytanie jest bezpieczne."""
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        return "Zapytanie musi zaczynać się od SELECT lub WITH."
    if ";" in sql:
        return "Dozwolone jest tylko jedno zapytanie."
    if FORBIDDEN.search(sql):
        return "Zapytanie zawiera niedozwolone polecenie."
    return None


def answer(source: dict, question: str, history: list[dict] | None = None, max_fixes: int = 2):
    """Zwraca (sql, wynik, lista_prób). Przy błędzie prosi AI o poprawkę."""
    sql = question_to_sql(source, question, history)
    attempts = []
    for _ in range(max_fixes + 1):
        problem = check_sql(sql)
        if problem is None:
            try:
                return sql, source["run"](sql), attempts
            except Exception as e:
                problem = str(e).splitlines()[0]
        attempts.append((sql, problem))
        if len(attempts) > max_fixes:
            break
        fix_prompt = (
            f"{build_prompt(source, question, history)}\n\n"
            f"Twoje poprzednie zapytanie:\n{sql}\n\nBłąd: {problem}\n"
            "Popraw zapytanie. Zwróć tylko poprawiony SELECT."
        )
        sql = extract_sql(ask_model(fix_prompt, sql_system_prompt(source["dialect"])))
    return sql, None, attempts


# Etap 5: wykres i komentarz 

CHART_TYPES = ["Słupkowy", "Liniowy", "Kołowy", "Punktowy", "Brak"]
TIME_WORDS = ("data", "dzien", "tydzien", "miesiac", "kwartal", "rok", "date", "day", "week", "month", "year")


def is_time_column(result: pd.DataFrame, col: str) -> bool:
    return pd.api.types.is_datetime64_any_dtype(result[col]) or any(w in col for w in TIME_WORDS)


def guess_chart(result: pd.DataFrame) -> str:
    """Wybiera typ wykresu na podstawie kształtu wyniku."""
    cols = list(result.columns)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
    if len(result) < 2 or not numeric or len(cols) > 3:
        return "Brak"
    if is_time_column(result, cols[0]):
        return "Liniowy"
    if len(cols) == 2 and len(numeric) == 2:
        return "Punktowy"
    return "Słupkowy"


def draw_chart(result: pd.DataFrame, key: str) -> None:
    auto = guess_chart(result)
    if auto == "Brak":
        return

    choice = st.segmented_control("Wykres", CHART_TYPES, default=auto, key=f"chart-type-{key}")
    if choice in (None, "Brak"):
        return

    cols = list(result.columns)
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
    x, y = cols[0], numeric[-1]
    # Trzecia, nienumeryczna kolumna (np. kategoria) = osobny kolor dla każdej wartości
    color = next((c for c in cols[1:] if c != y and c not in numeric), None)

    if choice == "Słupkowy":
        fig = px.bar(result, x=x, y=y, color=color, barmode="group")
    elif choice == "Liniowy":
        fig = px.line(result.sort_values(x), x=x, y=y, color=color, markers=True)
    elif choice == "Kołowy":
        fig = px.pie(result, names=x, values=y)
    else:  # Punktowy
        if len(numeric) >= 2:
            fig = px.scatter(result, x=numeric[0], y=numeric[1], color=color, hover_data=cols)
        else:
            fig = px.scatter(result, x=x, y=y, color=color)

    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    st.plotly_chart(fig, key=f"chart-{key}")

def explain(question: str, sql: str, result: pd.DataFrame) -> str:
    prompt = (
        f"Pytanie: {question}\nZapytanie SQL: {sql}\n"
        f"Wynik (pierwsze wiersze):\n{result.head(20).to_csv(index=False)}\n"
        "Napisz 1-2 zdania po polsku, co pokazuje wynik. Podawaj liczby z wyniku, "
        "niczego nie wymyślaj."
    )
    return ask_model(prompt, system="Jesteś analitykiem danych. Piszesz krótko i konkretnie.")

def show_answer(msg: dict, key: str) -> None:
    """Rysuje jedną odpowiedź: SQL, wynik, wykres, opis i przycisk pobierania."""
    if msg.get("error"):
        st.error(msg["error"])
        return
    with st.expander("Zapytanie SQL", expanded=False):
        st.code(msg["sql"], language="sql")
    if msg["result"] is None:
        st.error("Nie udało się zbudować poprawnego zapytania. Spróbuj zadać pytanie inaczej.")
        for bad_sql, problem in msg["attempts"]:
            st.code(bad_sql, language="sql")
            st.caption(problem)
        return
    if msg["attempts"]:
        st.caption(f"Zapytanie zostało automatycznie poprawione (liczba błędów: {len(msg['attempts'])}).")
    st.dataframe(msg["result"].head(MAX_ROWS_SHOWN))
    draw_chart(msg["result"], key)
    if msg.get("explanation"):
        st.info(msg["explanation"])
    st.download_button("Pobierz wynik jako CSV", msg["result"].to_csv(index=False).encode("utf-8"),
                       file_name="wynik.csv", mime="text/csv", key=f"dl-{key}",
                       on_click="ignore")
    
# Interfejs 

st.title("Zapytaj swoje dane")

# Wybór źródła danych
modes = ["Pliki CSV/Excel"]
if "bazy" in st.secrets:
    modes.append("Baza danych")
mode = st.sidebar.radio("Źródło danych", modes)

if mode == "Baza danych":
    db_name = st.sidebar.selectbox("Baza", list(st.secrets["bazy"]))
    try:
        schema, preview = db_schema(db_name)
    except Exception as e:
        st.error(f"Nie mogę połączyć się z bazą „{db_name}”: {e}")
        st.stop()
    source = {
        "dialect": "MySQL/MariaDB",
        "schema": schema,
        "run": lambda sql: run_sql_db(db_name, sql),
    }
    source_id = f"db:{db_name}"
    st.caption(f"Baza „{db_name}”. Do AI trafia tylko schemat i 3 przykładowe wiersze z każdej tabeli.")
else:
    files = st.file_uploader("Wgraj jeden lub kilka plików CSV/Excel", type=["csv", "xlsx", "xls"],
                             accept_multiple_files=True)
    if not files:
        st.stop()
    tables = {name: load_file(f) for name, f in zip(table_names(files), files)}
    preview = tables
    source = {
        "dialect": "DuckDB",
        "schema": schema_description(tables),
        "run": lambda sql: run_sql(tables, sql),
    }
    source_id = "|".join(f"{f.name}-{f.size}" for f in files)
    st.caption("Do AI trafia tylko schemat tabel i 3 przykładowe wiersze z każdej. Obliczenia wykonuje DuckDB.")

# Inne źródło = nowa rozmowa
if st.session_state.get("source_id") != source_id:
    st.session_state.source_id = source_id
    st.session_state.messages = []

with st.expander(f"Podgląd danych: {len(preview)} tabel(e)"):
    for name, tab in zip(preview, st.tabs(list(preview))):
        with tab:
            st.caption(f"Tabela `{name}` (pierwsze wiersze)")
            st.dataframe(preview[name].head(50))

if st.session_state.messages and st.button("Wyczyść rozmowę"):
    st.session_state.messages = []
    st.rerun()

# Dotychczasowa rozmowa
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message("user"):
        st.write(msg["question"])
    with st.chat_message("assistant"):
        show_answer(msg, key=str(i))

# Nowe pytanie
question = st.chat_input("Zadaj pytanie, np. sprzedaż według miasta klienta")
if question:
    with st.chat_message("user"):
        st.write(question)

    # Model widzi tylko udane wcześniejsze wymiany
    history = [
        {"question": m["question"], "sql": m["sql"]}
        for m in st.session_state.messages
        if m.get("result") is not None
    ]

    with st.chat_message("assistant"):
        msg = {"question": question, "sql": "", "result": None, "attempts": [], "explanation": ""}
        with st.spinner("Myślę..."):
            try:
                msg["sql"], msg["result"], msg["attempts"] = answer(source, question, history)
            except Exception as e:
                msg["error"] = f"Błąd połączenia z AI: {e}"
        if msg["result"] is not None:
            with st.spinner("Opisuję wynik..."):
                try:
                    msg["explanation"] = explain(question, msg["sql"], msg["result"])
                except Exception as e:
                    msg["explanation"] = f"(Opis niedostępny: {e})"
        show_answer(msg, key=str(len(st.session_state.messages)))

    st.session_state.messages.append(msg)