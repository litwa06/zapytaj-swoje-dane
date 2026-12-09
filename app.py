import re
import unicodedata
from pathlib import Path
import duckdb
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
import time
from google.genai import errors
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


#  Etap 3: pytanie -> SQL 

SYSTEM_PROMPT = """Jesteś ekspertem SQL i piszesz zapytania dla DuckDB.
Zasady:
- Używaj tylko tabel i kolumn opisanych w schemacie.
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


def ask_model(prompt: str, system: str = SYSTEM_PROMPT) -> str:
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


def question_to_sql(tables: pd.DataFrame, question: str, history: list[dict] | None = None) -> str:
    return extract_sql(ask_model(build_prompt(tables, question, history)))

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


def build_prompt(tables: dict[str, pd.DataFrame], question: str, history: list[dict] | None = None) -> str:
    return f"{schema_description(tables)}\n\n{history_description(history)}Pytanie użytkownika: {question}"

# ---------- Etap 4: bezpieczeństwo i samonaprawianie ----------

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|"
    r"install|load|pragma|call|set|grant|truncate)\b|read_\w+\s*\(",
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


def answer(tables: dict[str, pd.DataFrame], question: str, history: list[dict] | None = None, max_fixes: int = 2):
    """Zwraca (sql, wynik, lista_prób). Przy błędzie prosi AI o poprawkę."""
    sql = question_to_sql(tables, question, history)
    attempts = []
    for _ in range(max_fixes + 1):
        problem = check_sql(sql)
        if problem is None:
            try:
                return sql, run_sql(tables, sql), attempts
            except Exception as e:
                problem = str(e).splitlines()[0]
        attempts.append((sql, problem))
        if len(attempts) > max_fixes:
            break
        fix_prompt = (
            f"{build_prompt(tables, question, history)}\n\n"
            f"Twoje poprzednie zapytanie:\n{sql}\n\nBłąd: {problem}\n"
            "Popraw zapytanie. Zwróć tylko poprawiony SELECT."
        )
        sql = extract_sql(ask_model(fix_prompt))
    return sql, None, attempts


# Etap 5: wykres i komentarz 

def draw_chart(result: pd.DataFrame) -> None:
    if result.shape[1] != 2 or len(result) < 2:
        return
    x, y = result.columns
    if not pd.api.types.is_numeric_dtype(result[y]):
        return
    is_time = pd.api.types.is_datetime64_any_dtype(result[x]) or any(
        w in x for w in ("data", "dzien", "miesiac", "rok", "date", "month", "year")
    )
    if is_time:
        st.line_chart(result, x=x, y=y)
    else:
        st.bar_chart(result, x=x, y=y)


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
    draw_chart(msg["result"])
    if msg.get("explanation"):
        st.info(msg["explanation"])
    st.download_button("Pobierz wynik jako CSV", msg["result"].to_csv(index=False).encode("utf-8"),
                       file_name="wynik.csv", mime="text/csv", key=f"dl-{key}",
                       on_click="ignore")
    
# Interfejs 

st.title("Zapytaj swoje dane")
st.caption("Do AI trafia tylko schemat tabel i 3 przykładowe wiersze z każdej. Obliczenia wykonuje DuckDB.")

files = st.file_uploader("Wgraj jeden lub kilka plików CSV/Excel", type=["csv", "xlsx", "xls"],
                         accept_multiple_files=True)
if not files:
    st.stop()

tables = {name: load_file(f) for name, f in zip(table_names(files), files)}

# Inny zestaw plików = nowa rozmowa
file_id = "|".join(f"{f.name}-{f.size}" for f in files)
if st.session_state.get("file_id") != file_id:
    st.session_state.file_id = file_id
    st.session_state.messages = []

with st.expander(f"Podgląd danych: {len(tables)} tabel(e)"):
    for name, tab in zip(tables, st.tabs(list(tables))):
        with tab:
            st.caption(f"Tabela `{name}`: {len(tables[name])} wierszy, {tables[name].shape[1]} kolumn")
            st.dataframe(tables[name].head(50))

if st.session_state.messages and st.button("Wyczyść rozmowę"):
    st.session_state.messages = []
    st.rerun()

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message("user"):
        st.write(msg["question"])
    with st.chat_message("assistant"):
        show_answer(msg, key=str(i))

question = st.chat_input("Zadaj pytanie, np. sprzedaż według miasta klienta")
if question:
    with st.chat_message("user"):
        st.write(question)

    history = [
        {"question": m["question"], "sql": m["sql"]}
        for m in st.session_state.messages
        if m.get("result") is not None
    ]

    with st.chat_message("assistant"):
        msg = {"question": question, "sql": "", "result": None, "attempts": [], "explanation": ""}
        with st.spinner("Myślę..."):
            try:
                msg["sql"], msg["result"], msg["attempts"] = answer(tables, question, history)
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