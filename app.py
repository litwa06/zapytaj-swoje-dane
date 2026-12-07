import re
import unicodedata

import duckdb
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
import time
from google.genai import errors
MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"] 
TABLE = "dane"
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

def run_sql(df: pd.DataFrame, sql: str) -> pd.DataFrame:
    con = duckdb.connect(config={"enable_external_access": False})
    con.register(TABLE, df)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


#  Etap 3: pytanie -> SQL 

SYSTEM_PROMPT = f"""Jesteś ekspertem SQL i piszesz zapytania dla DuckDB.
Zasady:
- Masz jedną tabelę o nazwie {TABLE}. Używaj tylko kolumn ze schematu.
- Zwracasz WYŁĄCZNIE jedno zapytanie SELECT, bez komentarzy i wyjaśnień.
- Nigdy nie modyfikujesz danych (żadnych INSERT, UPDATE, DELETE, DROP, CREATE).
- Wyniki sortuj sensownie i dodawaj LIMIT 100, chyba że pytanie wymaga więcej.
- Kolumnom wynikowym nadawaj czytelne aliasy po polsku w snake_case.
- Jeśli pytania nie da się odpowiedzieć na podstawie danych, zwróć:
  SELECT 'Brak danych do odpowiedzi na to pytanie' AS komunikat
"""


def schema_description(df: pd.DataFrame, sample_rows: int = 5) -> str:
    cols = "\n".join(f"- {c} ({t})" for c, t in df.dtypes.astype(str).items())
    sample = df.head(sample_rows).to_csv(index=False)
    return f"Tabela {TABLE}, kolumny:\n{cols}\n\nPrzykładowe wiersze (CSV):\n{sample}"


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


def question_to_sql(df: pd.DataFrame, question: str) -> str:
    prompt = f"{schema_description(df)}\n\nPytanie użytkownika: {question}"
    return extract_sql(ask_model(prompt))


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


def answer(df: pd.DataFrame, question: str, max_fixes: int = 2):
    """Zwraca (sql, wynik, lista_prób). Przy błędzie prosi AI o poprawkę."""
    sql = question_to_sql(df, question)
    attempts = []
    for _ in range(max_fixes + 1):
        problem = check_sql(sql)
        if problem is None:
            try:
                return sql, run_sql(df, sql), attempts
            except Exception as e:
                problem = str(e).splitlines()[0]
        attempts.append((sql, problem))
        if len(attempts) > max_fixes:
            break
        fix_prompt = (
            f"{schema_description(df)}\n\nPytanie użytkownika: {question}\n\n"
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


# Interfejs 

st.title("Zapytaj swoje dane")
st.caption("Do AI trafia tylko schemat tabeli i 5 przykładowych wierszy. Obliczenia wykonuje DuckDB.")

file = st.file_uploader("Wgraj plik CSV lub Excel", type=["csv", "xlsx", "xls"])
if file is None:
    st.stop()

df = load_file(file)
with st.expander(f"Podgląd danych: {len(df)} wierszy, {df.shape[1]} kolumn"):
    st.dataframe(df.head(50))

question = st.text_input("Twoje pytanie", placeholder="Np. która kategoria ma największą sprzedaż?")

if st.button("Zapytaj", type="primary") and question:
    with st.spinner("Myślę..."):
        try:
            sql, result, attempts = answer(df, question)
        except Exception as e:
            st.error(f"Błąd połączenia z AI: {e}")
            st.stop()

    st.subheader("Zapytanie SQL")
    st.code(sql, language="sql")

    if result is None:
        st.error("Nie udało się zbudować poprawnego zapytania. Spróbuj zadać pytanie inaczej.")
        with st.expander("Szczegóły prób"):
            for bad_sql, problem in attempts:
                st.code(bad_sql, language="sql")
                st.write(problem)
        st.stop()

    if attempts:
        st.caption(f"Zapytanie zostało automatycznie poprawione (liczba błędów: {len(attempts)}).")

    st.subheader("Wynik")
    st.dataframe(result.head(MAX_ROWS_SHOWN))
    draw_chart(result)

    with st.spinner("Opisuję wynik..."):
        try:
            st.info(explain(question, sql, result))
        except Exception as e:
            st.warning(f"Opis niedostępny: {e}")

    st.download_button("Pobierz wynik jako CSV", result.to_csv(index=False).encode("utf-8"),
                       file_name="wynik.csv", mime="text/csv",
                       on_click="ignore")  