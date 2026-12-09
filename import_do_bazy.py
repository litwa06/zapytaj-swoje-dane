"""Jednorazowy import plików CSV/Excel do bazy MariaDB/MySQL.

Użycie (w folderze projektu, z aktywnym .venv):
    python import_do_bazy.py sprzedaz_przyklad.csv klienci.csv

Dane logowania czyta z sekcji [mysql_import] w .streamlit/secrets.toml.
Każdy plik staje się tabelą o nazwie z pliku (np. klienci.csv -> klienci).
Istniejąca tabela o tej samej nazwie jest zastępowana.
"""
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

import pandas as pd
from sqlalchemy import URL, create_engine


# Te same reguły nazw co w app.py, żeby kolumny w bazie i w plikach nazywały się tak samo
def clean_column(name: str) -> str:
    name = str(name).strip().lower().replace("ł", "l")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    if not name:
        name = "kolumna"
    if name[0].isdigit():
        name = "k_" + name
    return name


def clean_columns(columns) -> list[str]:
    result, seen = [], {}
    for col in columns:
        base = clean_column(col)
        seen[base] = seen.get(base, 0) + 1
        result.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return result


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, sep=None, engine="python")


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        sys.exit(1)

    with open(".streamlit/secrets.toml", "rb") as f:
        cfg = tomllib.load(f)["mysql_import"]

    engine = create_engine(URL.create(
        "mysql+pymysql",
        username=cfg["user"],
        password=cfg["password"],
        host=cfg.get("host", "localhost"),
        port=cfg.get("port", 3306),
        database=cfg["database"],
        query={"charset": "utf8mb4"},
    ))

    for path, table in zip(paths, clean_columns(p.stem for p in paths)):
        df = read_any(path)
        df.columns = clean_columns(df.columns)
        # Kolumny z datami zapisujemy jako DATETIME, a nie tekst
        for col in df.columns:
            if col.startswith("data"):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        df.to_sql(table, engine, if_exists="replace", index=False, chunksize=1000)
        print(f"{path.name} -> tabela {table}: {len(df)} wierszy, {df.shape[1]} kolumn")


if __name__ == "__main__":
    main()
