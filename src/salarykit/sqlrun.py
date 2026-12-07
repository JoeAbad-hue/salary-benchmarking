"""Run the SQL files in sql/ against DuckDB and return their results."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def connect(raw: pd.DataFrame, clean: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.register("hr_raw_df", raw)
    con.register("employees_df", clean)
    con.execute("CREATE TABLE hr_raw AS SELECT * FROM hr_raw_df")
    con.execute("CREATE TABLE employees AS SELECT * FROM employees_df")
    return con


def run_all(con: duckdb.DuckDBPyConnection, sql_dir: Path, out_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    results = {}
    for f in sorted(Path(sql_dir).glob("*.sql")):
        df = con.execute(f.read_text()).df()
        results[f.stem] = df
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            df.to_csv(Path(out_dir) / f"{f.stem}.csv", index=False)
    return results
