"""Rebuild everything: data, cleaning, SQL outputs, Excel workbook, notebooks.

Usage: python scripts/build_all.py [--skip-notebooks]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salarykit.clean import clean  # noqa: E402
from salarykit.excel import build as build_excel  # noqa: E402
from salarykit.simulate import simulate  # noqa: E402
from salarykit.sqlrun import connect, run_all  # noqa: E402


def main(skip_notebooks: bool = False):
    raw, truth = simulate()
    (ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    hidden = ["_true_level", "_true_usd"]
    raw.drop(columns=hidden).to_csv(ROOT / "data" / "raw" / "hr_extract.csv", index=False)
    raw[["employee_id", *hidden]].drop_duplicates("employee_id").rename(
        columns={"_true_level": "true_level", "_true_usd": "true_salary_usd"}
    ).to_csv(ROOT / "data" / "raw" / "ground_truth_simulation_only.csv", index=False)
    (ROOT / "data" / "raw" / "injected_issues.json").write_text(json.dumps(truth, indent=2))

    df, audit = clean(raw)
    df.drop(columns=hidden).to_csv(ROOT / "data" / "processed" / "employees_clean.csv", index=False)
    audit.frame().to_csv(ROOT / "reports" / "cleaning_audit.csv", index=False)

    con = connect(raw.drop(columns=hidden), df.drop(columns=hidden))
    results = run_all(con, ROOT / "sql", ROOT / "reports" / "sql")
    info = build_excel(
        df.drop(columns=hidden), results["02_salary_bands"], ROOT / "excel" / "Salary_Band_Calculator.xlsx"
    )
    print("excel:", info)

    if not skip_notebooks:
        import nbformat
        from nbclient import NotebookClient

        for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            nb = nbformat.read(nb_path, as_version=4)
            NotebookClient(
                nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}
            ).execute()
            nbformat.write(nb, nb_path)
            print("executed", nb_path.name)


if __name__ == "__main__":
    main(skip_notebooks="--skip-notebooks" in sys.argv)
