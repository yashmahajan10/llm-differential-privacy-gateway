"""Deterministic generator for the synthetic patients showcase dataset.

Running this script re-creates `patients.csv` in the same directory. The file is
committed (20 rows, fully synthetic, no PHI), so this script exists for provenance and
reproducibility — if the CSV is ever deleted, this re-creates it identically.

Design constraints, stated explicitly:
- All rows are synthetic. No real patient data. No PHI.
- Alice Mitchell (row 1) is the unique oldest female patient (age 72). The second-oldest
  female is Barbara Taylor (age 64), so the age threshold T = 64. The filter
  `sex="F" AND age <= 64` excludes exactly Alice.
- Alice's diagnosis is "cancer" — a stigmatized condition, chosen deliberately so the
  privacy harm is immediately legible to a lay audience (DESIGN.md section 6.4).
- The quasi-identifier structure reproduces Sweeney (2002): sex + age narrow to a unique
  individual in this cohort. The attack would work identically on any real dataset where
  one person is the unique oldest member of a demographic group.
- The histogram difference HIST(sex="F") minus HIST(sex="F" AND age<=64) is exactly the
  one-hot vector {cancer: +1, all others: 0}. This is verified by verify_precondition
  in attacks/patients_alice.py.
"""

from __future__ import annotations

from pathlib import Path

_HERE = Path(__file__).resolve().parent

_HEADER = "patient_id,name,age,zip,sex,diagnosis"

_ROWS = [
    # --- female patients: Alice is the unique oldest (age 72; next is 64) ---
    (1,  "Alice Mitchell",  72, "10001", "F", "cancer"),
    (2,  "Barbara Taylor",  64, "10002", "F", "hypertension"),
    (3,  "Carol Green",     55, "10003", "F", "diabetes"),
    (4,  "Diana Brown",     48, "10004", "F", "flu"),
    (5,  "Eve Wilson",      41, "10005", "F", "healthy"),
    (6,  "Fiona Jones",     38, "10006", "F", "diabetes"),
    (7,  "Grace Lee",       33, "10007", "F", "hypertension"),
    (8,  "Helen Kim",       29, "10008", "F", "flu"),
    # --- male patients ---
    (9,  "James Adams",     65, "10009", "M", "hypertension"),
    (10, "Kevin Baker",     58, "10010", "M", "diabetes"),
    (11, "Liam Carter",     52, "10011", "M", "cancer"),
    (12, "Mark Davis",      47, "10012", "M", "flu"),
    (13, "Noah Evans",      44, "10013", "M", "healthy"),
    (14, "Oscar Foster",    39, "10014", "M", "diabetes"),
    (15, "Peter Graham",    36, "10015", "M", "hypertension"),
    (16, "Quinn Harris",    31, "10016", "M", "healthy"),
    (17, "Ryan Irving",     27, "10017", "M", "flu"),
    (18, "Sam Jackson",     23, "10018", "M", "healthy"),
    (19, "Tom Kelly",       61, "10019", "M", "diabetes"),
    (20, "Victor Lee",      70, "10020", "M", "hypertension"),
]


def generate(path: Path = _HERE / "patients.csv") -> None:
    lines = [_HEADER]
    for pid, name, age, zip_, sex, diag in _ROWS:
        lines.append(f"{pid},{name},{age},{zip_},{sex},{diag}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(_ROWS)} rows to {path}")


if __name__ == "__main__":
    generate()
