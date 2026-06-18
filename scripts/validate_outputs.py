#!/usr/bin/env python3
"""Validate generated prediction.csv files without reading private data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv_status(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"status": "missing"}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, strict=True))
    except UnicodeDecodeError as exc:
        return {"status": "unicode_error", "error": str(exc)}
    except csv.Error as exc:
        return {"status": "malformed_csv", "error": str(exc)}

    if not rows:
        return {"status": "empty_file"}

    header = rows[0]
    data_rows = rows[1:]
    warnings: list[str] = []
    if not header or all(not str(cell).strip() for cell in header):
        warnings.append("blank_header")
    max_width = max(len(row) for row in rows)
    if max_width != len(header):
        warnings.append("ragged_rows")

    return {
        "status": "ok",
        "columns": len(header),
        "rows": len(data_rows),
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate task prediction.csv files.")
    parser.add_argument("run_dir", help="Run directory containing task_*/prediction.csv")
    parser.add_argument("--task-count", type=int, default=None, help="Expected number of task directories")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    task_dirs = sorted(path for path in run_dir.glob("task_*") if path.is_dir())
    results = []
    for task_dir in task_dirs:
        status = read_csv_status(task_dir / "prediction.csv")
        results.append({"task_id": task_dir.name, **status})

    missing = sum(1 for item in results if item["status"] == "missing")
    malformed = sum(
        1 for item in results if item["status"] in {"unicode_error", "malformed_csv", "empty_file"}
    )
    ok = sum(1 for item in results if item["status"] == "ok")
    summary = {
        "run_dir": str(run_dir),
        "task_dirs_seen": len(task_dirs),
        "expected_task_count": args.task_count,
        "ok_prediction_csv": ok,
        "missing_prediction_csv": missing,
        "malformed_prediction_csv": malformed,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    return 1 if malformed or (args.task_count is not None and len(task_dirs) != args.task_count) else 0


if __name__ == "__main__":
    raise SystemExit(main())
