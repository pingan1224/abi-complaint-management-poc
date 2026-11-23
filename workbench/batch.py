"""Load complaint rows from a course dataset CSV for batch triage.

Heldout data is never loaded: a file whose rows say dataset_split ~ "heldout" is refused, and
rows whose case_id (or narrative) also appears in the Heldout file are dropped.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

TEXT_COLUMN = "consumer_complaint_narrative"


class BatchError(ValueError):
    pass


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def list_datasets(directory: str | Path) -> list[Path]:
    d = Path(directory) if directory else None
    if not d or not d.is_dir():
        return []
    return sorted(p for p in d.glob("*.csv") if "heldout" not in p.name.lower())


def heldout_keys(path: str | Path | None) -> tuple[set, set]:
    if not path or not Path(path).exists():
        return set(), set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r.get("case_id", "") for r in rows} - {""}, {_norm(r.get(TEXT_COLUMN, "")) for r in rows} - {""}


def read_rows(source, start: int = 1, count: int = 20, heldout_csv: str | Path | None = None,
              product: str | None = "Credit card") -> tuple[list[dict], dict]:
    """Rows start..start+count-1 (1-based, after dropping empty/heldout rows) and a summary.

    `source` is a path or a file-like object with CSV bytes/text (an upload). Only rows of
    `product` are kept when the file has a product column (the workbench's labels are the
    credit-card teams).
    """
    if hasattr(source, "read"):
        raw = source.read()
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
        rows = list(csv.DictReader(io.StringIO(text)))
        name = getattr(source, "name", "upload.csv")
    else:
        with open(source, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        name = Path(source).name
    if not rows or TEXT_COLUMN not in rows[0]:
        raise BatchError(f"No '{TEXT_COLUMN}' column in {name}.")
    if "heldout" in name.lower() or any("heldout" in (r.get("dataset_split") or "").lower() for r in rows):
        raise BatchError("Heldout data is reserved for final evaluation and is not imported.")

    ids, texts = heldout_keys(heldout_csv)
    total = len(rows)
    kept = [r for r in rows if r[TEXT_COLUMN].strip()
            and (not product or "product" not in r or r["product"] == product)
            and r.get("case_id", "") not in ids and _norm(r[TEXT_COLUMN]) not in texts]
    start = max(1, int(start))
    picked = kept[start - 1: start - 1 + max(0, int(count))]
    for i, r in enumerate(picked, start):
        r["_row"] = i
    return picked, {"file": name, "rows": total, "eligible": len(kept), "dropped": total - len(kept),
                    "start": start, "count": len(picked)}
