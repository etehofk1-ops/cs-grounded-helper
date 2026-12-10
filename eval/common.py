"""평가 공통: 문항 읽기."""
import csv

from app.config import QUESTIONS_CSV


def load_questions() -> list[dict]:
    with open(QUESTIONS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold_ids"] = [x.strip() for x in (r.get("근거id") or "").split(";") if x.strip()]
    return rows
