"""Metadata filters, department auto-detection, user access level, and filter logging."""
from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

DEFAULT_MIN_YEAR = 2025   # policy: only "current" documents unless told otherwise


@dataclass(frozen=True)
class User:
    name: str
    access_level: int     # may read confidentiality <= access_level


@dataclass(frozen=True)
class Filters:
    department: str | None = None
    min_year: int | None = None
    doc_types: tuple[str, ...] | None = None

    def matches(self, chunk) -> bool:
        if self.department and chunk.department != self.department:
            return False
        if self.min_year and chunk.year < self.min_year:
            return False
        if self.doc_types and chunk.doc_type not in self.doc_types:
            return False
        return True


# ---------- automatic department detection ----------
DEPT_PATTERNS = {
    "HR": r"\b(?:work from home|wfh|remote work|leave|notice period|resign|maternity|paternity|salary|salaries|probation|onboarding|sick)",
    "Finance": r"\b(?:expense|reimburs|invoice|budget|travel|hotel|claim|per diem)",
    "IT": r"\b(?:password|vpn|laptop|wi-?fi|software|helpdesk)",
    "Legal": r"\b(?:nda|contract|legal|agreement|non-disclosure)",
    "Security": r"\b(?:security|incident|phishing|breach)",
}
_COMPILED = {d: re.compile(p, re.I) for d, p in DEPT_PATTERNS.items()}


def detect_department(question: str) -> str | None:
    """Keyword scoring. Returns None when nothing matches or two departments tie."""
    scores = {d: len(rx.findall(question)) for d, rx in _COMPILED.items()}
    best = max(scores.values())
    if best == 0:
        return None
    winners = [d for d, s in scores.items() if s == best]
    return winners[0] if len(winners) == 1 else None


def detect_department_llm(question: str) -> str | None:
    """Optional LLM detector (needs OPENAI_API_KEY). Falls back to None on any error."""
    try:
        from openai import OpenAI
        resp = OpenAI().chat.completions.create(
            model="gpt-4o-mini", temperature=0, max_tokens=5,
            messages=[
                {"role": "system", "content": "Classify the question into exactly one of: HR, Finance, IT, Legal, Security, NONE. Reply with the label only."},
                {"role": "user", "content": question},
            ],
        )
        label = resp.choices[0].message.content.strip()
        return label if label in DEPT_PATTERNS else None
    except Exception:
        return None


def build_auto_filters(question: str, min_year: int | None = DEFAULT_MIN_YEAR, use_llm: bool = False) -> Filters:
    dept = detect_department(question)
    if dept is None and use_llm and os.getenv("OPENAI_API_KEY"):
        dept = detect_department_llm(question)
    return Filters(department=dept, min_year=min_year)


# ---------- bonus: log the filters used for each query ----------
class FilterLogger:
    def __init__(self, path: str = "logs/filters.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, query: str, user: User, filters: Filters | None, result_ids: list[str], note: str = "") -> dict:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "user": user.name,
            "access_level": user.access_level,
            "query": query,
            "filters": asdict(filters) if filters else None,
            "results": result_ids,
            "note": note,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
