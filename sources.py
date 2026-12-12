import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEDULE = json.loads((ROOT / "data/schedule.json").read_text())
DAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
DOCUMENTS = json.loads((ROOT / "data/documents.json").read_text())
FRAGMENTS = [
    dict(id=f"{doc['id']}:{i}", label=f"{doc['title']}, {section}", url=doc["url"],
         origin="official_document", text=text)
    for doc in DOCUMENTS
    for i, (section, text) in enumerate(doc["sections"].items(), 1)
]


def vector(text):
    words = re.findall(r"[а-яёa-z0-9]{3,}", text.casefold().replace("ё", "е"))
    return Counter(gram for word in words for gram in
                   (word[i:i + 3] for i in range(len(word) - 2)))


def cosine(a, b):
    norm = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(v * b[k] for k, v in a.items()) / norm if norm else 0


INDEX = [(f, vector(f["label"] + " " + f["text"])) for f in FRAGMENTS]


def search_docs(query: str, scope: str = "all") -> list[dict]:
    """Find up to three numbered fragments from official university documents."""
    q = vector(query)
    matches = sorted(((cosine(q, v), f) for f, v in INDEX
                      if scope == "all" or f["id"].startswith("order:") == (scope == "rules")),
                     key=lambda item: item[0], reverse=True)
    return [f for score, f in matches[:3] if score >= 0.13]


def faq(query: str) -> list[dict]:
    """Find contacts, departments and other general information about Mechmat."""
    return search_docs(query, "institute")


def schedule(group: str, day: str) -> list[dict]:
    """Get classes for one known group and weekday, preserving week markings."""
    rows = [r for r in SCHEDULE["entries"] if r["group"] == group and r["day"] == day]
    if not rows:
        return []
    label = f"{SCHEDULE['file']}, {SCHEDULE['sheet']}, " + ", ".join(r["cell"] for r in rows)
    details = "\n".join(f"{r['time']}: {r['text']}" for r in rows)
    return [dict(id=f"xlsx:{group}:{DAYS.index(day)}", label=label, origin="schedule_snapshot",
                 text=f"{SCHEDULE['institute']}, {SCHEDULE['semester']}; снимок {SCHEDULE['snapshot']}. "
                      f"Группа {group}, {day}.\n{details}")]


def deadlines(query: str) -> list[dict]:
    """Find university deadlines for supplementary assessment (faculty only)."""
    return search_docs(query, "rules")


TOOLS = {fn.__name__: fn for fn in (schedule, faq, search_docs, deadlines)}
ACCESS = {"student": ("schedule", "search_docs", "faq"),
          "teacher": ("schedule", "search_docs", "faq", "deadlines")}
QUERY = {"type": "string", "minLength": 3, "maxLength": 250}
PARAMS = {
    "schedule": {"group": {"type": "string", "pattern": r"^\d{2}-\d{3}$"},
                 "day": {"type": "string", "enum": list(DAYS)}},
    "faq": {"query": QUERY},
    "search_docs": {"query": QUERY},
    "deadlines": {"query": QUERY},
}


def schemas(role):
    return [{"type": "function", "function": {
        "name": name, "description": TOOLS[name].__doc__,
        "parameters": {"type": "object", "properties": PARAMS[name],
                       "required": list(PARAMS[name]), "additionalProperties": False},
    }} for name in ACCESS[role]]


def call(role, name, args):
    if name not in ACCESS[role]:
        raise PermissionError()
    if type(args) is not dict or set(args) != set(PARAMS[name]):
        raise ValueError()
    if any(type(value) is not str for value in args.values()):
        raise ValueError()
    if name == "schedule":
        if not re.fullmatch(r"\d{2}-\d{3}", args["group"]) or args["day"] not in DAYS:
            raise ValueError()
    elif not 3 <= len(args["query"].strip()) <= 250:
        raise ValueError()
    rows = TOOLS[name](**args)
    safe_rows = [{**row, "text": row["text"][:3000]} for row in rows]
    return {"found": bool(rows), "sources": safe_rows}
