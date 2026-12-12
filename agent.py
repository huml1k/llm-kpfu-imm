import datetime as dt
import json
import time
from functools import partial
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from sources import ROOT, call, schemas

SYSTEM = (ROOT / "prompts/system_v1.md").read_text()
SUMMARY = (ROOT / "prompts/summary_v1.md").read_text()
EMPTY = {"answer": "По доступным источникам не удалось подготовить ответ.",
         "found": False, "sources": []}


def post(url, payload, timeout, headers=None):
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", **(headers or {})})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def token_bound(value):
    # Conservative byte budget when the routed model's tokenizer is unknown.
    return len(json.dumps(value, ensure_ascii=False).encode())


class Router:
    def __init__(self, key, model, log):
        self.model = model
        self.request = partial(post, "https://openrouter.ai/api/v1/chat/completions",
                               headers={"Authorization": f"Bearer {key}"})
        self.log = Path(log)

    def audit(self, **fields):
        with self.log.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(),
                                   **fields}, ensure_ascii=False) + "\n")

    def complete(self, messages, tools=None, *, timeout=15, max_tokens=650):
        payload = dict(model=self.model, messages=messages, temperature=0,
                       max_tokens=max_tokens)
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        result = self.request(payload, timeout=timeout)
        usage = result.get("usage") or {}
        self.audit(event="usage", model=result.get("model", self.model),
                   usage={k: usage[k] for k in ("prompt_tokens", "completion_tokens",
                                                "total_tokens") if k in usage},
                   cost_usd=usage.get("cost"))
        return result["choices"][0]["message"], usage.get("total_tokens", 0)

    def summarize(self, old, messages):
        if not messages:
            return old
        # The local fallback preserves the earliest and most recent context.
        fallback = old[:360] + " " + " / ".join(
            m["content"][:100] for m in (messages[:2] + messages[-2:]))
        try:
            result, _ = self.complete([
                {"role": "system", "content": SUMMARY},
                {"role": "user", "content": json.dumps({"summary": old,
                    "messages": messages}, ensure_ascii=False)[:4500]},
            ], timeout=8, max_tokens=180)
            return (result.get("content") or fallback)[:650]
        except (OSError, KeyError, ValueError, TypeError):
            return fallback[:650]


def parse_answer(raw, evidence):
    value = json.loads(raw or "")
    if type(value) is not dict or set(value) != {"answer", "found", "sources"}:
        raise ValueError()
    answer, found, sources = value["answer"], value["found"], value["sources"]
    if (type(answer) is not str or not 1 <= len(answer.strip()) <= 2200
            or type(found) is not bool or type(sources) is not list
            or len(sources) > 8 or any(type(s) is not str or s not in evidence for s in sources)
            or found != bool(sources)):
        raise ValueError()
    return dict(answer=answer.strip(), found=found,
                sources=[evidence[s] for s in dict.fromkeys(sources)])


def reply(router, question, role, profile, history, summary="", dispatch=call):
    today = dt.datetime.now(ZoneInfo("Europe/Moscow")).date()
    messages = [{"role": "system", "content": f"{SYSTEM}\nДата в Казани: {today.isoformat()}."},
                {"role": "user", "content": json.dumps({
                    "origin": "conversation_and_confirmed_profile", "summary": summary,
                    "profile": profile, "history": history, "question": question,
                }, ensure_ascii=False)}]
    allowed = schemas(role)
    evidence = {}
    seen = set()
    budget = 22000
    expires = time.monotonic() + 55
    retry = False
    steps = 0
    try:
        for iteration in range(7):
            remaining = expires - time.monotonic()
            size = token_bound(messages) + token_bound(allowed)
            if remaining <= 0 or budget - size < 150:
                break
            message, used = router.complete(messages, allowed if steps < 5 and not retry else None,
                                            timeout=min(remaining, 15),
                                            max_tokens=min(650, budget - size))
            budget -= max(size, used)
            calls = message.get("tool_calls") or []
            if not calls:
                try:
                    return parse_answer(message.get("content"), evidence)
                except (ValueError, TypeError):
                    if retry:
                        break
                    retry = True
                    messages.append({"role": "user", "content":
                        "Исправь итоговый JSON. Нужны answer, found и sources. "
                        "Используй только идентификаторы источников из полученных результатов."})
                    continue
            if retry or len(calls) > 5 - steps:
                break
            messages.append({"role": "assistant", "content": message.get("content"),
                             "tool_calls": calls})
            for item in calls:
                steps += 1
                fn = item["function"]
                name = fn["name"]
                outcome = "ok"
                try:
                    args = json.loads(fn["arguments"])
                    signature = (name, json.dumps(args, sort_keys=True))
                    if signature in seen:
                        result = {"found": False, "error": "Repeated call"}
                        outcome = "duplicate"
                    else:
                        seen.add(signature)
                        result = dispatch(role, name, args)
                        evidence.update((row["id"], row) for row in result["sources"])
                except PermissionError:
                    result, outcome = {"found": False, "error": "Access denied"}, "denied"
                except (ValueError, TypeError):
                    result, outcome = {"found": False, "error": "Invalid arguments"}, "invalid"
                router.audit(event="tool", name=name if name in
                             {"schedule", "faq", "search_docs", "deadlines"} else "unknown",
                             step=steps, outcome=outcome, role=role)
                messages.append({"role": "tool", "tool_call_id": item["id"],
                                 "content": json.dumps(result, ensure_ascii=False)})
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        router.audit(event="request_error", kind=type(error).__name__)
    return EMPTY.copy()
