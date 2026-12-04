"""Minimal OpenAI chat client with a hard spending cap (stdlib only).

Paid API: allowed for this CheckEval check only, total budget under $8 (user,
2026-12-04). Every call's token usage and cost goes to spend_log.jsonl; a call
is refused once the logged total reaches CAP_USD, well below the budget.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOG = HERE / "spend_log.jsonl"
MODEL = "gpt-4o-2024-11-20"  # pinned snapshot; CheckEval used GPT-4o
# USD per 1M tokens (input, output) for gpt-4o. Check against OpenAI's pricing page.
# gpt-5 (openai.com pricing, 2026-12-04); its reasoning tokens bill as output.
PRICE = {"gpt-4o-2024-11-20": (2.50, 10.00), "gpt-5-2025-08-07": (1.25, 10.00)}
CAP_USD = 3.00


def _key() -> str:
    for line in (ROOT / ".env").open():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("OPENAI_API_KEY not in .env")


def spent() -> float:
    if not LOG.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in LOG.open())


def chat(messages: list[dict], tag: str, model: str = MODEL, json_mode: bool = True) -> str:
    if spent() >= CAP_USD:
        raise SystemExit(f"spending cap reached: ${spent():.4f} >= ${CAP_USD}")
    pin, pout = PRICE[model]  # KeyError before the call: no unpriced model runs
    body = {"model": model, "messages": messages}
    if not model.startswith("gpt-5"):  # reasoning models reject temperature
        body.update(temperature=0, seed=0)
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + _key(), "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=180))
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(5 * (attempt + 1))
                continue
            raise SystemExit(f"OpenAI HTTP {e.code}: {e.read()[:300]!r}")
    u = d["usage"]
    usd = u["prompt_tokens"] * pin / 1e6 + u["completion_tokens"] * pout / 1e6
    with LOG.open("a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag,
                             "model": d["model"], "in": u["prompt_tokens"],
                             "out": u["completion_tokens"], "usd": round(usd, 6)}) + "\n")
    return d["choices"][0]["message"]["content"]
