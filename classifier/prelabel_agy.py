#!/usr/bin/env python3
"""
LLM labels for the 7 HumSet labels through the `agy` CLI (Gemini via the
user's own Antigravity account: no API key, no spend).

    # 1. measure the labeller on gold first (never skip this)
    python -m classifier.prelabel_agy --task classifier/data/humset_task.jsonl \
        --urls classifier/data/annot-llm-argon/val_urls.txt \
        --out classifier/data/annot-llm-argon/labels-val.jsonl
    python -m classifier.score_multilabel --gold classifier/data/humset_gold.jsonl \
        --pred classifier/data/annot-llm-argon/labels-val.jsonl --agreement

    # 2. then label training articles
    python -m classifier.prelabel_agy --task classifier/data/humset_round3_serve.jsonl \
        --urls <train-half urls> --out classifier/data/annot-llm-argon/labels-r3train.jsonl

Output is TRAINING data only. It must never be merged into humset_gold.jsonl
or into a test half: a test set labelled by the LLM measures the LLM.

Resumable: urls already in --out are skipped, so Ctrl-C and rerun.

The prompt is the HUMSET_GUIDE.md label table and confusions, plus the two
rules the Haiku audit (gold_audit_haiku.md) found mattered: casualties
whenever a death/injury count is stated, and casualties does not need
shock_event. Those two lines moved Haiku from 0.388 to 0.585 mean kappa.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from classifier.humset import LABELS

PROMPT_HEAD = """You label Burmese news articles for a humanitarian monitoring project.
Assign one or more of these 7 labels to each article. Multiple labels are normal.

context: the surrounding situation, not an event: politics, economy, demography, law,
  security, socio-cultural background. Analysis and explainers. Myanmar politics,
  economy, sanctions, diplomacy, detention, elections and trade are context, never other.
shock_event: the hazard or incident itself: an airstrike, earthquake, flood, raid,
  battle. What happened.
displacement: people moving or unable to: fleeing, IDPs, refugees, camps, returns,
  numbers displaced.
casualties: dead, injured, missing. Counts or named victims. Apply it whenever the
  article states a death or injury count. It does not require shock_event.
humanitarian_access: aid reaching people or failing to: blocked roads, denied
  permission, besieged areas, aid suspension, relief operations, access constraints,
  who is cut off. NOT general suffering or need on its own; the article must be
  about aid or access to people/goods.
information_communication: information itself as the subject: internet or phone
  shutdowns, censorship, press freedom, journalists detained, rumour and
  misinformation, how people get news. Merely quoting a Facebook post does not count.
other: no humanitarian relevance at all for someone monitoring Myanmar (foreign sport,
  entertainment, celebrity, foreign news with no Myanmar angle). EXCLUSIVE: if you use
  other, use no other label. When torn between other and context, choose context.

Confusions: "Airstrike kills 3" is shock_event + casualties. Displacement is PEOPLE
moving; humanitarian_access is AID moving or blocked. context is the backdrop; if the
article reports something that happened it is probably not context alone.

Do not use any tools. Do not read or write files. Reply with ONLY a JSON array, one
object per article, in the same order, like:
[{"id": 3, "labels": ["shock_event", "casualties"], "gist": "one-line English summary"}]

Articles:
"""


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def build_prompt(batch: list[dict], max_chars: int) -> str:
    parts = [PROMPT_HEAD]
    for k, r in enumerate(batch):
        body = (r.get("body") or "")[:max_chars]
        parts.append(f"\n### id {k}\nTitle: {r.get('title', '')}\nText: {body}\n")
    return "".join(parts)


def parse(out: str, n: int) -> list[dict] | None:
    # The CLI sometimes wraps JSON in ``` fences; take the outermost array.
    m = re.search(r"\[.*\]", out, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    by_id = {}
    for o in arr:
        if isinstance(o, dict) and isinstance(o.get("id"), int):
            by_id[o["id"]] = o
    if sorted(by_id) != list(range(n)):
        return None
    return [by_id[k] for k in range(n)]


def clean(labels) -> list[str] | None:
    labs = sorted({l for l in (labels or []) if l in LABELS})
    if not labs:
        return None
    if "other" in labs and len(labs) > 1:
        # 'other' is exclusive by the guide; a mixed answer means the model
        # saw humanitarian content, so keep the content labels.
        labs = [l for l in labs if l != "other"]
    return labs


def call_agy(prompt: str, model: str, timeout: int, cwd: str) -> str:
    # Run from an empty temp dir so the agent has no project files in its
    # workspace even if it ignores "do not use tools".
    p = subprocess.run(
        ["agy", "-p", prompt, "--model", model, "--sandbox",
         "--print-timeout", f"{timeout}s"],
        capture_output=True, text=True, cwd=cwd, timeout=timeout + 30)
    return p.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=Path, required=True,
                    help="jsonl with url, title, body")
    ap.add_argument("--urls", type=Path,
                    help="optional file of urls to label (one per line)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gemini-4-argon-medium")
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    rows = load_jsonl(args.task)
    if args.urls:
        want = [u.strip() for u in args.urls.open() if u.strip()]
        by_url = {r["url"]: r for r in rows}
        missing = [u for u in want if u not in by_url]
        if missing:
            print(f"{len(missing)} urls not in task, e.g. {missing[0]}",
                  file=sys.stderr)
            return 1
        rows = [by_url[u] for u in want]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["url"] for l in args.out.open()} \
        if args.out.exists() else set()
    todo = [r for r in rows if r["url"] not in done]
    print(f"{len(rows)} articles, {len(done)} already done, {len(todo)} to label")

    failed = 0
    with tempfile.TemporaryDirectory() as cwd, args.out.open("a") as f:
        for s in range(0, len(todo), args.batch):
            batch = todo[s:s + args.batch]
            prompt = build_prompt(batch, args.max_chars)
            res = None
            for attempt in range(args.retries + 1):
                t0 = time.time()
                try:
                    out = call_agy(prompt, args.model, args.timeout, cwd)
                except subprocess.TimeoutExpired:
                    out = ""
                res = parse(out, len(batch))
                if res:
                    break
                print(f"  batch {s}: bad output (attempt {attempt + 1}): "
                      f"{out[:200]!r}", file=sys.stderr)
            if not res:
                failed += len(batch)
                continue
            for r, o in zip(batch, res):
                labs = clean(o.get("labels"))
                if labs is None:
                    failed += 1
                    continue
                f.write(json.dumps({
                    "url": r["url"], "i": r.get("i"), "site": r.get("site"),
                    "annotator": f"llm:{args.model}",
                    "reason": o.get("gist"),
                    "published_date": r.get("published_date"),
                    "labelled_at": date.today().isoformat(),
                    "labels": labs, "pass": "llm-agy",
                }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(s + args.batch, len(todo))}/{len(todo)} "
                  f"({time.time() - t0:.0f}s)")
    print(f"done; {failed} failed (rerun to retry them)")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
