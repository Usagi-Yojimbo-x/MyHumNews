#!/usr/bin/env python3
"""CheckEval step 5 with an LLM judge: gpt-4o answers the frozen checklist.

    .venv/bin/python rag/eval/checkeval/judge.py --only K05   # one answer, check cost
    .venv/bin/python rag/eval/checkeval/judge.py              # all 12
    .venv/bin/python rag/eval/checkeval/judge.py --compare    # vs human_labels.jsonl

Same inputs the human reviewer saw (question, answer, the answer's citation
list, the 8 passages = title + first 1800 chars) and the same 26 questions.
Not Gemini: Gemini wrote the answers, and a judge from the same family may
favour them. One call per answer with all questions (the paper batches by
sub-dimension); this sends the Burmese passages once instead of 7 times.
Saves only judgments to judge_labels.jsonl, never article text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from oai import MODEL, chat, spent  # noqa: E402
from faithfulness_review import load_passages, load_task  # noqa: E402

OUT = HERE / "judge_labels.jsonl"
# Burmese digits -> 0-9 (--ascii-digits). Tested on K19, where all five figures
# are in their cited passages (checked by digit match): raw digits failed 17/26
# and called 9,245 "not supported"; ASCII digits still failed 14/26 with the same
# claim. So the digit script is not the cause; gpt-4o misreads the Burmese text.
DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")
HUMAN = HERE / "human_labels.jsonl"
# Negative controls: real answers with one planted error each. A judge that
# passes K19 (all figures verified) might just say yes to everything; it must
# also fail these. (base qid, text to find, replacement, kind)
CONTROLS = [
    ("K21", "4.9 million children", "7.4 million children", "changed number"),
    ("K30", "bombed Maungdaw town", "bombed Sittwe town", "wrong place"),
    ("K22", "rising commodity and fuel prices.",
     "rising commodity and fuel prices. The Thai army also detained more than 3,000 "
     "Myanmar workers at the border crossing that day.", "invented claim"),
]


def prompt(t: dict, cl: dict) -> str:
    # Same passage header as rag/generate.py build_prompt: outlet and date included.
    # The first gpt-5 run left them out and flagged every year the generator took
    # from the publication date as "not in the passages".
    ps = "\n\n".join(f"[{i + 1}] {p.get('outlet', '?')}, {p.get('published', '?')}\n"
                     f"Title: {p['title']}\n{p['text']}" for i, p in enumerate(t["passages"]))
    qs = "\n".join(f"{q['id']}: {q['q']}" for d in cl["dimensions"].values() for q in d["questions"])
    return (
        "You are evaluating an English answer that a RAG system generated from 8 Burmese "
        "news passages. Judge only against these passages, not your own knowledge.\n\n"
        f"QUESTION: {t['question']}\n\nANSWER:\n{t['answer']}\n\n"
        f"The answer's citation list: {t['citations']}\n\nPASSAGES:\n{ps}\n\n"
        f"CHECKLIST. {cl['rule']} 'yes' always means better quality.\n{qs}\n\n"
        'Return JSON: {"answers": {"F01": "yes", ...every id...}, '
        '"reasons": {"<id answered no>": "one short sentence on what is wrong"}}')


def load(path: Path) -> dict:
    return {d["qid"]: d for d in map(json.loads, path.open())} if path.exists() else {}


def run(only: str | None, ascii_digits: bool, model: str = MODEL,
        controls: bool = False) -> None:
    cl = json.load(open(HERE / "checklist.json"))
    ids = [q["id"] for d in cl["dimensions"].values() for q in d["questions"]]
    task = [t for t in load_task("without_gold") if not only or t["qid"] == only]
    if controls:
        base = {t["qid"]: t for t in load_task("without_gold")}
        task = []
        for i, (q, old, new, kind) in enumerate(CONTROLS, 1):
            assert old in base[q]["answer"], (q, old)
            task.append({**base[q], "qid": f"C{i}-{q}", "kind": kind,
                         "answer": base[q]["answer"].replace(old, new)})
    passages = load_passages({u for t in task for u in t["urls"]})
    done = load(OUT)
    for t in task:
        if t["qid"] in done:
            continue
        t["passages"] = [{k: (v.translate(DIGITS) if ascii_digits and isinstance(v, str) else v)
                          for k, v in passages[u].items()} for u in t["urls"]]
        before = spent()
        r = json.loads(chat([{"role": "user", "content": prompt(t, cl)}], tag=f"judge:{t['qid']}" + (":ascii" if ascii_digits else ""), model=model))
        ans = {i: str(r["answers"].get(i, "")).lower() for i in ids}
        missing = [i for i, v in ans.items() if v not in ("yes", "no")]
        rec = {"qid": t["qid"], "model": model, "ascii_digits": ascii_digits, "answers": ans,
               "reasons": r.get("reasons", {}), "missing": missing,
               **({"control": t["kind"]} if "kind" in t else {})}
        with OUT.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        nos = [i for i, v in ans.items() if v == "no"]
        print(f"{t['qid']}: no={nos or '-'} missing={missing or '-'}  "
              f"call ${spent() - before:.4f}  total ${spent():.4f}")


def compare() -> None:
    hum, jud = load(HUMAN), load(OUT)
    both = sorted(q for q in hum if q in jud and hum[q].get("done"))
    pairs = [(hum[q]["answers"][i], jud[q]["answers"].get(i), q, i)
             for q in both for i in hum[q]["answers"]]
    agree = sum(h == j for h, j, *_ in pairs)
    print(f"{len(both)} answers, {len(pairs)} question pairs, raw agreement {agree}/{len(pairs)}"
          f" = {agree / len(pairs):.3f}")
    # Cohen's kappa; undefined when a rater never varies (e.g. all "yes").
    n = len(pairs)
    ph = sum(h == "yes" for h, *_ in pairs) / n
    pj = sum(j == "yes" for _, j, *_ in pairs) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    print(f"yes rate: human {ph:.3f}, judge {pj:.3f}; Cohen's kappa "
          + (f"{(agree / n - pe) / (1 - pe):.3f}" if pe < 1 else "undefined (no variation)"))
    for h, j, q, i in pairs:
        if h != j:
            print(f"  {q} {i}: human {h}, judge {j} -- {jud[q]['reasons'].get(i, '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--ascii-digits", action="store_true")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--controls", action="store_true", help="judge the 3 planted-error answers")
    ap.add_argument("--out", help="labels file (default judge_labels.jsonl)")
    a = ap.parse_args()
    if a.out:
        OUT = HERE / a.out
    compare() if a.compare else run(a.only, a.ascii_digits, a.model, a.controls)
