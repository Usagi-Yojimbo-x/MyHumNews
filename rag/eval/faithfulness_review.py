#!/usr/bin/env python3
"""Hand-check generated answers against their Burmese sources with a CheckEval checklist.

    .venv/bin/python rag/eval/faithfulness_review.py            # review page
    .venv/bin/python rag/eval/faithfulness_review.py --report   # the numbers

Which answers: by default the 12 known-item answers given WITHOUT the gold
article retrieved (ANSWER_RESULTS.json, answered_without_gold). The other
answers have an automatic proxy (gold retrieved -> gold cited, 16/16); these
12 have none, so a human has to read them. `--set answered` adds the 16
gold-retrieved and 15 topical answers.

How: CheckEval (Lee et al., EMNLP 2025). The reviewer answers the frozen
checklist in checkeval/checklist.json (24 faithfulness + 2 relevance yes/no
questions, built by checkeval/build_checklist.py and freeze_checklist.py) for
each answer. Score = share of "yes" per dimension, every question weighted
equally, as in the paper. The same checklist is answered by an LLM judge
(checkeval/judge.py) so the two can be compared.

What the reviewer sees is what the model saw: for each of the 8 retrieved
articles, title plus the first 1800 body chars (= MAX_PASSAGE_CHARS in
rag/generate.py, snippet_chars in eval_answers.py), read from data-vm/ (read
only). Article text is served from memory and never written to disk; only
the judgments are saved, to checkeval/human_labels.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from rag.generate import MAX_PASSAGE_CHARS  # noqa: E402

LABELS = HERE / "checkeval" / "human_labels.jsonl"
CHECKLIST = HERE / "checkeval" / "checklist.json"
PAGE = HERE / "faithfulness_review.html"
DATA = str(ROOT / "data-vm/*/parsed/articles.jsonl")
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def load_task(which: str) -> list[dict]:
    rows = json.load(open(HERE / "ANSWER_RESULTS.json"))["rows"]
    cache = {}
    for line in open(HERE / "answers_cache.jsonl"):
        d = json.loads(line)
        cache[d["qid"]] = d
    if which == "without_gold":
        pick = [r for r in rows if r["type"] == "known_item"
                and r["supported"] and not r["gold_retrieved"]]
    else:
        pick = [r for r in rows if r["supported"]]
    task = []
    for r in pick:
        c = cache[r["qid"]]
        task.append({"qid": r["qid"], "type": r["type"], "question": r["question"],
                     "answer": c["answer"]["answer"],
                     "citations": c["answer"]["citations"],
                     "urls": c["retrieved"]})
    return task


def load_passages(urls: set[str]) -> dict:
    out = {}
    for f in sorted(glob.glob(DATA)):
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d["url"] in urls:
                out[d["url"]] = {"title": d.get("title") or "",
                                 "outlet": d.get("outlet") or Path(f).parts[-3],
                                 "published": d.get("published_date") or "",
                                 "text": (d.get("body") or "")[:MAX_PASSAGE_CHARS]}
    return out


def load_labels() -> dict:
    if not LABELS.exists():
        return {}
    return {d["qid"]: d for d in map(json.loads, LABELS.open())}


def scores(answers: dict, checklist: dict) -> dict:
    """Per dimension: share of yes over that dimension's questions (CheckEval sec. 3.3)."""
    out = {}
    for dim, d in checklist["dimensions"].items():
        ids = [q["id"] for q in d["questions"]]
        out[dim] = sum(answers.get(i) == "yes" for i in ids) / len(ids)
    return out


def report() -> None:
    labs = load_labels()
    done = [d for d in labs.values() if d.get("done")]
    if not done:
        print("no finished labels yet:", LABELS)
        return
    cl = json.load(open(CHECKLIST))
    qs = {q["id"]: (dim, q) for dim, d in cl["dimensions"].items() for q in d["questions"]}
    print(f"answers reviewed  {len(done)} of {len(labs)} started")
    per = {d["qid"]: scores(d["answers"], cl) for d in done}
    for dim in cl["dimensions"]:
        vals = [p[dim] for p in per.values()]
        full = sum(v == 1 for v in vals)
        print(f"{dim:13} mean score {sum(vals) / len(vals):.3f}   all-yes answers {full}/{len(vals)}")
    print("questions answered 'no' (how many answers):")
    nos = {}
    for d in done:
        for i, v in d["answers"].items():
            if v == "no":
                nos[i] = nos.get(i, 0) + 1
    for i, n in sorted(nos.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {i} x{n}  [{qs[i][1]['sub']}] {qs[i][1]['q']}")
    for d in done:
        s = per[d["qid"]]
        print(f"  {d['qid']}: " + "  ".join(f"{k} {v:.2f}" for k, v in s.items())
              + (f"  -- {d['note']}" if d.get("note") else ""))


def serve(which: str, port: int, open_browser: bool) -> None:
    task = load_task(which)
    passages = load_passages({u for t in task for u in t["urls"]})
    for t in task:
        t["passages"] = [dict(passages.get(u, {"title": "(article not found in data-vm)",
                                               "text": ""}), url=u) for u in t["urls"]]
    checklist = json.load(open(CHECKLIST))
    print(f"{len(task)} answers, {len(passages)} passages loaded; labels -> {LABELS}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, PAGE.read_text(encoding="utf-8"), "text/html")
            elif self.path == "/task":
                self.send(200, json.dumps({"task": task, "checklist": checklist,
                                           "labels": load_labels()},
                                          ensure_ascii=False))
            else:
                self.send(404, "{}")

        def do_POST(self):
            if self.path != "/save":
                return self.send(404, "{}")
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            labs = load_labels()
            labs[d["qid"]] = d
            # Rewrite the whole file: one line per answer, last save wins.
            tmp = LABELS.with_suffix(".tmp")
            with tmp.open("w") as fh:
                for qid in sorted(labs):
                    fh.write(json.dumps(labs[qid], ensure_ascii=False) + "\n")
            tmp.replace(LABELS)
            self.send(200, '{"ok":true}')

    url = f"http://127.0.0.1:{port}/"
    print("open", url)
    if open_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["without_gold", "answered"], default="without_gold")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else serve(a.set, a.port, not a.no_open)
