#!/usr/bin/env python3
"""RAG with vs without the humanitarian label filter (proposal ablation 3).

    .venv/bin/python rag/eval/label_filter.py                       # 38k index
    RAG_INDEX=rag/index_full RAG_DATA=dataset/myhumnews.jsonl \
    RAG_LABELS=classifier/data/corpus_labels_full.jsonl \
        .venv/bin/python rag/eval/label_filter.py                   # 134k index

Same 29 known-item questions and the deployed ranking (dense + gazetteer,
alpha 0.10). The filter is ui/serve.py's: predicted `labels_filter`, OR-ed,
only the 4 FILTER_LABELS. Two settings:

  humanitarian  keep articles with any of the 4 labels. No per-question
                choice, so nothing here was tuned to the answers.
  question      keep articles with any of the question's `expected_labels`.
                These were written with the questions, by someone who had
                read the target article, so treat this row as optimistic.

A filter can only help ranking by removing competitors, and can only hurt by
removing the target when the classifier mislabels it, so both are counted.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rag import embed  # noqa: E402
from rag.eval.hybrid import GAZ, IDX, load_bodies, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
LABELS = os.environ.get("RAG_LABELS", "classifier/data/corpus_labels.jsonl")
FILTER_LABELS = {"context", "shock_event", "displacement", "casualties"}  # = ui/serve.py
ALPHA = 0.10                                                               # = ui/serve.py


def main() -> None:
    ki = [q for q in map(json.loads, (HERE / "questions.jsonl").open())
          if q["type"] == "known_item"]
    vecs = np.load(IDX / "vectors.npy", mmap_mode="r")
    urls = [json.loads(l)["url"] for l in (IDX / "meta.jsonl").open()]
    pred = {}
    for l in open(LABELS):
        d = json.loads(l)
        pred[d["url"]] = set(d.get("labels_filter") or []) & FILTER_LABELS
    labs = [pred.get(u, set()) for u in urls]
    print(f"index {len(urls)} docs, labels for {sum(u in pred for u in urls)}")

    bodies = load_bodies(set(urls))
    gaz = json.load(open(GAZ))
    qv = embed.encode([q["question"] for q in ki], max_len=64, batch=16)
    dense = np.asarray(vecs @ qv.T)

    settings = {"none": lambda q: None,
                "humanitarian": lambda q: FILTER_LABELS,
                "question": lambda q: (set(q["expected_labels"]) & FILTER_LABELS) or None}
    ranks = {s: [] for s in settings}
    lost = {s: [] for s in settings}
    kept = {s: [] for s in settings}
    for j, q in enumerate(ki):
        hits = [en for en in gaz if re.search(rf"\b{re.escape(en)}\b", q["question"], re.I)]
        forms = [norm(gaz[en]["match"]) for en in hits]
        lex = np.array([any(f in bodies.get(u, "") for f in forms) if forms else False
                        for u in urls], float)
        score = dense[:, j] + ALPHA * lex
        tgt = set(q["target_urls"])
        for s, want in settings.items():
            w = want(q)
            mask = np.ones(len(urls), bool) if w is None else np.array([bool(l & w) for l in labs])
            kept[s].append(mask.mean())
            if w is not None and not any(mask[i] for i, u in enumerate(urls) if u in tgt):
                lost[s].append(q["qid"])
            order = np.argsort(-np.where(mask, score, -np.inf))[:50]
            ranks[s].append(next((k + 1 for k, i in enumerate(order)
                                  if mask[i] and urls[i] in tgt), None))

    n = len(ki)
    print(f"\n{'filter':<13} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'MRR':>6}  "
          f"{'index kept':>10}  targets filtered out")
    for s, r in ranks.items():
        f = lambda k: sum(1 for x in r if x and x <= k) / n
        print(f"{s:<13} {f(1):6.3f} {f(5):6.3f} {f(10):6.3f} "
              f"{sum(1 / x for x in r if x) / n:6.3f}  {np.mean(kept[s]):10.0%}  "
              f"{len(lost[s])} {' '.join(lost[s])}")
    for s in ("humanitarian", "question"):
        up = sum(1 for a, b in zip(ranks["none"], ranks[s]) if (b or 99) < (a or 99))
        down = sum(1 for a, b in zip(ranks["none"], ranks[s]) if (b or 99) > (a or 99))
        print(f"{s}: target ranked higher on {up}, lower on {down} of {n} questions")


if __name__ == "__main__":
    main()
