#!/usr/bin/env python3
"""CheckEval human check of the filtered draft -> frozen checklist.json.

    .venv/bin/python rag/eval/checkeval/freeze_checklist.py

The edits below are the human review of checklist_draft.json (Zwe, 2026-12-04),
kept as code so the frozen list can be traced back to the LLM draft.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The alignment filter let this through, but "yes" means a worse answer. Reworded.
FLIP = {
    "Are there any instances where the cited passage contradicts the claim it is supposed to support?":
        "Is every claim free of contradiction by the passage it cites?",
}
# Repeat a question that sits in another sub-dimension (the filter only
# compared within the same pass, so it missed these).
DROP = {
    "Are all events involving named entities in the answer consistent with the events described in the passages?",
    "Are the specific details of the events (e.g., locations, numbers, outcomes) consistent with the passages?",
    "Does the answer refrain from introducing new information or interpretations not present in the passages?",
}
# Yes/no only, as in CheckEval; this rule covers checks with nothing to check.
RULE = ("Answer every question yes or no. If the answer contains nothing of that kind "
        "(e.g. no percentages), answer yes.")

draft = json.load(open(HERE / "checklist_draft.json"))
seed = json.load(open(HERE / "seed_questions.json"))["dimensions"]
out = {"rule": RULE, "dimensions": {}}
for dim, qs in draft.items():
    kept, prefix = [], dim[0].upper()
    for q in qs:
        if q["q"] in DROP:
            continue
        edited = q["q"] in FLIP
        kept.append({"id": f"{prefix}{len(kept) + 1:02d}", "sub": q["sub"], "src": q["src"],
                     "q": FLIP.get(q["q"], q["q"]), **({"edited": True} if edited else {})})
    out["dimensions"][dim] = {"definition": seed[dim]["definition"], "questions": kept}
    print(f"{dim}: {len(qs)} draft -> {len(kept)} frozen")
assert all(q in {x["q"] for d in draft.values() for x in d} for q in FLIP | dict.fromkeys(DROP))
json.dump(out, open(HERE / "checklist.json", "w"), indent=1, ensure_ascii=False)
