#!/usr/bin/env python3
"""How much of the corpus is Zawgyi-encoded? (proposal ablation 2)

    .venv/bin/python dataset/zawgyi_check.py [dataset/myhumnews.jsonl]

The proposal planned a Zawgyi on/off ablation. It only makes sense if the
corpus contains Zawgyi, so this counts it first. Two signs, both impossible
in well-formed Unicode Burmese:
  - the vowel ေ (U+1031) stored before its consonant, i.e. after a space
  - Zawgyi's glyph-variant code points U+1060-U+1097 (Unicode uses these
    only for minority-language letters, not in Burmese news)
An article is flagged when these make up >0.5% of its Burmese characters.
2026-12-02: 4 of 134,341 articles flagged (all DVB, 2021-2023, Zawgyi
fragments inside otherwise-Unicode text), so there was nothing to ablate.
"""
import collections
import json
import re
import sys

PRE_E = re.compile(r"(?:^|[\s၊။])ေ")
ZG = re.compile(r"[ၠ-႗]")

path = sys.argv[1] if len(sys.argv) > 1 else "dataset/myhumnews.jsonl"
n, flagged = 0, []
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    t = (r.get("title") or "") + "\n" + (r.get("body") or "")
    my = sum("က" <= c <= "႟" for c in t)
    if my < 100:
        continue
    n += 1
    if len(PRE_E.findall(t)) + len(ZG.findall(t)) > 0.005 * my:
        flagged.append(r)
print(f"{len(flagged)} of {n} articles look Zawgyi-encoded")
print(collections.Counter((r["outlet"], (r.get("published_date") or "")[:4]) for r in flagged))
for r in flagged:
    print("  ", r["url"])
