#!/usr/bin/env python3
"""
Fetch the latest news and add it to the search index.

    # from the command line; the server picks the result up on its next start
    .venv/bin/python -m ui.update                       # since newest indexed date - 2 days
    .venv/bin/python -m ui.update --since 2026-11-25 --sites dvb rfa

    # from the page: the "Fetch latest news" button calls POST /update on
    # ui/serve.py, which runs the same run_update() inside the server and adds
    # the new rows to the live index without a restart.

One update = crawl -> HumSet labels -> BGE-M3 vectors -> append.

WHY A SEPARATE LIVE STORE (rag/index_live/) and not appending to the main
index: the main index is 134k x 1024 vectors (~550MB as float32), and
rewriting it to add thirty articles is absurd. It is also the index the
retrieval numbers were measured on, so it stays a fixed artefact. The live
store is small, rewritten whole on every update, and loaded on top of the
main index at server start.

WHY A FRESH CRAWL FOLDER PER RUN: the crawler persists discovery state ("DVB
category X exhausted at page 40") so a backfill can resume. For an update
that state is wrong -- a second update in the same folder would skip every
category and find nothing. Each run gets data-live/<timestamp>/<site>/, and
URLs already indexed are dropped before any article is fetched.

PER-SITE DISCOVERY: every adapter's discover() stops at --start except BBC's,
whose main source is a 16k-URL Wayback index with no date order (measured
2026-11-29: a 2-day update queued 16,061 URLs). For updates BBC uses only its
topic pages, newest first, one page each.

IRRAWADDY is in the default list but is blocked from the Azure VM (see
memory note in AGENTS.md); pass --sites without it there.

LABELS come from the model saved by
`classifier.predict_corpus --save-model classifier/data/humset_model.joblib`,
so this host needs no gold text. Same thresholds, same `labels_filter` /
`low_confidence` split as the full-corpus run (300/300 identical on a check).
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from datetime import date, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from crawler import core  # noqa: E402

DEFAULT_SITES = ["dvb", "rfa", "myanmarnow", "bbc", "irrawaddy"]
MIN_CHARS = 200          # matches build_index and predict_corpus
MAX_LEN = 512            # matches rag/index_full/manifest.json
LIVE_FILES = ("meta.jsonl", "vectors.npy", "snippets.jsonl", "hits.npy",
              "labels.jsonl")


# ------------------------------------------------------------------ crawl

def _discover(site, ctx):
    if site.name == "bbc":
        bbc = importlib.import_module("crawler.sites.bbc")
        return bbc._from_topics(ctx)
    return site.discover(ctx)


def crawl_site(slug: str, start: str, known: set[str], out_root: str,
               log) -> list[dict]:
    """New articles from one outlet published on or after `start`."""
    site = importlib.import_module(f"crawler.sites.{slug}")
    paths = core.setup_paths(os.path.join(out_root, slug))
    conn = core.open_db(paths["db"])
    fetcher_cls = (core.CurlFetcher
                   if getattr(site, "transport", "requests") == "curl"
                   else core.Fetcher)
    # max_pages=1 only bites for BBC topics; the other adapters stop at
    # `start` on their own.
    ctx = core.Context(conn, fetcher_cls(site.delay, core.MAX_ATTEMPTS),
                       start, None, 1 if slug == "bbc" else 0)
    queued = 0
    for url in _discover(site, ctx):
        if url in known:
            continue
        queued += conn.execute(
            "INSERT OR IGNORE INTO urls(url, status, updated_at) "
            "VALUES (?, 'pending', ?)", (url, core.now_iso())).rowcount
    conn.commit()
    log(f"{slug}: {queued} new URL(s) to fetch")
    if queued:
        done, failed, skipped = core.run_fetch(site, ctx, paths)
        log(f"{slug}: fetched {done}, failed {failed}, outside range {skipped}")
    rows = []
    if os.path.exists(paths["jsonl"]):
        for line in open(paths["jsonl"], encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if (r.get("url") not in known
                        and len((r.get("body") or "").strip()) >= MIN_CHARS):
                    rows.append(r)
    return rows


# ------------------------------------------------------------------ label

def load_model(path: str):
    import joblib
    return joblib.load(path)


def label_rows(rows: list[dict], model) -> list[dict]:
    from classifier import humset
    from classifier.train_humset import repair
    texts = [(r.get("title") or "") + "\n" + (r.get("body") or "") for r in rows]
    B = model["vec"].transform(texts)
    low = set(model["low"])
    out = []
    margins = {lab: (m.decision_function(B) if m is not None
                     else np.full(len(rows), -9.9))
               for lab, m in model["models"].items()}
    for i, r in enumerate(rows):
        sc = {lab: float(margins[lab][i]) for lab in humset.LABELS}
        raw = {lab for lab in humset.LABELS if sc[lab] >= model["thr"][lab]}
        labs = repair(sc, raw)
        out.append({
            "url": r["url"], "outlet": r.get("outlet"),
            "published_date": (r.get("published_date") or "")[:10],
            "labels": sorted(labs),
            "labels_filter": sorted(l for l in labs if l not in low),
            "low_confidence": sorted(l for l in labs if l in low),
            "scores": {k: round(v, 4) for k, v in sc.items()},
        })
    return out


# ------------------------------------------------------------------ embed

def embed_rows(rows: list[dict]) -> np.ndarray:
    from rag import embed
    texts = [(r.get("title") or "") + "\n" + (r.get("body") or "") for r in rows]
    return embed.encode(texts, max_len=MAX_LEN, batch=8).astype(np.float32)


# ------------------------------------------------------------------ store

class LiveStore:
    """rag/index_live/: everything added by updates, loaded on top of the
    main index. Rewritten whole each time; it stays small."""

    def __init__(self, path: str):
        self.path = path

    def load(self):
        p = self.path
        if not os.path.exists(os.path.join(p, "meta.jsonl")):
            return [], np.zeros((0, 1024), np.float32), [], None, []
        meta = [json.loads(l) for l in open(os.path.join(p, "meta.jsonl"),
                                            encoding="utf-8") if l.strip()]
        vecs = np.load(os.path.join(p, "vectors.npy"))
        snip = [json.loads(l) for l in open(os.path.join(p, "snippets.jsonl"),
                                            encoding="utf-8") if l.strip()]
        hits = np.load(os.path.join(p, "hits.npy"))
        labels = [json.loads(l) for l in open(os.path.join(p, "labels.jsonl"),
                                              encoding="utf-8") if l.strip()]
        if not (len(meta) == len(vecs) == len(snip) == len(hits)):
            raise SystemExit(f"{p}: live store rows disagree: meta {len(meta)} "
                             f"vecs {len(vecs)} snip {len(snip)} hits {len(hits)}")
        return meta, vecs, snip, hits, labels

    def append(self, meta, vecs, snip, hits, labels) -> None:
        old_m, old_v, old_s, old_h, old_l = self.load()
        os.makedirs(self.path, exist_ok=True)
        M = old_m + meta
        V = np.vstack([old_v, vecs]) if len(old_v) else vecs
        S = old_s + snip
        H = np.vstack([old_h, hits]) if old_h is not None and len(old_h) else hits
        L = old_l + labels
        # Write to temp names, then rename, so a crash mid-write never leaves
        # a store whose files disagree on row count.
        tmp = {f: os.path.join(self.path, f + ".tmp") for f in LIVE_FILES}
        for name, rows in (("meta.jsonl", M), ("snippets.jsonl", S),
                           ("labels.jsonl", L)):
            with open(tmp[name], "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(tmp["vectors.npy"], "wb") as f:
            np.save(f, V)
        with open(tmp["hits.npy"], "wb") as f:
            np.save(f, H)
        for name in LIVE_FILES:
            os.replace(tmp[name], os.path.join(self.path, name))


# ------------------------------------------------------------------ driver

def hit_rows(rows: list[dict], forms: list[str]) -> np.ndarray:
    from ui.serve import flatten
    H = np.zeros((len(rows), len(forms)), dtype=bool)
    for i, r in enumerate(rows):
        flat = flatten((r.get("title") or "") + (r.get("body") or ""))
        for c, form in enumerate(forms):
            if form in flat:
                H[i, c] = True
    return H


def default_since(meta: list[dict], days_back: int = 2) -> str:
    newest = max((m.get("published_date") or "")[:10] for m in meta)
    return (date.fromisoformat(newest) - timedelta(days=days_back)).isoformat()


def run_update(known: set[str], forms: list[str], since: str, sites: list[str],
               model_path: str, live_dir: str, snippet_chars: int,
               crawl_root: str, log=print) -> dict:
    """Crawl, label, embed and store. Returns what was added so a running
    server can append the same rows in memory."""
    t0 = time.time()
    out_root = os.path.join(crawl_root, time.strftime("%Y%m%d-%H%M%S"))
    if not core.LOG.handlers:
        os.makedirs(out_root, exist_ok=True)
        core.setup_logging(os.path.join(out_root, "crawl.log"), quiet=True)
    log(f"crawling {', '.join(sites)} for articles since {since}")
    rows, seen = [], set(known)
    for slug in sites:
        try:
            got = crawl_site(slug, since, seen, out_root, log)
        except Exception as e:  # noqa: BLE001 - one outlet down must not stop the rest
            log(f"{slug}: failed ({type(e).__name__}: {e})")
            continue
        for r in got:
            if r["url"] not in seen:
                seen.add(r["url"])
                rows.append(r)
    if not rows:
        log("no new articles")
        return {"added": 0, "meta": [], "vecs": None, "snip": [], "hits": None,
                "labels": [], "seconds": round(time.time() - t0)}

    log(f"labelling {len(rows)} new article(s) with HumSet")
    labels = label_rows(rows, load_model(model_path))
    log(f"embedding {len(rows)} article(s) with BGE-M3")
    vecs = embed_rows(rows)
    meta = [{"url": r["url"], "outlet": r.get("outlet"), "title": r.get("title"),
             "published_date": r.get("published_date"),
             "n_chars": len(r.get("body") or "")} for r in rows]
    snip = [(r.get("body") or "")[:snippet_chars] for r in rows]
    hits = hit_rows(rows, forms)
    LiveStore(live_dir).append(meta, vecs, snip, hits, labels)
    log(f"added {len(rows)} article(s) in {time.time() - t0:.0f}s")
    return {"added": len(rows), "meta": meta, "vecs": vecs, "snip": snip,
            "hits": hits, "labels": labels, "seconds": round(time.time() - t0)}


def main() -> int:
    from ui.serve import GEN_SNIPPET, flatten
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=os.path.join(ROOT, "rag", "index_full"))
    ap.add_argument("--live", default=os.path.join(ROOT, "rag", "index_live"))
    ap.add_argument("--gazetteer",
                    default=os.path.join(ROOT, "rag", "gazetteer", "places.json"))
    ap.add_argument("--model", default=os.path.join(
        ROOT, "classifier", "data", "humset_model.joblib"))
    ap.add_argument("--crawl-root", default=os.path.join(ROOT, "data-live"))
    ap.add_argument("--since", default=None,
                    help="YYYY-MM-DD; default newest indexed date minus 2 days")
    ap.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    a = ap.parse_args()

    meta = [json.loads(l) for l in open(os.path.join(a.index, "meta.jsonl"),
                                        encoding="utf-8") if l.strip()]
    live_meta = LiveStore(a.live).load()[0]
    known = {m["url"] for m in meta + live_meta}
    since = a.since or default_since(meta + live_meta)
    gaz = json.load(open(a.gazetteer, encoding="utf-8"))
    forms = [flatten(gaz[p]["match"]) for p in sorted(gaz)]
    r = run_update(known, forms, since, a.sites, a.model, a.live, GEN_SNIPPET,
                   a.crawl_root)
    print(f"done: {r['added']} added")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
