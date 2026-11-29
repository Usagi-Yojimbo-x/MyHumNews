#!/usr/bin/env python3
"""
Cross-lingual search over the Burmese corpus: ask in English, get Burmese news.

    .venv/bin/python -m ui.serve

Then open http://127.0.0.1:8770 -- it prints the URL.

WHY THIS EXISTS: the project's premise is reading Myanmar in Burmese for people
who do not read Burmese. An English question is embedded into the same vector
space as Burmese article text by BGE-M3, so retrieval crosses the language
boundary with no translation step anywhere. This page is where that claim is
visible rather than asserted.

WHY A LOCAL SERVER AND NOT A PUBLISHED PAGE (same reasoning as label_web):
the index is 156MB of float32 vectors and every query needs BGE-M3 on MPS to
encode it. Neither travels to a browser. It also keeps the corpus on this
machine -- there is no reason to ship 38,092 news articles to a third party.
Binds 127.0.0.1 only.

SCORING -- the hybrid, not dense alone:

    score = cosine(query, article) + ALPHA * gazetteer_hit

Measured on the 29 known-item questions: dense alone gives Recall@1 0.207,
dense + gazetteer gives 0.276, leave-one-out. The reason the lexical channel
is needed at all is that BGE-M3 aligns *translated* names well (National Unity
Government <-> အမျိုးသားညီညွတ်ရေးအစိုးရ, cosine 0.790) but barely aligns
*transliterated* ones -- place names 0.487, and `Mandalay` scores closer to
`နေပြည်တော်` (Naypyitaw) than to `မန္တလေး`. Every known-item miss hinged on a
transliterated name.

The scoring logic is COPIED from rag/eval/hybrid.py rather than imported, on
purpose: that file is an experiment under active change, and a UI that breaks
when an ablation is being run is worse than a UI with twelve duplicated lines.
rag/index/, rag/gazetteer/ and rag/eval/ are read-only inputs here.

WHY THE GAZETTEER MATCHES A SUFFIXED FORM (ဆောမြို့, never bare ဆော):
Burmese has no word boundaries, so a short name is a substring of common
words. `ဆော` alone occurs 117,574 times in this corpus; `ဆောမြို့` -- Saw
township -- occurs 418. `ကလေး` (Kalay) also means "child"; `ပေါက်` (Pauk) also
means "to burst". Documents are whitespace-stripped before matching because
Burmese spaces words inconsistently, so one entity has several surface forms.

STARTUP COST, PAID ONCE: the gazetteer holds 54 entries, so instead of
scanning 38,092 bodies per query, a 38,092 x 54 boolean hit matrix is built at
load time. A query then ORs a few columns, which is free. This is why the first
run takes a minute and every query after it is fast.
"""

from __future__ import annotations

import argparse
import glob
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import time
import unicodedata
import webbrowser

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from rag import embed  # noqa: E402

WS = re.compile(r"\s+")


def flatten(text: str) -> str:
    """Whitespace-stripped and NFC-normalised, for substring matching.

    Both steps are required and each was measured on this corpus:

      whitespace -- Burmese spaces words inconsistently, so one entity has
      several surface forms (TNLA appears three ways).

      NFC -- 6,991 of the 38,092 indexed articles (18%) are NOT NFC
      normalised. Burmese combining marks can appear in either order and
      render identically, so the same word yields different codepoint
      sequences and a substring test silently misses. Normalising both sides
      moves 34 gazetteer hits on that subset. Small, but it is free, and a
      miss here is invisible rather than noisy.
    """
    return unicodedata.normalize("NFC", WS.sub("", text))
ALPHA = 0.10          # leave-one-out optimum; result is flat from 0.05 to 0.5
SNIPPET = 700         # chars of body shown on a result card
GEN_SNIPPET = 1800    # chars handed to the generator. MUST match what
                      # rag/eval/eval_answers.py measured, or the demo
                      # behaves differently from the published numbers.


def load_examples(path: str, n: int = 6) -> list[dict]:
    """The left pane's example queries, read from the evaluation set.

    These are the actual known-item questions the retrieval numbers were
    measured on, taken in FILE ORDER and not cherry-picked. That matters:
    K01-K06 happen to include K05, which the system misses badly (rank 87).
    A demo built only from the wins would misrepresent the system, and the
    eval set is the honest place to draw from -- it doubles as a window onto
    what was actually measured.
    """
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "known_item":
            out.append({"qid": r["qid"], "question": r["question"]})
        if len(out) >= n:
            break
    return out


HUM: dict[str, dict] = {}
# Trusted labels a search can filter on. `other` is left out: it means "no
# humanitarian content", which nobody searches a humanitarian index for.
FILTER_LABELS = ["context", "shock_event", "displacement", "casualties"]


def load_humanitarian(path: str) -> int:
    """Predicted HumSet labels from classifier/predict_corpus.py, by url.

    Two of the seven labels are deliberately NOT presented as findings.
    `humanitarian_access` rests on 16 gold positives with kappa 0.091 between
    annotators -- no agreed human boundary -- and `information_communication`
    on 6. predict_corpus.py writes them but excludes them from
    `labels_filter`, which is the field a retrieval filter should use. This
    keeps that separation: the trusted set is shown as labels, the other two
    only ever as explicitly low-confidence. Collapsing the two fields into one
    list here would quietly undo the one safeguard that script exists to
    provide.
    """
    HUM.clear()
    if not os.path.exists(path):
        return 0
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        HUM[d["url"]] = {"labels": d.get("labels_filter") or [],
                         "low": d.get("low_confidence") or []}
    return len(HUM)


def humanitarian_labels(url: str) -> dict:
    """Trusted labels and low-confidence ones, kept apart on purpose."""
    return HUM.get(url) or {"labels": [], "low": []}


class Snippets:
    """Snippets read from snippets.jsonl on demand, plus live rows in RAM.

    At 134k articles the 1800-char Burmese snippets cost ~0.5GB as Python
    strings, on a 4GB VM that also holds BGE-M3. A query reads at most 20 of
    them, so a byte offset per row and a pread is all the server needs.
    Immutable: `extended` returns a new object, so a result index handed out
    before an update still points at the same row."""

    def __init__(self, path: str | None = None, offsets=None, extra=()):
        self.path = path
        self.offsets = (offsets if offsets is not None
                        else np.zeros(1, np.int64))
        self.extra = list(extra)
        self.fd = os.open(path, os.O_RDONLY) if path else None

    @classmethod
    def from_file(cls, path: str) -> "Snippets":
        offs, pos = [0], 0
        with open(path, "rb") as f:
            for line in f:
                pos += len(line)
                offs.append(pos)
        return cls(path, np.array(offs, np.int64))

    def __len__(self) -> int:
        return len(self.offsets) - 1 + len(self.extra)

    def __getitem__(self, i: int) -> str:
        n = len(self.offsets) - 1
        if i < 0:
            i += len(self)
        if i >= n:
            return self.extra[i - n]
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return json.loads(os.pread(self.fd, b - a, a).decode("utf-8"))

    def extended(self, more) -> "Snippets":
        s = Snippets.__new__(Snippets)
        s.path, s.offsets, s.fd = self.path, self.offsets, self.fd
        s.extra = self.extra + list(more)
        return s


class Index:
    """Owns the vectors, the per-article display data and the hit matrix."""

    def __init__(self, index_dir: str, gaz_path: str, data_glob: str,
                 snippet_chars: int = SNIPPET, cache_dir: str | None = None):
        t0 = time.time()
        # mmap: the OS page cache holds the 550MB (134k) array and can drop
        # it under pressure; a private copy could only be swapped or killed.
        self.vecs = np.load(os.path.join(index_dir, "vectors.npy"), mmap_mode="r")
        self.meta = [json.loads(l) for l in
                     open(os.path.join(index_dir, "meta.jsonl"), encoding="utf-8")]
        if len(self.meta) != len(self.vecs):
            raise SystemExit(f"index mismatch: {len(self.meta)} meta rows "
                             f"vs {len(self.vecs)} vectors")
        self.manifest = {}
        mf = os.path.join(index_dir, "manifest.json")
        if os.path.exists(mf):
            self.manifest = json.load(open(mf, encoding="utf-8"))
        self.gaz = json.load(open(gaz_path, encoding="utf-8"))
        self.n_indexed = len(self.meta)
        # Stable column order so the hit matrix is reproducible.
        self.places = sorted(self.gaz)
        self.forms = [flatten(self.gaz[p]["match"]) for p in self.places]
        print(f"  index   {len(self.vecs)} articles, dim {self.vecs.shape[1]}")
        print(f"  gazetteer {len(self.places)} verified place names")

        # Rows added by ui/update.py live in their own small arrays. Stacking
        # them onto self.vecs would copy the whole main index (~550MB at 134k)
        # on every update, which a 4GB VM cannot afford.
        self.lock = threading.Lock()
        self.live_vecs = np.zeros((0, self.vecs.shape[1]), np.float32)
        self.live_hits = np.zeros((0, len(self.places)), dtype=bool)

        if cache_dir and self._load_cache(cache_dir, snippet_chars):
            print(f"  loaded in {time.time() - t0:.1f}s (from cache)")
            return
        self._build(data_glob, snippet_chars)
        if cache_dir:
            self._save_cache(cache_dir, snippet_chars)
        print(f"  loaded in {time.time() - t0:.1f}s")

    def add(self, meta: list[dict], vecs, snip: list[str], hits,
            labels: list[dict]) -> None:
        """Append rows from ui/update.py. Append-only, so result indices
        handed out earlier (the /answer endpoint reads snip[i]) stay valid."""
        if not meta:
            return
        with self.lock:
            self.live_vecs = np.vstack([self.live_vecs, vecs.astype(np.float32)])
            self.live_hits = np.vstack([self.live_hits, hits])
            self.snip = (self.snip.extended(snip)
                         if isinstance(self.snip, Snippets)
                         else self.snip + list(snip))
            self.meta = self.meta + list(meta)
            for d in labels:
                HUM[d["url"]] = {"labels": d.get("labels_filter") or [],
                                 "low": d.get("low_confidence") or []}
            if hasattr(self, "f_date"):
                d, o, l = self._facet_rows(list(meta))
                self.f_date = np.concatenate([self.f_date, d])
                self.f_outlet = np.concatenate([self.f_outlet, o])
                self.f_lab = np.concatenate([self.f_lab, l])
            self.n_indexed = len(self.meta)

    # ── filters ─────────────────────────────────────────────────────────
    # One small array per facet, built once, so a filter is a vector mask
    # over 134k rows rather than a Python loop per query. Labels come from
    # `labels_filter` only: humanitarian_access and information_communication
    # are not offered as filters, for the reason load_humanitarian gives.
    def _facet_rows(self, meta: list[dict]):
        date = np.zeros(len(meta), np.int32)
        outlet = np.zeros(len(meta), np.int16)
        lab = np.zeros(len(meta), np.uint8)
        for i, m in enumerate(meta):
            d = (m.get("published_date") or "")[:10].replace("-", "")
            date[i] = int(d) if len(d) == 8 and d.isdigit() else 0
            o = m.get("outlet") or ""
            if o not in self.outlet_id:
                self.outlet_id[o] = len(self.outlet_id)
            outlet[i] = self.outlet_id[o]
            for l in humanitarian_labels(m["url"])["labels"]:
                if l in FILTER_LABELS:
                    lab[i] |= 1 << FILTER_LABELS.index(l)
        return date, outlet, lab

    def build_facets(self) -> None:
        """Call after load_humanitarian, which fills the labels it reads."""
        self.outlet_id: dict[str, int] = {}
        with self.lock:
            self.f_date, self.f_outlet, self.f_lab = self._facet_rows(self.meta)

    def facet_counts(self) -> dict:
        with self.lock:
            date, outlet, lab = self.f_date, self.f_outlet, self.f_lab
        names = {v: k for k, v in self.outlet_id.items()}
        oc = np.bincount(outlet, minlength=len(names))
        ok = date[date > 0]
        return {
            "outlets": [{"id": names[i], "n": int(oc[i])}
                        for i in np.argsort(-oc) if oc[i]],
            "labels": [{"id": l, "n": int(((lab >> b) & 1).sum())}
                       for b, l in enumerate(FILTER_LABELS)],
            "date_min": str(int(ok.min())) if len(ok) else "",
            "date_max": str(int(ok.max())) if len(ok) else "",
        }

    def _mask(self, filters: dict | None, date, outlet, lab):
        """Rows allowed by the filters, or None when nothing is filtered.
        Labels are OR-ed: "casualties or displacement" is the useful
        question; AND over four sparse labels mostly returns nothing."""
        if not filters:
            return None
        mask = np.ones(len(date), bool)
        labs = [l for l in filters.get("labels") or [] if l in FILTER_LABELS]
        if labs:
            bits = sum(1 << FILTER_LABELS.index(l) for l in labs)
            mask &= (lab & bits) > 0
        outs = [self.outlet_id[o] for o in filters.get("outlets") or []
                if o in self.outlet_id]
        if outs:
            mask &= np.isin(outlet, outs)
        for key, op in (("date_from", np.greater_equal), ("date_to", np.less_equal)):
            v = str(filters.get(key) or "").replace("-", "")[:8]
            if len(v) == 8 and v.isdigit():
                mask &= op(date, int(v))
        return None if mask.all() else mask

    def newest(self) -> str:
        """Newest published date in the index, so the page can say how
        current it is."""
        with self.lock:
            meta = self.meta
        return max(((m.get("published_date") or "")[:10] for m in meta),
                   default="")

    def load_live(self, live_dir: str) -> int:
        from ui.update import LiveStore
        meta, vecs, snip, hits, labels = LiveStore(live_dir).load()
        if meta and hits is not None and hits.shape[1] != len(self.places):
            # The gazetteer changed since these rows were added; recompute
            # would need their bodies, so give them no place hits instead.
            hits = np.zeros((len(meta), len(self.places)), dtype=bool)
        self.add(meta, vecs, snip, hits, labels)
        return len(meta)

    # The cache exists so the server can run on a host WITHOUT the 1.5GB
    # corpus: snippets plus hit matrix are all the corpus pass produces. Its
    # key is everything the pass depends on -- the indexed urls, the match
    # forms and the snippet length -- so a changed gazetteer or a rebuilt
    # index rebuilds the cache instead of silently serving a stale one.
    def _cache_key(self, snippet_chars: int) -> dict:
        return {"urls": len(self.meta),
                "first_url": self.meta[0]["url"], "last_url": self.meta[-1]["url"],
                "forms": self.forms, "snippet_chars": snippet_chars}

    def _load_cache(self, cache_dir: str, snippet_chars: int) -> bool:
        kf = os.path.join(cache_dir, "key.json")
        if not os.path.exists(kf):
            return False
        if json.load(open(kf, encoding="utf-8")) != self._cache_key(snippet_chars):
            print("  cache   stale -- rebuilding from the corpus")
            return False
        self.hits = np.load(os.path.join(cache_dir, "hits.npy"))
        self.snip = Snippets.from_file(os.path.join(cache_dir, "snippets.jsonl"))
        if len(self.snip) != len(self.meta):
            print("  cache   snippet count mismatch -- rebuilding")
            return False
        print(f"  hit matrix {self.hits.shape} -- "
              f"{int(self.hits.sum())} (article, place) pairs")
        return True

    def _save_cache(self, cache_dir: str, snippet_chars: int) -> None:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(os.path.join(cache_dir, "hits.npy"), self.hits)
        with open(os.path.join(cache_dir, "snippets.jsonl"), "w",
                  encoding="utf-8") as f:
            for s in self.snip:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        json.dump(self._cache_key(snippet_chars),
                  open(os.path.join(cache_dir, "key.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        print(f"  cache   written to {cache_dir}")

    def _build(self, data_glob: str, snippet_chars: int) -> None:
        row = {m["url"]: i for i, m in enumerate(self.meta)}
        self.snip: list[str] = [""] * len(self.meta)
        self.hits = np.zeros((len(self.meta), len(self.places)), dtype=bool)

        # One pass over the corpus: build the hit matrix, keep a snippet, and
        # drop the full body. Keeping 38,092 whole articles in RAM to re-scan
        # them on every query would cost ~100MB for no benefit. The answer
        # evaluation passes a larger snippet_chars, because a generator needs
        # more of the article than a search result card does.
        seen = 0
        for f in sorted(glob.glob(data_glob)):
            for line in open(f, encoding="utf-8"):
                d = json.loads(line)
                i = row.get(d["url"])
                if i is None:
                    continue
                seen += 1
                title = d.get("title") or ""
                body = d.get("body") or ""
                self.snip[i] = body[:snippet_chars]
                flat = flatten(title + body)
                for c, form in enumerate(self.forms):
                    if form in flat:
                        self.hits[i, c] = True
        print(f"  bodies  matched {seen}/{len(self.meta)} indexed articles")
        print(f"  hit matrix {self.hits.shape} -- "
              f"{int(self.hits.sum())} (article, place) pairs")

    def matched_places(self, question: str) -> list[int]:
        """Gazetteer entries named in the query, as hit-matrix columns.

        Word-boundary match on the English side: a bare substring test would
        fire `Mon` inside "Monday" and `Saw` inside "sawmill".
        """
        out = []
        for c, en in enumerate(self.places):
            if re.search(rf"\b{re.escape(en)}\b", question, re.I):
                out.append(c)
        return out

    def search(self, question: str, k: int = 20, alpha: float = ALPHA,
               filters: dict | None = None) -> dict:
        qvec = embed.encode([question], max_len=64, batch=1)[0]
        with self.lock:                # one consistent view across an update
            live_vecs, live_hits = self.live_vecs, self.live_hits
            meta, snip = self.meta, self.snip
            facets = ((self.f_date, self.f_outlet, self.f_lab)
                      if hasattr(self, "f_date") else None)
        dense = self.vecs @ qvec                       # cosine: both L2-normed
        if len(live_vecs):
            dense = np.concatenate([dense, live_vecs @ qvec])
        cols = self.matched_places(question)
        if cols:
            lex = self.hits[:, cols].any(axis=1)
            if len(live_hits):
                lex = np.concatenate([lex, live_hits[:, cols].any(axis=1)])
        else:
            lex = np.zeros(len(dense), dtype=bool)
        score = dense + alpha * lex
        mask = self._mask(filters, *facets) if facets else None
        n_match = len(score) if mask is None else int(mask.sum())
        if mask is not None:
            # Filter BEFORE ranking, so k results come back whenever k rows
            # qualify, not whatever survives of an unfiltered top k.
            score = np.where(mask, score, -np.inf)

        order = np.argsort(-score)[:min(k, n_match)]
        results = []
        for rank, i in enumerate(order, 1):
            m = meta[i]
            results.append({
                "rank": rank,
                "score": round(float(score[i]), 4),
                "dense": round(float(dense[i]), 4),
                "bonus": round(alpha * float(lex[i]), 4),
                "lexical": bool(lex[i]),
                "url": m["url"],
                "title": m.get("title") or "",
                "outlet": m.get("outlet") or "",
                "published": (m.get("published_date") or "")[:10],
                "category": m.get("category") or "",
                "i": int(i),
                "snippet": snip[i][:SNIPPET],
                "humanitarian": humanitarian_labels(m["url"]),
            })
        return {
            "question": question,
            "alpha": alpha,
            "n_indexed": len(meta),
            "n_match": n_match,
            "filters": filters or {},
            "matched": [{"english": self.places[c],
                         "burmese": self.gaz[self.places[c]]["burmese"],
                         "match_form": self.gaz[self.places[c]]["match"],
                         "n_docs": int(self.hits[:, c].sum()
                                       + live_hits[:, c].sum())} for c in cols],
            "n_lexical": int(lex.sum()),
            "results": results,
        }


def make_handler(index: Index, page_path: str, upd: "Updater | None" = None):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj) -> None:
            self._send(200, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                # Read per request so editing the HTML needs no restart --
                # reloading the vector index to change a colour would be absurd.
                body = open(page_path, encoding="utf-8").read().encode("utf-8")
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/meta":
                # The manifest records the local build path ("data-vm") and
                # the build machine's device. Neither belongs in a browser
                # payload -- the page says "5 Myanmar news outlets" instead.
                pub = {k: v for k, v in index.manifest.items()
                       if k not in ("data", "device")}
                self._json({
                    "n_indexed": index.n_indexed,
                    "manifest": pub,
                    "n_places": len(index.places),
                    "places": index.places,
                    "alpha": ALPHA,
                    "examples": index.examples,
                    "newest": index.newest(),
                    "can_update": upd is not None,
                    "facets": index.facet_counts(),
                })
            elif path == "/update":
                if upd is None:
                    self._json({"enabled": False})
                else:
                    with upd.lock:
                        self._json({"enabled": True, **upd.state,
                                    "log": upd.state["log"][-30:]})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._send(400, b"bad json", "text/plain")
                return
            if self.path == "/answer":
                # Generation is optional: the demo must still search when no
                # GEMINI_API_KEY is set, so this endpoint fails soft rather
                # than taking the server down at import time.
                q = (payload.get("q") or "").strip()
                if not q:
                    self._send(400, b"empty query", "text/plain")
                    return
                k = min(int(payload.get("k") or 8), 20)
                t0 = time.time()
                hit = index.search(q, k=k, alpha=ALPHA,
                                   filters=payload.get("filters"))
                # index.snip holds GEN_SNIPPET chars; r["snippet"] is the
                # shortened display copy, so read the full one by row index.
                passages = [{"title": r["title"], "text": index.snip[r["i"]],
                             "url": r["url"], "outlet": r["outlet"],
                             "published": r["published"]}
                            for r in hit["results"]]
                try:
                    from rag.generate import answer as _answer
                    a = _answer(q, passages)
                except SystemExit as e:          # no API key configured
                    self._json({"error": str(e), "results": hit["results"]})
                    return
                except Exception as e:
                    self._json({"error": "%s: %s" % (type(e).__name__, e),
                                "results": hit["results"]})
                    return
                a["results"] = hit["results"]
                a["took_ms"] = int(1000 * (time.time() - t0))
                self._json(a)
            elif self.path == "/search":
                q = (payload.get("q") or "").strip()
                if not q:
                    self._send(400, b"empty query", "text/plain")
                    return
                k = min(int(payload.get("k") or 20), 50)
                try:
                    alpha = float(payload.get("alpha", ALPHA))
                except (TypeError, ValueError):
                    alpha = ALPHA
                t0 = time.time()
                out = index.search(q, k=k, alpha=alpha,
                                   filters=payload.get("filters"))
                out["took_ms"] = int(1000 * (time.time() - t0))
                self._json(out)
            elif self.path == "/update":
                if upd is None:
                    self._send(404, b"updates disabled", "text/plain")
                    return
                started = upd.start(index)
                self._json({**upd.state, "accepted": started,
                            "log": upd.state["log"][-30:]})
            else:
                self._send(404, b"not found", "text/plain")

    return H


class Updater:
    """One 'fetch latest news' job at a time, run in a background thread so
    the page stays usable and polls GET /update for progress. A crawl takes
    minutes (2s politeness delay per article), far past any request timeout."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.state = {"running": False, "log": [], "started": None,
                      "finished": None, "added": 0, "error": None}

    def _log(self, msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        print("  update  " + msg, flush=True)
        with self.lock:
            self.state["log"].append(line)

    def start(self, index: "Index") -> bool:
        with self.lock:
            if self.state["running"]:
                return False
            self.state.update(running=True, log=[], added=0, error=None,
                              started=time.strftime("%Y-%m-%d %H:%M:%S"),
                              finished=None)
        threading.Thread(target=self._run, args=(index,), daemon=True).start()
        return True

    def _run(self, index: "Index") -> None:
        from ui import update
        try:
            with index.lock:
                meta = index.meta
            since = update.default_since(meta)
            r = update.run_update({m["url"] for m in meta}, index.forms, since,
                                  self.cfg["sites"], self.cfg["model"],
                                  self.cfg["live"], GEN_SNIPPET,
                                  self.cfg["crawl_root"], log=self._log)
            index.add(r["meta"], r["vecs"], r["snip"], r["hits"], r["labels"])
            with self.lock:
                self.state["added"] = r["added"]
        except Exception as e:  # noqa: BLE001 - report it on the page
            self._log(f"failed: {type(e).__name__}: {e}")
            with self.lock:
                self.state["error"] = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default=os.path.join(ROOT, "rag", "index"))
    p.add_argument("--gazetteer",
                   default=os.path.join(ROOT, "rag", "gazetteer", "places.json"))
    p.add_argument("--data", default=os.path.join(ROOT, "data-vm",
                                                  "*", "parsed", "articles.jsonl"),
                   help="must be the corpus the index was built from")
    p.add_argument("--cache", default=os.path.join(ROOT, "rag", "serve_cache"),
                   help="snippets + hit matrix; lets a host without the corpus "
                        "serve. Pass '' to disable.")
    p.add_argument("--page", default=os.path.join(HERE, "search.html"))
    p.add_argument("--questions",
                   default=os.path.join(ROOT, "rag", "eval", "questions.jsonl"),
                   help="eval set the left-pane examples are drawn from")
    p.add_argument("--humanitarian",
                   default=os.path.join(ROOT, "classifier", "data",
                                        "corpus_labels.jsonl"),
                   help="output of classifier.predict_corpus")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--live", default=os.path.join(ROOT, "rag", "index_live"),
                   help="rows added by ui/update.py, loaded on top of --index")
    p.add_argument("--model", default=os.path.join(
        ROOT, "classifier", "data", "humset_model.joblib"),
        help="saved HumSet model; the update button is off without it")
    p.add_argument("--crawl-root", default=os.path.join(ROOT, "data-live"))
    p.add_argument("--update-sites", nargs="+",
                   default=["dvb", "rfa", "myanmarnow", "bbc", "irrawaddy"],
                   help="outlets the update button crawls (drop irrawaddy on "
                        "the VM: it blocks that host)")
    a = p.parse_args()

    for path, hint in ((os.path.join(a.index, "vectors.npy"),
                        "build it: .venv/bin/python -m rag.build_index"),
                       (a.gazetteer, "rag/gazetteer/places.json is missing"),
                       (a.page, "ui/search.html is missing from the repo")):
        if not os.path.exists(path):
            print(f"missing {path}\n  -> {hint}", file=sys.stderr)
            return 1

    print("loading -- BGE-M3 and the vector index, so this takes a minute")
    index = Index(a.index, a.gazetteer, a.data, snippet_chars=GEN_SNIPPET,
                  cache_dir=a.cache or None)
    index.examples = load_examples(a.questions)
    n_hum = load_humanitarian(a.humanitarian)
    print(f"  humset  {n_hum} articles with predicted labels"
          if n_hum else
          f"  humset  no predictions at {a.humanitarian} -- cards will say so")
    print(f"  examples  {len(index.examples)} known-item questions "
          f"({', '.join(e['qid'] for e in index.examples)})")
    index.build_facets()
    # After load_humanitarian, which clears HUM: live rows carry their own
    # labels and add them to it.
    n_live = index.load_live(a.live)
    print(f"  live    {n_live} articles added by updates ({a.live})")
    upd = None
    if os.path.exists(a.model):
        upd = Updater({"sites": a.update_sites, "model": a.model,
                       "live": a.live, "crawl_root": a.crawl_root})
        print(f"  update  button on: {', '.join(a.update_sites)}")
    else:
        print(f"  update  button off -- no model at {a.model}")
    embed.load()                     # once, at startup, never per request

    class S(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    url = f"http://{a.host}:{a.port}"
    with S((a.host, a.port), make_handler(index, a.page, upd)) as httpd:
        cov = index.manifest.get("data", "?")
        print(f"\n  corpus {cov} -- {len(index.meta)} articles, "
              f"{index.manifest.get('min_chars', '?')}+ chars")
        print(f"  ask in English; the articles are Burmese and are NOT translated")
        print(f"\n  open {url}")
        print("  Ctrl-C to stop\n")
        if not a.no_open:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n  stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
