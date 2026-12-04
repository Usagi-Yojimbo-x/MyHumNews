# ui/ — cross-lingual search over the Burmese corpus

Ask a question in English, get ranked Burmese news articles. No translation
anywhere. This is where the project's premise — *reading Myanmar in Burmese
for people who don't read Burmese* — is visible rather than asserted.

## Run

```
.venv/bin/python -m ui.serve
```

Opens <http://127.0.0.1:8770>. The query and filters live in the URL
(`?q=...&labels=displacement&outlets=rfa_burmese&date=m`), so a search is a
shareable link. Binds 127.0.0.1 only. The deployed server runs on the full
index:

```
.venv/bin/python -m ui.serve --index rag/index_full --cache rag/serve_cache_full \
    --data dataset/myhumnews.jsonl \
    --humanitarian classifier/data/corpus_labels_full.jsonl \
    --update-sites dvb rfa myanmarnow bbc
```

```
--port 8770          --host 127.0.0.1      --no-open
--index rag/index    --gazetteer rag/gazetteer/places.json
--data 'data-vm/*/parsed/articles.jsonl'   --page ui/search.html
--cache rag/serve_cache                    --questions rag/eval/questions.jsonl
--humanitarian classifier/data/corpus_labels.jsonl
--live rag/index_live    --model classifier/data/humset_model.joblib
--crawl-root data-live   --update-sites dvb rfa myanmarnow bbc irrawaddy
```

`--data` must be the corpus the index was built from, or bodies won't match
the vectors. It is only read once, to build `--cache` (snippets + place hit
matrix); after that the server runs without the corpus, which is how the VM
runs it.

## The page

- **Landing:** one search box and the first six known-item questions from
  the eval set.
- **Results:** the English answer on top, then 20 ranked Burmese articles
  (outlet, date, title linking to the original, snippet, labels). Results the
  answer cited are tagged `cited [n]`. A side panel shows which place names
  matched and what the index contains.
- **Filters:** the 4 trusted HumSet labels (OR-ed), outlet, and date range.
  They are applied as a mask *before* ranking, so 20 results come back
  whenever 20 articles qualify, and `/answer` uses the same filters.
  `humanitarian_access` and `information_communication` are shown dashed on
  results but are not offered as filters (16 and 6 gold examples).
- **Fetch latest news:** runs `ui/update.py` in a background thread: crawl
  each outlet for articles newer than the index, label them with the saved
  classifier, embed them with BGE-M3, append them to `rag/index_live/`. Live
  rows sit in their own arrays, so an update never copies the main index.
  Irrawaddy blocks the VM, so the VM leaves it out.

## What the numbers mean

```
score = cosine(english_question, burmese_article) + α × gazetteer_hit     α = 0.10
```

- **cosine** — BGE-M3 dense similarity. The English question and the Burmese
  article land in one shared vector space, so this is the cross-lingual step.
- **bonus** — a flat `+α` for articles containing a Burmese place name your
  question named in English. Shown separately per result, so you can see which
  channel earned the rank.

α = 0.10 is the leave-one-out optimum from the 29 known-item questions; the
result is flat from 0.05 to 0.5, so it isn't a knife-edge setting.

Measured effect of the lexical channel (see `rag/eval/RETRIEVAL_RESULTS.md`):

| | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| dense only | 0.207 | 0.517 | 0.309 |
| dense + gazetteer | 0.276 | 0.586 | 0.389 |

### Why a lexical channel is needed at all

BGE-M3 aligns **translated** names well but **transliterated** ones badly:

```
National Unity Government ↔ အမျိုးသားညီညွတ်ရေးအစိုးရ    0.790   (a translation)
Min Aung Hlaing           ↔ မင်းအောင်လှိုင်              0.468   (a transliteration)
Mandalay                  ↔ မန္တလေး                      0.403
Mandalay                  ↔ နေပြည်တော် (Naypyitaw)       0.440   ← wrong one wins
```

Place names are transliterated, so the dense score can't tell Ramree from
Myingyan. Every known-item miss hinged on one.

## Honest limits, built into the page

- **The deployed index is the full corpus** (133,929 articles, Feb 2021
  onward) plus whatever the update button has added. The retrieval numbers
  above are from the 38k index; on 134k the same 29 questions give R@1 0.172
  and R@10 0.517 with the gazetteer, because more articles compete for each
  target.
- **Nothing is translated**, by design and because there is no budget for a
  paid API. A non-Burmese reader cannot read the retrieved bodies, so the
  page leans on the language-neutral signals: date, outlet, publisher
  category, the matched place names in English, and the two scores.
- **Humanitarian labels are model predictions** from
  `classifier/predict_corpus.py`, not human labels. The two thin labels are
  shown dashed with a `?` and kept out of the filters.
- **A query with no gazetteer place name** is reported as such; the page does
  not imply a lexical match happened.

## Implementation notes

**Scoring is copied from `rag/eval/hybrid.py`, not imported.** That file is an
experiment under active change; a UI that breaks mid-ablation is worse than
twelve duplicated lines. `rag/index/`, `rag/gazetteer/` and `rag/eval/` are
read-only inputs here.

**Match forms carry an administrative suffix** (`ဆောမြို့`, never bare `ဆော`).
Burmese has no word boundaries, so short names are substrings of common words:

```
ဆော    alone 117,574 hits   →   ဆောမြို့   418    (Saw township)
ကလေး   alone  18,086        →   ကလေးမြို့ 1,059   (ကလေး also = "child")
ပေါက်  alone  15,915        →   ပေါက်မြို့  924   (ပေါက် also = "to burst")
```

**Text is NFC-normalised before matching.** 6,991 of the 38,092 indexed
articles (18%) are not NFC-normalised — Burmese combining marks can appear in
either order and render identically, so the same word yields different
codepoint sequences and a substring test silently misses. Normalising both
sides recovers 34 gazetteer hits. Note this applies equally to
`rag/eval/hybrid.py`, which does not currently normalise.

**The gazetteer hit matrix is precomputed** (54 entries × 133,929 articles as
a boolean array, cached in `--cache`). A query then ORs a few columns instead
of scanning every body.

**Memory on the 4 GB VM.** The vectors (550 MB at 134k) are memory-mapped,
and the 1,800-char snippets are read from `snippets.jsonl` by byte offset when
a result needs one, instead of ~0.5 GB of Python strings. The server sits at
about 2.3 GB, most of it BGE-M3.

**The example queries come from `rag/eval/questions.jsonl`**, in
file order, not cherry-picked. K01–K06 includes K05, which the system misses
badly (rank 87). A demo built only from the wins would misrepresent it, and
drawing from the eval set makes the panel a window onto what was actually
measured.

**Design**: the Teal Glass brand (same as the README charts): frosted glass cards
on a mint-and-lilac wash, teal (`#0d9488`) as the one brand colour, Plus Jakarta Sans
for text and JetBrains Mono for numbers. Laid out like a search engine: one box on
the landing page, then results under a sticky search bar. The generated answer is
marked with the brand's spark, its citations are teal pills. Light and dark themes both use the brand's
tokens; the page follows the system setting until the reader picks one with the
top-right toggle (saved in the browser). Gemini's light markdown (bold, `- ` bullets)
is rendered after escaping, so model text cannot inject HTML.

**Burmese** needed two fixes that only showed up on render:

- Snippets clamp by `-webkit-line-clamp`, never by `max-height`. A pixel cut
  slices through a row of Burmese and leaves half-drawn diacritics along the
  card edge.
- Weight stays at 600 for titles and 400 for body, never lighter, and
  line-height runs 2.1–2.2, well above what Latin needs, because the marks
  stack above and below the line.

**Burmese fonts**: the system stack (`Noto Sans Myanmar`, `Myanmar MN`) comes
first — both ship with macOS, so the page renders offline, as
`classifier/label_web.html` already established. The Google webfont is listed
after them as a fallback for a machine without them. Line-height is 2.0–2.1 on
Burmese text because marks stack above *and* below the baseline and a tight
line clips them.

## Observed on a real run

```
query : Has the military blocked food supply routes in Tanintharyi Region?
matched: Tanintharyi → တနင်္သာရီတိုင်း (733 articles)
rank 1  score 0.6433 = dense 0.5433 + 0.10
        လောင်းလုံးမှာ စစ်ကောင်စီတပ်က ရိက္ခာသယ်ယူတဲ့လမ်းကြောင်း ကန့်သတ်
        rfa_burmese, 2025-01-13  ← this is K01's known target
```

K01's target is rank 1 here (rank 3 dense-only), and K04's target — "How many
people fled the fighting around Myingyan?" — comes back at rank 2 against
rank 110 dense-only. Both match the documented per-question results.
