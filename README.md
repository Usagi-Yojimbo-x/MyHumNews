# MyHumNews: Reading Myanmar in Burmese

Ask Burmese news questions in English and get answers that cite the original Burmese
articles, with no translation step. Also: a 134,667-article Burmese news dataset and
classifiers that tag articles with humanitarian and newsroom topic labels.

BDAPP course project, Fall 2026, Sejong University (Prof. Mugahed A. Al-antari).
Author: Zwe Htet Aung.

**Live demo:** <https://humnews.indonesiacentral.cloudapp.azure.com/rag/> (English search over
all 134k Burmese articles, 2021 to today, with a button that fetches the latest news;
login available on request)

![Pipeline](presentation/figures/fig01_pipeline.png)

## Why

Since the 2021 coup, most first-hand reporting on airstrikes, displacement and casualties
in Myanmar is written in Burmese. Most international crisis responders don't read it.
This project tests whether an English question can find and answer from Burmese news
directly.

## What's in this repo

| Part | What it does | Main code |
|---|---|---|
| **1. Dataset** | Crawls 5 Burmese outlets (DVB, RFA, The Irrawaddy, BBC Burmese, Myanmar Now), cleans and deduplicates them, maps newsroom tags onto 20 topic labels | `crawler/`, `run.py`, `dataset/` |
| **2A. Humanitarian classifier** | Tags articles with 7 HumSet-style labels, trained on 383 hand-labelled articles | `classifier/` |
| **2B. Topic classifier** | Tags DVB articles with 19 newsroom desks; TF-IDF vs XLM-R on 62k articles | `dataset/` |
| **3. Cross-lingual RAG** | English question → BGE-M3 search over Burmese articles + a place-name gazetteer → Gemini answer with citations; filters by humanitarian label, outlet and date | `rag/`, `ui/` |
| **4. Live updates** | "Fetch latest news" crawls 4 outlets for articles newer than the index, labels them with the humanitarian classifier and embeds them, without rebuilding the index | `ui/update.py` |

## Results

All numbers are measured and can be re-run; details in [`docs/WORKLOG.md`](docs/WORKLOG.md).

**Classifiers: TF-IDF vs XLM-R** (macro-F1; humanitarian: 7 labels, 383 gold articles,
macro over the 5 labels with ≥20 examples; topics: 19 DVB desks, train ≤2024, test 2025+)

![TF-IDF vs XLM-R](docs/figures/classifier_models.png)

![Humanitarian F1 per label](docs/figures/classifier_per_label.png)

XLM-R wins 16 of 19 DVB desks. Low-scoring desks are often ones DVB itself labels
inconsistently: across 13,283 near-identical story pairs, label agreement tracks model F1
at r = 0.874. Adding 16,087 rule-based weak labels made humanitarian TF-IDF worse
(full text, 0.755 → 0.702).

<details><summary>Numbers</summary>

| Setup | TF-IDF + LinearSVC | XLM-R |
|---|---|---|
| Humanitarian, gold only, same 512 tokens | 0.727 | 0.621 (3 seeds) |
| Humanitarian, + 180 targeted hand-labelled articles | 0.732 | 0.661 (3 seeds) |
| DVB topics, 62,016 articles, same 512 tokens | 0.643 | 0.672 |

| Label | Gold examples | TF-IDF | XLM-R (3-seed mean) |
|---|---|---|---|
| context | 186 | 0.810 | 0.730 |
| shock_event | 179 | 0.861 | 0.812 |
| casualties | 85 | 0.733 | 0.607 |
| other | 69 | 0.760 | 0.602 |
| displacement | 46 | 0.472 | 0.356 |
| humanitarian_access | 16 | 0.000 | 0.092 |
| information_communication | 6 | 0.000 | 0.013 |

</details>

**Retrieval** (29 known-item questions, written against the 38,092-article 2025+ index)

![Retrieval](docs/figures/retrieval.png)

Translated names (NUG, WFP) match their Burmese well; names written by sound
(Mandalay, Myingyan) don't, which is what the gazetteer fixes. The 134k index finds
the same targets less often because 3.5x more articles compete for each one; the
questions were written for the 38k index, so these are not new questions. A chunked
index was tried and rejected (R@1 0.103 on 38k).

<details><summary>Numbers</summary>

| Method | Index | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| BGE-M3 dense | 38k | 0.207 | 0.414 | 0.517 | 0.310 |
| + 54-place Burmese gazetteer | 38k | 0.276 | 0.483 | 0.586 | 0.391 |
| Chunked index (rejected) | 38k | 0.103 | | | |
| BGE-M3 dense | 134k | 0.103 | 0.345 | 0.414 | 0.222 |
| + gazetteer (deployed) | 134k | 0.172 | 0.414 | 0.517 | 0.283 |

</details>

**Answers** (Gemini free tier, top 8 passages, 49 questions)

- 5 of 5 out-of-scope questions refused, with no citations
- 0 of 16 false refusals when the right article was retrieved; all 16 cited it
- 0 invalid citations
- **Faithfulness** of the 12 answers given *without* the right article retrieved, checked
  with a CheckEval yes/no checklist (24 faithfulness + 2 relevance questions): a gpt-5
  judge flagged 6 of 12, and **4 of 12 have an error confirmed against the Burmese
  passage** (wrong figure scope, an invented source, a wrong village name, "some
  arrested" turned into "thousands"). The judge caught 3 of 3 planted errors.
  Details: [`rag/eval/checkeval/RESULTS.md`](rag/eval/checkeval/RESULTS.md).

**Ablations** (the three planned in the proposal)

- *TF-IDF vs XLM-R:* the classifier charts above.
- *Zawgyi on/off:* not run, because there is almost no Zawgyi to convert: 4 of 134,341
  articles (all DVB, 2021–2023) contain Zawgyi fragments. A converter would only risk
  corrupting the other 134,337.
- *RAG with/without the label filter* (same 29 questions, deployed ranking):

![Label filter ablation](docs/figures/label_filter.png)

The filter halves the search space without losing any target in the top 10, but it
doesn't find more of them either: it moves 2–5 targets higher, all of them ones already
found or still missed (MRR +0.005 to +0.009). The question labels were written by someone
who had read the target article, so that row is a best case. One target (K21) is
mislabelled by the classifier and gets filtered out; it wasn't in the top 10 without the
filter either.

<details><summary>Numbers</summary>

| Filter | Index | Articles searched | R@1 | R@10 | MRR |
|---|---|---|---|---|---|
| none | 38k | 100% | 0.276 | 0.586 | 0.390 |
| humanitarian articles only | 38k | 72% | 0.276 | 0.586 | 0.395 |
| the question's own labels | 38k | 44% | 0.276 | 0.586 | 0.398 |
| none | 134k | 100% | 0.172 | 0.517 | 0.283 |
| humanitarian articles only | 134k | 84% | 0.172 | 0.517 | 0.290 |
| the question's own labels | 134k | 50% | 0.172 | 0.517 | 0.292 |

</details>

![Search UI](presentation/figures/fig14_search_ui.png)

## Limitations

- **Faithfulness is a lower bound.** The human checklist pass marked all 12 answers
  faithful and missed the 4 confirmed errors. The gpt-5 judge varies between runs, so
  its clean answers are not proven clean. gpt-4o could not read the Burmese passages
  reliably. Checking cost $1.53 in OpenAI API calls, the project's only paid spend.
- **Small evals.** 29 retrieval questions, 5 negatives, 3 XLM-R seeds. Trust the direction
  more than the exact size.
- **Two thin labels.** `humanitarian_access` (16 gold examples, annotator κ 0.091) and
  `information_communication` (6) are flagged low confidence and kept out of search filters.
- **Scope.** The humanitarian gold set covers 2025–2026 only. Labels for 2021–2024, and
  for articles added by the update button, are model predictions that haven't been checked.
- **Retrieval eval predates the full index.** The 29 questions were written from 2025+
  articles; there is no eval set for 2021–2024 questions yet.
- **First 512 tokens.** Both XLM-R and the search index read only the start of each article.

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env        # add a free Gemini API key for answer generation
```

The corpus, the search index and the labels are not in this repo (see [Data](#data)).

## Usage

```bash
# Crawl one outlet (resumable; Ctrl-C and rerun at any time)
.venv/bin/python run.py bbc run --limit 20

# Train the humanitarian classifier and label a corpus
.venv/bin/python -m classifier.predict_corpus --corpus-jsonl dataset/myhumnews.jsonl \
    --out classifier/data/corpus_labels_full.jsonl

# Save the fitted classifier too, for the live-update button
.venv/bin/python -m classifier.predict_corpus --corpus-jsonl dataset/myhumnews.jsonl \
    --out classifier/data/corpus_labels_full.jsonl --save-model classifier/data/humset_model.joblib

# Build the search index (BGE-M3, ~512 tokens per article; resumable, ~6h on an M-series Mac)
.venv/bin/python -m rag.build_index --corpus-jsonl dataset/myhumnews.jsonl --out rag/index_full

# Retrieval and answer evals (default: the 38k index; RAG_INDEX/RAG_DATA switch it)
.venv/bin/python rag/eval/run_eval.py      # dense baseline
.venv/bin/python rag/eval/hybrid.py        # + gazetteer
RAG_INDEX=rag/index_full RAG_DATA=dataset/myhumnews.jsonl .venv/bin/python rag/eval/hybrid.py
.venv/bin/python rag/eval/eval_answers.py
.venv/bin/python rag/eval/label_filter.py  # label-filter ablation (same env vars + RAG_LABELS)
.venv/bin/python dataset/zawgyi_check.py   # Zawgyi count

# Search demo at http://127.0.0.1:8000 (first run builds a snippet cache from the corpus)
.venv/bin/python -m ui.serve --port 8000 --no-open --index rag/index_full \
    --cache rag/serve_cache_full --data dataset/myhumnews.jsonl \
    --humanitarian classifier/data/corpus_labels_full.jsonl

# Fetch articles newer than the index from the command line (the page's button does the same)
.venv/bin/python -m ui.update --index rag/index_full
```

## Repository layout

```
crawler/, run.py      crawlers: one shared engine + one adapter per outlet
dataset/              dataset build, outlet crosswalk, DVB-19 topic classifier, dataset card
classifier/           HumSet 7-label classifier, labelling tools, annotation guide
rag/                  BGE-M3 embedding, index build, gazetteer, Gemini generation, evals
ui/                   search demo (stdlib server + one HTML page) and live news updates
presentation/         slides (PDF) and the README figures
docs/                 work log, round-2 results, README charts (charts/ -> figures/)
```

## Data

The articles belong to the five newsrooms, so no article text is in this repo. The dataset
(134,667 articles, Feb 2021 – Sep 2026, 20 topic labels; publisher labels and model
predictions kept in separate columns) is at
[`usagi-yojimbo/MyHumNews`](https://huggingface.co/datasets/usagi-yojimbo/MyHumNews) on
Hugging Face. It is private and gated while the publishers are being asked for permission.

## Credits

- Gold labels: 298 articles by Hsu Lin Htet, 85 by Zwe Htet Aung.
- Models: [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base),
  [BGE-M3](https://huggingface.co/BAAI/bge-m3), Gemini (free tier).
- Label scheme adapted from HumSet (Fekih et al., 2022).

## License

Code, annotations and label schemes: CC-BY-4.0. Article text is not covered and stays with
the publishers. See [`LICENSE`](LICENSE). To cite this work, see
[`CITATION.cff`](CITATION.cff).
