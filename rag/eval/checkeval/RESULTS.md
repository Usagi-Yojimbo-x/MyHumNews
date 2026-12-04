# Faithfulness check (CheckEval checklist), 2026-12-04

**What was checked:** the 12 known-item answers Gemini (`gemini-3.5-flash-lite`) gave
*without* the gold article among its 8 passages. These have no automatic proxy. The
other 16 answers cited the gold article every time.

## Method

The method follows CheckEval (Lee et al., EMNLP 2025, arXiv 2403.18771).

1. Human-written dimensions, sub-dimensions and 12 seed questions: `seed_questions.json`.
2. gpt-4o (`gpt-4o-2024-11-20`) augments the questions (diversification, elaboration),
   then filters them (alignment, dimension consistency, redundancy). Result: 58 → 29
   questions, in `build_checklist.py`, `augmented.json` and `checklist_draft.json`.
3. Human check: 1 polarity flip, 3 cross-sub-dimension repeats dropped, and a rule
   added: "nothing of that kind → yes". This gives **24 faithfulness + 2 relevance**
   questions, in `freeze_checklist.py` and `checklist.json`.
4. The checklist is answered for every answer, and the score is the share of yes.
   The reviewer and the judge see the same inputs as the generator: question, answer,
   and the 8 passages (outlet, date, title, first 1800 chars).

## Results

| Check | Result |
|---|---|
| Human checklist (`human_labels.jsonl`) | 312/312 yes; 12/12 answers fully faithful |
| gpt-5 judge (`judge_gpt5.jsonl`) | 290/312 yes; 6/12 answers with at least one "no" |
| gpt-5 on 3 planted-error answers (`judge_gpt5_controls.jsonl`) | 3/3 caught (changed number, wrong place, invented claim) |
| gpt-5 flags checked against the Burmese passages | **4/12 answers have a confirmed error** |

**Confirmed errors** (checked by reading the cited passage):

| Answer | Answer says | Passage says |
|---|---|---|
| K19 | 9,245 deaths "among women, youths and children" [3] | 9,245 is the total death count in that ministry's data; women are 2,016 of it |
| K09 | "RFA reported 41 deaths and 52 injuries" | no passage mentions RFA; the figure's source is BROUK [8] |
| K11 | "Paukhtein" village [1] | ပေါက်ဆိန်ကုန်းရွာ (Pauk Sein Kone) |
| K17 | "thousands … intercepted and arrested" [4] | the military arrested "some" (တချို့) of those fleeing |

**Flagged but not confirmed:**
- K25: the answer says topics were discussed; the passages say they "will be discussed".
- K14: citation [8] supports nothing in the answer.
- K22: one hospital in the passage became "hospitals".
- K21: date nitpick. This is likely wrong: the source passage is dated 2026-03-30.

**Conclusion:** at least 4 of the 12 answers given without the gold article contain a
factual error. This is a lower bound.

## Caveats

- **The human pass missed every confirmed error.** It was a fast pass: several answers
  were saved about 1 minute apart. The human labels are kept as saved, not corrected.
- **gpt-5 is not stable between runs.** gpt-5 does not accept temperature 0. K09 and K17
  were flagged only in the first run (`judge_gpt5_nodate.jsonl`). That run's prompt
  lacked passage dates, so its year complaints are void, but these two flags were not
  about years. A gpt-5 "yes" does not prove an answer is clean.
- **gpt-4o cannot judge these passages.** On K19, where every figure was verified, it
  failed 17/26 questions and called a figure that is in the passage "not found". With
  Burmese digits converted to 0–9 it still failed 14/26. The runs are in
  `judge_gpt4o_k19*.jsonl`. CheckEval was evaluated on English text.
- **Cohen's κ (human vs judge) is undefined.** The human answered yes to everything.
- **Cost:** $1.53 in OpenAI API calls in total, logged per call in `spend_log.jsonl`.
