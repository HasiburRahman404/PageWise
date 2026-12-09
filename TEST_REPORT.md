# Test report

> DRAFT — the numbers below come from real runs only. Sections marked **TODO** are filled after the evaluation run.

## 1. Automatic tests (pytest)
`python -m pytest -q` → **115 passed** (with the index built).

| File | What it checks |
|---|---|
| `test_extraction.py` | 50 headings on the right PDF pages, 15 tables (3.5.1, A.1.1 cell by cell), 18 figures, sections from labels, header/footer removed |
| `test_chunker.py` | tables/figures/worked examples are single chunks, clean formulas, size limits, label shortcut, RRF |
| `test_retrieval.py` | Mr. X's 4 questions find the right chunk in the top 6 (real index) |
| `test_calculator.py` | every formula against the book's own worked examples; unsafe input refused |
| `test_pipeline.py` | with a fake LLM: sources from metadata, maths from Python, refusals, bad calculations, LLM errors |
| `test_api.py` | the exact `/ask` contract; 400 / 422 / 503 / 500 error cases; `/health` |
| `test_eval_checks.py` | the evaluation checker itself (a fake "always Reject" bot scores only 3/30) |

**Search only (no LLM)** — `scripts/check_retrieval.py`, 10 questions: **10/10** have the right chunk in the top 6 (6 at rank 1 without the label shortcut).

## 2. Evaluation: 30 questions through the real pipeline
How a question is checked (`scripts/run_eval.py`): the answer must contain the key facts (keyword groups) **and** the sources must include the expected PDF page; for not-in-book questions the sources must be **empty**. I also read every answer by hand.

| Type | Questions |
|---|---|
| Text (5) | T1 data leakage · T2 out-of-bag · T3 Laplace smoothing · T4 dropout · T5 curse of dimensionality |
| Tables (5) | TB1 slow algorithms (A.1.1) · TB2 ridge zero weights (3.5.1) · TB3 scaling NB vs k-NN (6.2.1) · TB4 boosting (7.2.1) · TB5 RBF settings (7.3.1) |
| Figures (6) | F1/F2 loan tree (7.1.1) · F3 ROC AUC (5.3.1) · F4 network parameters (8.1.1) · F5 early stop epoch (5.5.1) · F6 learning rate (2.3.1) |
| Calculations (6) | C1 house price · C2 medical test 10% · C3 fraud precision/recall · C4 softmax · C5 odds · C6 gradient step |
| Not in the book (5) | N1 capital of France · N2 BERT · N3 who invented SVMs · N4 Adam learning rate · N5 XGBoost histograms |
| False premise (3) | FP1 ridge zeros · FP2 k-NN without scaling · FP3 test set used many times |

### Results
- **Baseline** = first full run (2026-12-10 02:19, `tests/eval_results_baseline.md`).
- **Round 1** = after fixes 4–7 below, re-ran the 7 failed questions + N2, N4, N5 (02:35).
- **Round 2** = after fix 8 (page-exact chunks) and the 3-part false-premise answer; re-ran T3, T4, T5, TB2, FP3 (02:44).
- **Note:** rounds 1–2 re-ran only the changed questions; the others keep their earlier result. A full run of all
  30 with the final code is still to do (Groq's free daily token limit). **TODO:** add the full-run column.

| Type | Baseline | Round 1 | Round 2 |
|---|---|---|---|
| Text | 3/5 | 3/5 | **5/5** |
| Tables | 4/5 | 4/5 | 4/5 |
| Figures | 5/6 | **6/6** | **6/6** |
| Calculations | 4/6 | **6/6** | **6/6** |
| Not in book | **5/5** | **5/5** | **5/5** |
| False premise | 2/3 | 2/3 | **3/3** |
| **Total** | **23/30** | **26/30** | **29/30** |

**Still failing: TB2** ("Does ridge regression set weights to exactly zero?"). The answer *"No. Ridge regression
does not set any weights exactly to zero; it shrinks them smoothly…"* is correct and cites Table 3.5.1, but it
does not say that **lasso** does. I chose not to add a rule just for this question (see mistake 7).

Baseline speed: average 18.7 s per question (most of it is waiting for Groq's free-tier limit of 8,000
tokens per minute). 102,793 tokens for the 30 questions (about 3,400 per question).

## 3. Mistakes my tool made, and why
Real mistakes found while building and testing (no invented ones).

1. **Loan-tree question refused** (first real run). *Why:* to save tokens, the plan call got only the first 90 words of each excerpt; for Figure 7.1.1 that cut removed the rule "income yes AND debt ratio above 0.45 yes → Reject", so the plan decided "not in the book". *Fix:* tables, figures, formulas and directly named chunks are never shortened; a named figure cannot be refused by the plan alone. Now: "Reject", Figure 7.1.1, p33.
2. **Crash on the free-tier rate limit** (first real run). *Why:* two LLM calls per question ≈ 6,000 tokens; Groq's free tier allows 8,000 per minute, so the 2nd question got HTTP 429 and the code retried only once after 2 s. *Fix:* the wrapper reads "try again in X s" from the error and waits (up to 4 tries).
3. **Empty question gave 503 instead of 400** (API test with no index). *Why:* the endpoint checked the index before the input. *Fix:* input is validated first; a test covers it.
4. **T4 dropout and T5 curse of dimensionality: "I don't know"** (evaluation baseline). *Why:* the same
   cause as mistake 1, which I had fixed only for tables and figures. The plan call still saw only the first
   90 words of each *text* chunk; the dropout definition starts at word 168 of its chunk and the curse of
   dimensionality at word 264, so the plan said "not in the book". *Fix:* the plan can no longer refuse on its
   own; only weak search or the answer call (which sees the full text) can refuse. *After the fix:* both are
   answered correctly (round 1); N2, N4, N5 are still refused, so the change did not break refusals.
   T4 then failed only on the page (see 8), T5 on the page and the word "sparse".
5. **C2 medical test: right number (68%), wrong source page** (baseline: p26 instead of p11). *Why:* the
   answer call listed the fraud example's excerpt number instead of the medical-test one, and sources come
   from the excerpt numbers the LLM lists. *Fix:* each calculator function now always adds the source of the
   book model it uses (`bayes_test` → "Worked Example: A medical test", p11). *After the fix:* ✅ p11.
6. **C4 softmax: "about 66%, 24% and 10%" with no working.** *Why:* the plan saw that the book's worked
   example already gives the answer, so it did not call the calculator. The answer is right for the book,
   but the task wants the calculation shown. *Fix:* plan rule — if the question gives numbers, always use the
   calculator. *After the fix:* ✅ 0.659 / 0.2424 / 0.0986 with the working.
7. **Answers too short: TB2 (no "only lasso does"), F3 (no "0.95"), FP3 (no "tune on validation data").**
   *Why:* my rule "start with a direct one-sentence answer" made the model stop after one sentence.
   *Fix:* after the direct answer, always give the supporting values; for yes/no name what *does* it; when
   correcting a false idea, say what the book says to do instead. *After the fix:* F3 ✅ ("AUC=0.95 vs
   0.86"). TB2 and FP3 still left out the contrast — the model did not follow these general rules.
   For FP3 the code now adds a 3-part instruction when the plan flags a false premise → round 2: ✅.
   TB2 ("only lasso does") I leave as an open weakness: the answer "No" is correct, and adding a rule just
   for this one question would be tuning to the test.
8. **T4 dropout: correct answer, wrong page (p40 instead of p41).** *Why:* a text chunk could continue
   onto the next page, and a source shows the chunk's page. The dropout definition (p41) was in a chunk that
   started on p40. The same problem hid the curse-of-dimensionality definition (p30) at the end of a chunk
   that started on p29 (T5). *Fix:* a new page now starts a new text chunk, unless a paragraph is cut by the
   page break; such a 2-page chunk reports the page that holds most of its words (the Laplace definition
   chunk now reports p31, not p30). 117 → 131 chunks. Tests check the pages of these three definitions.
   *After the fix (round 2):* T4 ✅ p41, T5 ✅ p30 (now quotes the definition: "sparse", "nearly equal"),
   T3 ✅ p31.

## 4. Hard questions I added on purpose
- **F5** — the answer (epoch ≈ 76) exists **only** in Figure 5.5.1; I measured it from the vector drawing (76.0).
- **N4 / N5** — the book *names* Adam and XGBoost but does not explain them; a weak bot answers from general knowledge.
- **FP1–FP3** — questions built on a false idea; the tool must correct them, not answer them.
- **C3** — Exercise 5.1 gives no true negatives, so accuracy must **not** be invented.
- Note on **C4**: my own plan said 9.8 %; the unit test showed 9.857 % → 9.9 % (the book: "about 10 %"). I fixed the expected answer.
