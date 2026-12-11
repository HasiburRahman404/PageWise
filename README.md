# PageWise

**Ask a textbook, get answers with the page.**

PageWise is a chatbot (Python + FastAPI) that answers questions **only** from
`Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + appendix). It reads text, **tables**,
**figures** and **formulas**, does calculations in Python, and says *"I don't know"* when the book
has no answer. Every answer comes with its sources: section, **PDF page** (1–48), type and table/figure label.

> Built for the NidusLab AI Software Engineer Intern home task.

---

## Quick start

Needs **Python 3.11–3.14** (3.15 does not work yet: `onnxruntime`, used by ChromaDB, has no build for it).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1               # Linux/Mac: source .venv/bin/activate
python -m pip install -r requirements.txt
copy .env.example .env                   # Linux/Mac: cp .env.example .env
```

Put your key in `.env` (never in `.env.example`):

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...                     # free: https://console.groq.com/keys
GROQ_MODEL=openai/gpt-oss-120b
```

Build and run:

```powershell
python scripts/extract_all.py            # PDF -> blocks, 15 tables, 18 figures (+ PNGs)
python scripts/build_index.py            # 131 chunks -> Chroma + BM25 (first run downloads ~80 MB model)
python -m uvicorn app.main:app --reload  # http://127.0.0.1:8000/docs
```

> I use `python -m pip` / `python -m uvicorn` / `python -m pytest` because some Windows PCs block
> the small `.exe` launchers (Application Control). It works the same everywhere.

**No vision model needed:** the figure descriptions are already saved in
`data/manual/figure_descriptions.json` and the figure PNGs in `data/figures/`.

## Ask a question

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}'
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" `
  -Body '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}' | ConvertTo-Json -Depth 5
```

Answer:

```json
{"answer": "No, the loan would be rejected. The tree says IF income above 40k = yes AND debt ratio above 0.45 = yes THEN Reject.",
 "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}
```

**Web page:** open **http://127.0.0.1:8000/**. Ask in the chat, or click an example (one per content
type: table, figure, calculation, false idea, not in the book). The **Contents** list (from `/api/outline`)
opens each chapter: ask for its summary or about one section. Each answer card shows its sources as
coloured page tabs; click one to see the matching figure (PNG) or table next to the answer. Calculations
appear in a "Calculated in Python" box. Chat history stays in the browser; there is a dark mode.

Other endpoints: `GET /api/outline` (chapters, sections, first PDF page), `POST /api/chat` (same as `/ask` plus calculation working, figure/table assets, time and tokens),
`GET /health` (index loaded? key set?), `GET /figures/fig_7_1_1.png` (figure images).
Command line without the server: `python scripts/ask.py "your question"` (add `--debug` to see the plan).

**Errors:** empty question → 400 · wrong body → 422 · LLM down → 503 · index not built → 503 ·
anything else → 500 with a safe message (full error only in the server log).

## Docker

```bash
docker build -t pagewise .                        # also builds the search index inside the image
docker run --env-file .env -p 8000:8000 pagewise  # http://localhost:8000
```

## Tests

```powershell
python -m pytest -q                      # unit + API tests (no API key needed, except retrieval needs the index)
python scripts/check_retrieval.py        # 10 questions, search only (no LLM)
python scripts/run_eval.py               # 30 questions through the real pipeline -> tests/eval_results.md
```

Results and the mistakes I found: see **[TEST_REPORT.md](TEST_REPORT.md)**.

---

## Main choices

### Tables
PyMuPDF `find_tables()` finds all 15 tables. Each table is linked to the caption **above** it
("Table 3.5.1. …"), its section and its PDF page. Wrapped cells (e.g. "Linear / logistic re- / gression"
in Table A.1.1) become one row by a simple rule: a row with an empty cell in a column that is filled in
most rows is the second line of the row above. Each table is saved as header + rows + Markdown and
becomes **one chunk**, so rows and columns stay together.
**Honest note:** Table 5.3.1 (the confusion matrix, merged header cells) is written by hand in
`data/manual/tables_fix.json`, copied from PDF page 25. The other 14 are automatic.

### Figures
All 18 figures are vector drawings (no image files in the PDF). For each caption ("Figure 7.1.1. …",
always **below** the figure) the figure area is everything drawn between the text above and the caption.
I render that area to a PNG (200 dpi) and also read the words inside it (axis numbers, node text, legends).
To make figures searchable, a **vision model** (Gemini, run once by `scripts/describe_figures.py`) wrote a
description of each PNG; **I reviewed every description by hand** and fixed it. The decision tree
(Figure 7.1.1) is written as IF/THEN rules. Facts that exist **only** in a figure are now searchable —
e.g. the early-stopping line in Figure 5.5.1 is at epoch 76 (I measured it from the vector drawing:
76.0). A figure chunk = label + caption + description + words inside the figure.

### Maths
**The LLM never does arithmetic.** It only chooses a book formula and the numbers
(e.g. `house_price(area=70, age=5)`). Python (`app/calculator.py`) computes the result and writes the
working, e.g. `40 + 2.1 × 70 − 1.5 × 5 = 40 + 147 − 7.5 = 179.5 thousand dollars → $179,500`.
18 functions cover the book's models (house price, Bayes medical test, softmax, odds, precision/recall,
gradient step, network parameters, …). If none fits, a safe evaluator (Python `ast` with a whitelist,
never `eval`) handles plain arithmetic. Every function is unit-tested against the book's own worked examples.
PDF text breaks fractions (the sigmoid reads "1 1 + e−z"), so the 4 numbered equations are written by hand
in `data/manual/formulas.json`.

### Chunk size
The book is mostly short numbered definitions (50–150 words). I chunk **by structure**, not by a fixed
number of tokens:
- **Stand-alone chunks** (never cut, never mixed): each table, figure, worked example, formula
  (with its definition), chapter summary and exercise list.
- **Normal text** (paragraphs, definitions, Key Idea boxes) is grouped inside one section up to
  **250–350 words** (hard max 450), and never cut in the middle of a paragraph or definition.

Why: 250–350 words hold one idea plus its close neighbours — small enough for sharp search scores, big
enough for context. A table or worked example cut in half loses its meaning. Result: 131 chunks
(66 text, 18 figure, 15 table, 10 worked example, 9 summary, 9 exercises, 4 formula). Many sections are
shorter than 250 words, and a new page starts a new chunk (so the PDF page in a source is exact),
so text chunks average 144 words. Each chunk starts with a header line like
`[Section 7.1 Decision Trees | PDF page 33 | Figure 7.1.1]`.

### Search
Hybrid search: **vector search** (ChromaDB, all-MiniLM-L6-v2, cosine) finds meaning; **BM25** finds exact
words like "Table 3.5.1", "lasso" or "slow". The two lists are merged with **Reciprocal Rank Fusion** → top 6.
A small **label shortcut** always includes a chunk the question names ("Table 3.5.1", "Figure 7.1.1",
"loan tree", "house-price model"). "Chapter 7" brings that chapter's introduction and Chapter Summary;
"section 3.5" brings that section's text (chunks are labelled by section, so plain search missed these).

### Answering and "I don't know"
Two LLM calls (Groq `openai/gpt-oss-120b`, JSON mode, temperature 0):
1. **Plan:** is it in the book? does the question contain a false idea? which calculation?
2. **Answer:** from the numbered chunks only, with the calculator's working.

**Sources are built from chunk metadata, never from the LLM's text**, so a page number cannot be invented.
The answer is a fixed *"I don't know. The book does not cover this."* with `sources: []` when the plan says
the topic is not in the book, when the search finds nothing close (similarity < 0.30 and no label match),
or when the answer call finds no support. False premises are corrected with what the book really says.

## Models used
| Job | Model |
|---|---|
| Answers | Groq `openai/gpt-oss-120b` (free tier) — or Gemini with `LLM_PROVIDER=gemini` |
| Figure descriptions (one time) | Gemini `gemini-3.5-flash-lite` (+ 5 written with Claude from the PNGs), all reviewed by me |
| Embeddings | ChromaDB default: all-MiniLM-L6-v2 (ONNX, CPU, free) |

## What does not work well yet
- **Speed on the free tier.** Groq's free plan allows 8,000 tokens per minute; one question uses about
  3,500–4,500 tokens, so you can ask about one question per minute. The code waits and retries on
  rate limits, but answers can take 10–30 s. A paid tier or Gemini fixes this.
- **Pages of paragraphs cut by a page break.** 7 text chunks still cover 2 pages (a paragraph runs over the
  page break); they report the page that holds most of their words, which is right for the main text but not
  always for the first line.
- **Figure answers depend on the descriptions.** Words inside figures are read exactly, but positions
  (e.g. "where does the curve cross 0.5") come from the reviewed descriptions.
- **Topics the book only names.** The book names Adam and XGBoost but does not explain them; questions
  about their details must be refused, which depends on the LLM's judgement.
- **Topics close to the book but not in it.** Names the book never uses (BERT, LSTM, GPT) are refused by a
  Python check before any LLM call. A topic asked without a name ("How do transformers work?") still depends
  on the search score and the answer rules. In the full evaluation run the tool once answered the BERT
  question from outside knowledge; that is why the name check exists.
- **The evaluation checks keywords and pages.** It catches clear mistakes; I also read every answer by hand.
- **Docker** was written and checked by reading only; I tested the app itself with `uvicorn` on Windows.
  *(Change this line if you test `docker build` yourself.)*
- **Hand-written parts:** Table 5.3.1 and the 4 formulas (`data/manual/`) — if the PDF changed, these
  would need to change too.

## Project layout
```
app/          static/ (web page: index.html, style.css, app.js) · main.py (API) · pipeline.py · llm.py · calculator.py · index.py · chunker.py · extract.py · schemas.py · config.py
scripts/      extract_all.py · describe_figures.py · build_index.py · check_retrieval.py · ask.py · run_eval.py · inspect_pages.py
data/         Machine_Learning_Essentials.pdf · manual/ (hand fixes) · processed/ (JSON) · figures/ (PNGs) · index/ (built)
tests/        pytest files · eval_questions.json · eval_results.md
```
More detail: **[ARCHITECTURE.md](ARCHITECTURE.md)** · How I used AI: **[AI_USAGE.md](AI_USAGE.md)**
