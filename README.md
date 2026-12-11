# PageWise

PageWise is a chatbot that answers questions only from the book `Machine_Learning_Essentials.pdf`
(48 pages). It can read normal text, tables, figures and formulas. It does calculations in Python, and it
says "I don't know" when the answer is not in the book. Every answer shows where it came from: the section,
the PDF page (1–48), the type (text, table, figure or formula) and the table or figure number.

I built it with Python and FastAPI for the NidusLab AI Software Engineer Intern task.

## How to run it

You need Python 3.11 to 3.14. Python 3.15 does not work yet, because `onnxruntime` (used by ChromaDB) has
no version for it. I used Python 3.12.

**1. Install**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1               # Linux/Mac: source .venv/bin/activate
python -m pip install -r requirements.txt
copy .env.example .env                   # Linux/Mac: cp .env.example .env
```

**2. Add your API key** in `.env` (not in `.env.example`, which goes to GitHub):

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here               # free key: https://console.groq.com/keys
GROQ_MODEL=openai/gpt-oss-120b
```

**3. Build the data and start the server**

```powershell
python scripts/extract_all.py            # reads the PDF: text, 15 tables, 18 figures
python scripts/build_index.py            # makes the search index (first run downloads an ~80 MB model)
python -m uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** for the web page, or **http://127.0.0.1:8000/docs** to test the API.

I use `python -m pip`, `python -m uvicorn` and `python -m pytest` because my Windows PC blocks the
small `.exe` files (`pip.exe`, `uvicorn.exe`). It works the same on any PC.

You do not need a vision model to run it. The figure descriptions are already saved in
`data/manual/figure_descriptions.json`.

**Ask a question with the API**

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" `
  -Body '{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}' | ConvertTo-Json -Depth 5
```

The answer looks like this:

```json
{"answer": "Reject. Income above 40k is yes, then debt ratio above 0.45 is yes, so the tree says Reject.",
 "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}
```

If the answer is not in the book, you get `"I don't know. The book does not cover this."` and `"sources": []`.

**Error codes:** empty question → 400, wrong JSON → 422, LLM not working or index not built → 503,
any other problem → 500 with a short message (the full error is only in the server log).

**Run the tests**

```powershell
python -m pytest -q                      # code tests, no API key needed
python scripts/run_eval.py               # 30 real questions, results in tests/eval_results.md
```

The questions, results and mistakes are in [TEST_REPORT.md](TEST_REPORT.md).

## Main choices

### Tables

PyMuPDF's `find_tables()` finds all 15 tables. I link each table to its caption (the line above it, like
"Table 3.5.1. ..."), its section and its PDF page. Some cells are split over two lines in the PDF, for example
"Linear / logistic re- / gression". I join them with a simple rule: if a row has an empty cell in a column
that is full in most rows, it is the second line of the row above.

Each table becomes one chunk with all its rows, so a table is never cut in half and the LLM always sees the
full table.

One table, Table 5.3.1 (the confusion matrix), has merged header cells that the PDF reader could not read
well. I typed it by hand in `data/manual/tables_fix.json` from page 25. The other 14 tables are automatic.

### Figures

All 18 figures are drawings, not images, and search cannot read a picture. So for each figure I:

1. find the area between the text above and the caption below, and save it as a PNG
2. read any words inside the figure (axis numbers, tree nodes, legends)
3. add a text description of the figure

The descriptions were written once by AI from the PNGs: 13 by Gemini (`scripts/describe_figures.py`)
and 5 by Claude. A figure chunk is the label, caption, description and the words inside the figure.

This way, facts that are only in a picture can be found. For example, the early stopping line in
Figure 5.5.1 is at about epoch 76, and the loan tree in Figure 7.1.1 is written as IF/THEN rules.

I did not check all 18 descriptions one by one. I checked them through the six figure questions in my test,
and five of them passed.

### Maths

The LLM never does the arithmetic. It only chooses which book formula to use and with which numbers, for
example `house_price(area=70, age=5)`. Python (`app/calculator.py`) does the calculation and writes the
working:

```
40 + 2.1 × 70 − 1.5 × 5 = 40 + 147 − 7.5 = 179.5 thousand dollars → $179,500
```

There are 18 functions for the book's models (house price, the medical test, softmax, odds, precision and
recall, gradient descent, network parameters and more). Each one is tested against the book's own worked
examples. For plain arithmetic there is a safe evaluator that only allows numbers and maths, never code.

The PDF text breaks some formulas (the sigmoid comes out as "1 1 + e−z"), so I typed the 4 numbered
equations by hand in `data/manual/formulas.json`.

### Chunk size

Most of the book is short definitions (50–150 words), so I cut it by its structure, not by a fixed size:

- Tables, figures, worked examples, formulas, chapter summaries and exercises are each one whole chunk.
- Normal text is grouped inside one section up to 250–350 words (450 at most), and never cut in the middle
  of a paragraph.
- A new page starts a new chunk, so the page number in a source is exact.

250–350 words is about one idea: small enough for good search, but big enough to have context. The result
is 131 chunks.

### Search

I use two kinds of search together. ChromaDB (with the all-MiniLM-L6-v2 model) finds chunks with the same
meaning. BM25 finds chunks with the same words, like "Table 3.5.1" or "lasso". I merge the two lists with
Reciprocal Rank Fusion and keep the best 6.

If the question names something directly, like "Table 3.5.1", "Figure 7.1.1", "chapter 7" or
"section 3.5", that chunk is always included.

### Answering and "I don't know"

The LLM is Groq `openai/gpt-oss-120b` (free plan, temperature 0). It is called two times:

1. **Plan:** is there a false idea in the question, and is a calculation needed?
2. **Answer:** written only from the chunks found, with the calculator's working.

The sources are made from my own chunk data, not from the LLM's text, so the LLM cannot invent a page number.

The answer is "I don't know. The book does not cover this." with no sources when:

- the question names a model the book never uses (like BERT or GPT). This check is in Python and runs before
  the LLM.
- the search finds nothing close to the question.
- the answer step finds no support in the chunks.

If a question is based on a false idea, the tool says it is not correct and says what the book really says.

## What does not work well yet

- **Speed.** Groq's free plan allows 8,000 tokens per minute, and one question uses about 3,500–4,500 tokens.
  The code waits and tries again, but an answer can take 10–30 seconds.
- **Topics without a name.** "How does BERT work?" is refused by the Python check, but a question like
  "How do transformers work?" depends on the search and the LLM. In one full test run, the tool answered
  the BERT question from general knowledge; that is why I added the check.
- **Topics the book only names.** The book names Adam and XGBoost but does not explain them. Refusing
  questions about their details depends on the LLM.
- **Some answers leave out a detail.** For example, it says ridge regression does not set weights to zero,
  but does not always say that lasso does.
- **Figures depend on the descriptions.** Words inside figures are read exactly, but positions (like where a
  line is) come from the AI-written descriptions, and I did not check all of them by hand.
- **Pages.** 7 text chunks still cover two pages, because a paragraph goes over the page break. They show the
  page with most of their words.
- **Hand-made parts.** Table 5.3.1 and the 4 formulas are typed by hand. A different PDF would need them
  changed.
- **Docker.** I wrote a Dockerfile but could not test it, because I do not have Docker on my PC.
  I tested the app with `uvicorn` on Windows.

## Project files

```
app/        main.py (API) · pipeline.py · llm.py · calculator.py · index.py · chunker.py · extract.py · schemas.py · config.py · static/ (web page)
scripts/    extract_all.py · describe_figures.py · build_index.py · check_retrieval.py · ask.py · run_eval.py · inspect_pages.py
data/       the PDF · manual/ (hand fixes) · processed/ (JSON) · figures/ (PNGs) · index/ (built by build_index.py)
tests/      pytest files · eval_questions.json · eval_results.md
```

More detail: [ARCHITECTURE.md](ARCHITECTURE.md) · How I used AI: [AI_USAGE.md](AI_USAGE.md)
