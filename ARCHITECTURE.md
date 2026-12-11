# Architecture

Two parts: **(1) build once** — the PDF becomes searchable chunks; **(2) every question** — a question becomes an answer with sources.

## 1. From PDF to chunks (run once)

```
  Machine_Learning_Essentials.pdf
              │
              ▼
  ┌───────────────────────────┐
  │ extract.py  (PyMuPDF)     │  text lines + font size → headings → every block knows chapter, section, PDF page
  └───────────────────────────┘
       │            │              │
       ▼            ▼              ▼
  ┌─────────┐ ┌───────────┐ ┌──────────────────┐
  │ text    │ │ 15 tables │ │ 18 figures        │  tables: find_tables() + wrapped-cell fix → Markdown
  │ blocks  │ │           │ │ PNG + inside text │  figures: drawing area above caption → PNG + words inside
  └─────────┘ └───────────┘ └──────────────────┘
       │            │              │
       │            │              ▼
       │            │     ┌──────────────────────┐
       │            │     │ describe_figures.py  │  Gemini vision, ONE time → description; I review each one
       │            │     └──────────────────────┘
       │            │              │
       │   data/manual/: tables_fix.json (Table 5.3.1) · formulas.json (4 clean formulas)
       ▼            ▼              ▼
  ┌───────────────────────────┐
  │ chunker.py                │  131 chunks: tables, figures, worked examples, formulas, summaries,
  │                           │  exercises stay whole; text grouped to 250–350 words inside a section
  └───────────────────────────┘
              │
              ▼
  ┌───────────────────────────┐
  │ build_index.py / index.py │  ChromaDB (MiniLM embeddings, cosine) + BM25 keyword index
  └───────────────────────────┘
```

## 2. From question to answer (every request)

```
  POST /ask {"question": "..."}
              │
              ▼
  ┌───────────────────────────┐
  │ main.py                   │  check input (400 if empty) · index ready? (503 if not)
  └───────────────────────────┘
              │
              ├── names a model the book never uses (BERT…) ──► "I don't know…"  sources []
              ▼
  ┌───────────────────────────┐
  │ hybrid search (index.py)  │  vector top 8 + BM25 top 8 → Reciprocal Rank Fusion → top 6
  │                           │  + label shortcut ("Table 3.5.1", "loan tree" → that chunk first)
  └───────────────────────────┘
              │
              ▼
  ┌───────────────────────────┐
  │ PLAN call (llm.py)        │  JSON: in_book? false premise? calculation {function, args}?
  └───────────────────────────┘
              │
              ├── not in book / weak search ──► "I don't know. The book does not cover this."  sources []
              ▼
  ┌───────────────────────────┐
  │ calculator.py (Python)    │  book formula → result + working + book page   (the LLM never calculates)
  └───────────────────────────┘
              │
              ▼
  ┌───────────────────────────┐
  │ ANSWER call (llm.py)      │  only the numbered chunks + calculator working → {answer, used_chunks}
  └───────────────────────────┘
              │
              ▼
  ┌───────────────────────────┐
  │ sources (pipeline.py)     │  section / page / type / label from the METADATA of used_chunks
  └───────────────────────────┘
              │
              ▼
  {"answer": "...", "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}
```

## One line per file

| File | Job |
|---|---|
| `app/config.py` | reads `.env`: paths, model names, search settings |
| `app/extract.py` | PDF → blocks (headings, sections, pages), tables, figures (PNG + inside text) |
| `app/chunker.py` | blocks → 131 chunks with header line, type, label, page |
| `app/index.py` | build/load Chroma + BM25, hybrid search, label shortcut |
| `app/calculator.py` | 17 book formulas + safe expression evaluator |
| `app/llm.py` | one function for Groq or Gemini: JSON mode, timeout, retry, rate-limit waits |
| `app/pipeline.py` | question → search → plan → calculate → answer → sources |
| `app/schemas.py` | request/response models (the exact API contract) |
| `app/main.py` | FastAPI app: `/ask`, `/health`, `/figures`, error handling |

## Why the LLM cannot invent pages or numbers
- **Pages / sections / labels** come from chunk metadata that extraction wrote; the LLM only says *which* excerpt numbers it used. A page outside 1–48 is rejected by the response model.
- **Numbers** in calculations come from Python; the working line is added to the answer by code if the LLM leaves it out.
- **Refusals** do not depend on the LLM alone: (1) a question that names a model or method the book never
  mentions (BERT, LSTM…) is refused in Python before any LLM call; (2) weak search (no close chunk, no label
  match) also gives "I don't know".
