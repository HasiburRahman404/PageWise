# NidusLab PDF Chatbot

A chatbot (Python + FastAPI) that answers questions **only** from
`Machine_Learning_Essentials.pdf`. It handles text, tables, figures and formulas.
If the answer is not in the book, it says "I don't know".

> Status: work in progress. This README is a skeleton and will be filled in later.

## Setup

Use **Python 3.11–3.14**. Python 3.15 does not work yet (`onnxruntime`, needed by
ChromaDB, has no build for it).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your API key(s)
```

## Run

```powershell
python scripts/extract_all.py     # PDF -> data/processed/*.json
python scripts/build_index.py     # chunks -> Chroma + BM25
uvicorn app.main:app --reload     # open http://127.0.0.1:8000/docs
```

## API

`POST /ask`

```json
{"question": "Which algorithms are slow to scale to big data?"}
```

returns

```json
{"answer": "...", "sources": [{"section": "A.1 Algorithm Selection Guide",
  "page": 47, "type": "table", "label": "Table A.1.1"}]}
```

`page` is the PDF page (1–48), not the printed page number.

## Main choices

- Tables: TODO
- Figures: TODO
- Maths: TODO
- Chunk size: TODO
- Search: TODO
- "I don't know" answers: TODO

## Models used

- Chat: TODO
- Figure descriptions (one time): TODO
- Embeddings: Chroma default (all-MiniLM-L6-v2, ONNX, CPU)

## What does not work well yet

TODO (written honestly after the evaluation)
