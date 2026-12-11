"""Question -> search -> plan (LLM) -> calculate (Python) -> answer (LLM) -> sources (from metadata).

The LLM never does arithmetic and never writes page numbers: Python does both.
"""

import json
import logging
import re
import time

from app import calculator, config, index
from app.llm import chat_json

log = logging.getLogger("pagewise.pipeline")

NOT_IN_BOOK = "I don't know. The book does not cover this."
CANNOT_CALCULATE = "I could not calculate this safely with the book's formulas."
FIGURE_LABEL_RE = re.compile(r"^Figure ((?:\d+|A)\.\d+\.\d+)$")
PLAN_EXCERPT_WORDS = 90   # the plan call only needs to know what each chunk is about (saves tokens)
# Names like BERT, LSTM, GPT (all capitals) or XGBoost, ResNet (capital inside the word).
NAME_RE = re.compile(r"\b(?:[A-Z][A-Z0-9]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")


# Each calculator function -> the chunk title of the book model it uses (its source is always added).
CALC_SOURCE_TITLES = {
    "house_price": "Worked Example: Reading a fitted model",
    "least_squares_line": "Figure 3.2.1",
    "linear_prediction": "Equation (3.1.1)",
    "sigmoid": "Equation (4.1.1)",
    "softmax": "Worked Example: From scores to probabilities",
    "odds_multiplier": "Worked Example: Interpreting a credit model",
    "bayes_test": "Worked Example: A medical test",
    "confusion_metrics": "Worked Example: Why accuracy can mislead",
    "alarm_metrics": "Worked Example: Why accuracy can mislead",
    "gradient_descent_step": "Equation (2.3.1)",
    "knn_vote": "Worked Example: Classifying a new customer",
    "mlp_param_count": "Figure 8.1.1",
}


class QuestionError(Exception):
    """The question is empty or too long (the API turns this into HTTP 400)."""


PLAN_SYSTEM = """You plan how to answer a question about ONE textbook, "Machine Learning Essentials".
You get the question and numbered excerpts from the book. Do NOT answer the question.
Return ONLY a JSON object with these keys:
- "in_book": true if the excerpts contain what is needed to answer the question OR to correct it.
  false if the question is about something the excerpts do not cover (other topics, people,
  history, products, other models or algorithms not described, settings the book never gives).
- "false_premise": true if the question assumes something that the excerpts say is wrong.
- "needs_calculation": true if the answer needs arithmetic with numbers.
- "calculation": {"function": "<name>", "args": {...}} using ONLY a function from the list below,
  with numbers taken from the question (and model constants from the excerpts), or null.
- "expression": a plain arithmetic expression (numbers, + - * / ^, exp, log, sqrt) ONLY if a
  calculation is needed and no function fits; it must follow a formula from the excerpts. Else null.
Rules: never compute results yourself. Percentages may be given as 10 for 10%.
If the question gives numbers to compute with, ALWAYS set needs_calculation=true and use a function,
even if an excerpt already shows a worked example with the same numbers (the user must see the working).
Available functions (name(arguments) - meaning):
{functions}"""

ANSWER_SYSTEM = """You answer questions using ONLY numbered excerpts from the textbook "Machine Learning Essentials".
Return ONLY a JSON object: {"answer": "<text>", "used_chunks": [<excerpt numbers you used>]}.
Rules:
1. Use ONLY the excerpts. No outside knowledge, no guessing.
2. If the excerpts do not contain the answer, return exactly
   {"answer": "I don't know. The book does not cover this.", "used_chunks": []}.
3. If the question is based on something false, say clearly that it is not correct, then say what
   the book really says (quote the key words) and answer the corrected question if possible.
4. For maths, a CALCULATOR RESULT is given. Use its numbers and copy its "working" line exactly.
   Never compute any number yourself.
5. For figures, reason step by step over the figure description (e.g. follow each tree branch:
   check every condition against the question's numbers) before you give the result.
6. For tables, read the right row and column; name the table.
7. Start with a direct one-sentence answer (e.g. "No." / "Reject." / "$179,500."). Then ALWAYS add
   1-3 sentences of evidence from the excerpts: the key values, numbers, conditions or tree steps
   (e.g. "AUC 0.95 vs 0.86"; "income above 40k? yes -> debt ratio above 0.45? yes -> Reject").
8. For a yes/no question about one method, also name what the excerpts say DOES it (e.g. "only lasso does").
9. When you correct a false idea, also say what the book says to do instead.
10. Use the book's own words. Do not add claims, hedges or examples that the excerpts do not state.
    Clear, simple English, at most about 150 words.
11. Do not write page numbers; the system adds the sources.
12. "used_chunks" lists ONLY the excerpt numbers that support your answer."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def validate_question(question) -> str:
    """Strip the question; it must not be empty or longer than MAX_QUESTION_CHARS."""
    text = question.strip() if isinstance(question, str) else ""
    if not text:
        raise QuestionError("Question must not be empty.")
    if len(text) > config.MAX_QUESTION_CHARS:
        raise QuestionError(f"Question is too long (max {config.MAX_QUESTION_CHARS} characters).")
    return text


def format_chunks(results: list[dict], max_words: int | None = None) -> str:
    """Numbered excerpts for the prompts: [1] <chunk text> ...

    With max_words, normal text chunks are cut short (to save tokens). Tables, figures, formulas
    and chunks the question names directly are NEVER cut: a cut figure description can hide the
    one rule the question needs (this happened with the loan tree, Figure 7.1.1).
    """
    parts = []
    for i, r in enumerate(results, start=1):
        chunk = r["chunk"]
        text = chunk["text"]
        keep_whole = r.get("forced") or chunk["type"] in ("table", "figure", "formula")
        words = text.split(" ")
        if max_words and not keep_whole and len(words) > max_words:
            text = " ".join(words[:max_words]) + " ..."
        parts.append(f"[{i}] {text}")
    return "\n\n".join(parts)


def run_plan_calculation(plan: dict) -> dict | None:
    """Do the calculation the plan asked for. None = nothing to calculate. Raises CalculationError."""
    if not plan.get("needs_calculation"):
        return None
    calc = plan.get("calculation")
    if isinstance(calc, dict) and calc.get("function"):
        return calculator.run_calculation(calc["function"], calc.get("args") or {})
    if plan.get("expression"):
        return calculator.safe_eval(str(plan["expression"]))
    raise calculator.CalculationError("a calculation is needed but no function or expression was given")


def book_words(search_index: dict) -> set[str]:
    """All lower-case words of the book (made once and kept in the index dict)."""
    if "book_words" not in search_index:
        text = " ".join(c["text"] for c in search_index.get("by_id", {}).values())
        text = text.lower().replace("\u2011", "-")
        # "k-NN" is also kept as "knn", so a question that writes KNN still matches.
        search_index["book_words"] = set(re.findall(r"[a-z0-9]+", text + " " + text.replace("-", "")))
    return search_index["book_words"]


def unknown_names(question: str, search_index: dict) -> list[str]:
    """Names in the question (BERT, XGBoost...) that never appear in the book.

    Returns [] if the question also names something the book knows (then the LLM decides),
    or if there is no index (tests with a fake search).
    """
    if not search_index.get("by_id") or question.isupper():   # a fully shouted question: skip
        return []
    words = book_words(search_index)

    def in_book(name: str) -> bool:
        low = name.lower()
        return low in words or low.rstrip("s") in words          # SVMs -> svm

    names = set(NAME_RE.findall(question))
    unknown = sorted(n for n in names if not in_book(n))
    known = [n for n in names if in_book(n)]
    return unknown if unknown and not known else []


def is_refusal(answer: str) -> bool:
    """True if the answer is the 'not in the book' message."""
    return answer.strip().lower().startswith("i don't know")


def build_sources(results: list[dict], used: list) -> list[dict]:
    """Sources come from chunk METADATA (never from the LLM's text). Duplicates removed."""
    sources, seen = [], set()
    for number in used:
        if not isinstance(number, int) or not 1 <= number <= len(results):
            continue  # ignore numbers that do not point to a real excerpt
        chunk = results[number - 1]["chunk"]
        source = {"section": chunk["section"], "page": chunk["page"],
                  "type": chunk["type"], "label": chunk["label"]}
        key = tuple(source.values())
        if key not in seen:
            seen.add(key)
            sources.append(source)
    return sources


def calculation_source(plan: dict, search_index: dict) -> dict | None:
    """The source of the book model the calculator used (found by title in the index chunks)."""
    calc = plan.get("calculation") if isinstance(plan.get("calculation"), dict) else {}
    title = CALC_SOURCE_TITLES.get(calc.get("function", ""))
    for chunk in (search_index or {}).get("chunks", []):
        if title and (chunk.get("title") == title or chunk.get("label") == title):
            return {"section": chunk["section"], "page": chunk["page"], "type": chunk["type"],
                    "label": chunk["label"]}
    return None


def build_assets(results: list[dict], used: list) -> list[dict]:
    """Figure PNGs and table Markdown for the web page (bonus)."""
    assets = []
    for number in used:
        if not isinstance(number, int) or not 1 <= number <= len(results):
            continue
        chunk = results[number - 1]["chunk"]
        match = FIGURE_LABEL_RE.match(chunk["label"])
        if match:
            png = "fig_" + match.group(1).replace(".", "_") + ".png"
            assets.append({"type": "figure", "label": chunk["label"], "url": f"/figures/{png}",
                           "page": chunk["page"], "section": chunk["section"]})
        elif chunk["type"] == "table":
            markdown = chunk["text"].split("\n\n", 1)[-1]
            assets.append({"type": "table", "label": chunk["label"], "markdown": markdown,
                           "page": chunk["page"], "section": chunk["section"]})
    return assets


def _add_usage(total: dict, usage: dict) -> None:
    """Add token counts of one LLM call to the running total."""
    for key in ("input_tokens", "output_tokens"):
        total[key] = total.get(key, 0) + usage.get(key, 0)


def _reply(answer: str, sources: list, start: float, usage: dict, **extra) -> dict:
    """The full pipeline result (the /ask endpoint only uses answer + sources)."""
    out = {"answer": answer, "sources": sources, "working": extra.get("working", ""),
           "assets": extra.get("assets", []), "latency_ms": int((time.time() - start) * 1000),
           "usage": usage, "debug": extra.get("debug", {})}
    log.info("answered in %d ms, tokens in=%d out=%d, sources=%d", out["latency_ms"],
             usage.get("input_tokens", 0), usage.get("output_tokens", 0), len(sources))
    return out


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def answer_question(question, search_index: dict, llm=chat_json, search=index.hybrid_search) -> dict:
    """Answer one question from the book. Raises QuestionError (bad input) or LLMError (LLM down).

    `llm` and `search` can be replaced in tests (no API key or index needed).
    """
    start = time.time()
    usage: dict = {}
    question = validate_question(question)

    # 0) Name check: "How does BERT work?" found chunks about attention (similar meaning), and the
    #    LLM then answered from its own knowledge (eval N2). If the question names a model or
    #    method that the book never mentions, refuse at once (this also saves two LLM calls).
    missing = unknown_names(question, search_index)
    if missing:
        return _reply(NOT_IN_BOOK, [], start, usage, debug={"refused_because": f"unknown name: {missing}"})

    # 1) Search
    found = search(search_index, question)
    results = found["results"]
    excerpts = format_chunks(results)
    debug = {"best_similarity": found["best_similarity"], "label_matched": found["label_matched"],
             "chunks": [r["chunk"]["id"] for r in results]}

    # 2) Plan (LLM, JSON)
    plan_system = PLAN_SYSTEM.replace("{functions}", calculator.describe_functions())
    short_excerpts = format_chunks(results, max_words=PLAN_EXCERPT_WORDS)
    plan, plan_usage = llm(plan_system, f"QUESTION:\n{question}\n\nEXCERPTS (shortened):\n{short_excerpts}")
    _add_usage(usage, plan_usage)
    debug["plan"] = plan

    # 3) Safety net: refuse if the search found nothing close (and the question names no table/figure).
    #    The plan's "in_book" is NOT enough to refuse: the plan sees shortened excerpts, and a
    #    definition can sit after the cut (dropout, curse of dimensionality). The answer call sees
    #    the full text and refuses if the book really has no answer.
    weak_search = found["best_similarity"] < config.MIN_SIMILARITY and not found["label_matched"]
    if weak_search or not results:
        debug["refused_because"] = "weak search"
        return _reply(NOT_IN_BOOK, [], start, usage, debug=debug)

    # 4) Calculate in Python (never in the LLM)
    try:
        calc_result = run_plan_calculation(plan)
    except calculator.CalculationError as error:
        debug["calculation_error"] = str(error)
        return _reply(CANNOT_CALCULATE, [], start, usage, debug=debug)

    # 5) Answer (LLM, JSON)
    user = f"QUESTION:\n{question}\n\nEXCERPTS:\n{excerpts}"
    if plan.get("false_premise"):
        user += ("\n\nNOTE: the planner thinks this question contains a false idea. Check it against the "
                 "excerpts. If it is false, answer in 3 parts: (1) say the idea is not correct, (2) say what "
                 "the book really says, (3) say what the book says to do instead.")
    if calc_result is not None:
        user += "\n\nCALCULATOR RESULT (computed by Python, use it exactly):\n" + json.dumps(calc_result, ensure_ascii=False)
    reply, answer_usage = llm(ANSWER_SYSTEM, user)
    _add_usage(usage, answer_usage)

    answer = str(reply.get("answer", "")).strip() or NOT_IN_BOOK
    used = reply.get("used_chunks") or []
    if not isinstance(used, list):
        used = []
    debug["used_chunks"] = used

    if is_refusal(answer):
        return _reply(NOT_IN_BOOK, [], start, usage, debug=debug)

    # 6) Sources from metadata; if the LLM listed none we can trust, use the best chunk.
    #    For a calculation, the book model's own chunk always comes first (the LLM may pick a wrong number).
    sources = build_sources(results, used)
    if not sources:
        used = [1]
        sources = build_sources(results, used)
    calc_source = calculation_source(plan, search_index) if calc_result else None
    if calc_source:
        sources = [calc_source] + [s for s in sources if s != calc_source]

    # 7) Make sure the Python working is always shown (the LLM may shorten it)
    working = calc_result["working"] if calc_result else ""
    if working and working not in answer:
        answer += f"\n\nWorking: {working}"

    return _reply(answer, sources, start, usage, working=working,
                  assets=build_assets(results, used), debug=debug)
