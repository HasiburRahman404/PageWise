"""Run the 30 test questions through the real pipeline and score the answers.

Usage:
    python scripts/run_eval.py                 # all questions (free Groq tier: ~20-30 min)
    python scripts/run_eval.py --only T3,F5    # re-run some questions; others keep their old result

Checks for each answer:
  keywords : every must_include group has at least one match in the answer
  sources  : in-book -> one of expected_pages is in the sources; not-in-book -> sources == []
A question passes if both checks pass. Results: tests/eval_results.json and tests/eval_results.md.
I also read every answer myself; this script only catches clear mistakes.
"""

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import index, pipeline  # noqa: E402
from app.llm import LLMError  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent.parent / "tests"
QUESTIONS_FILE = TESTS_DIR / "eval_questions.json"
RESULTS_JSON = TESTS_DIR / "eval_results.json"
RESULTS_MD = TESTS_DIR / "eval_results.md"
PAUSE_SECONDS = 3  # small pause between questions (the LLM wrapper also waits on rate limits)
CATEGORIES = ["text", "table", "figure", "calculation", "not_in_book", "false_premise"]


def normalize(text: str) -> str:
    """Lower case; turn special dashes/spaces into plain ones; drop Markdown stars."""
    text = text.lower()
    for odd in ("‑", "‐", "‒", "–", "−"):
        text = text.replace(odd, "-")
    return text.replace(" ", " ").replace(" ", " ").replace("*", "")


def group_matches(answer: str, group: list[str]) -> bool:
    """True if any alternative of the group is in the answer ('re:' = regular expression)."""
    for alternative in group:
        if alternative.startswith("re:"):
            if re.search(alternative[3:], answer):
                return True
        elif normalize(alternative) in answer:
            return True
    return False


def check(item: dict, answer: str, sources: list[dict]) -> dict:
    """Score one answer: keyword check, source check, and the overall pass."""
    text = normalize(answer)
    missing = [g for g in item["must_include"] if not group_matches(text, g)]
    pages = [s["page"] for s in sources]
    if item["expect_sources_empty"]:
        sources_ok = sources == []
    else:
        sources_ok = any(p in pages for p in item["expected_pages"])
    return {"keywords_ok": not missing, "missing": missing, "sources_ok": sources_ok,
            "passed": not missing and sources_ok}


def run_one(item: dict, search_index: dict) -> dict:
    """Ask one question and return the scored result."""
    try:
        out = pipeline.answer_question(item["question"], search_index)
    except LLMError as error:
        return {"id": item["id"], "category": item["category"], "question": item["question"],
                "answer": f"ERROR: {error}", "sources": [], "passed": False, "keywords_ok": False,
                "sources_ok": False, "missing": item["must_include"], "latency_ms": 0, "usage": {},
                "debug": {}}
    scored = check(item, out["answer"], out["sources"])
    return {"id": item["id"], "category": item["category"], "question": item["question"],
            "expected_answer": item["expected_answer"], "expected_pages": item["expected_pages"],
            "answer": out["answer"], "sources": out["sources"], "latency_ms": out["latency_ms"],
            "usage": out["usage"], "debug": {k: out["debug"].get(k) for k in
                                             ("best_similarity", "label_matched", "refused_because")},
            **scored}


def score_table(results: list[dict]) -> list[tuple[str, int, int]]:
    """(category, passed, total) for each category, plus the total."""
    rows = []
    for category in CATEGORIES:
        items = [r for r in results if r["category"] == category]
        rows.append((category, sum(r["passed"] for r in items), len(items)))
    rows.append(("TOTAL", sum(r["passed"] for r in results), len(results)))
    return rows


def write_markdown(results: list[dict], run_info: str) -> None:
    """Write tests/eval_results.md: scores per category and one row per question."""
    lines = ["# Evaluation results", "", run_info, "", "| Category | Passed | Total |", "|---|---|---|"]
    lines += [f"| {c} | {p} | {t} |" for c, p, t in score_table(results)]
    latencies = [r["latency_ms"] for r in results if r["latency_ms"]]
    tokens = sum(r["usage"].get("input_tokens", 0) + r["usage"].get("output_tokens", 0) for r in results)
    if latencies:
        lines += ["", f"Average latency: {sum(latencies) // len(latencies)} ms "
                      f"(includes rate-limit waits). Total tokens: {tokens:,}."]
    lines += ["", "| ID | Pass | Keywords | Sources | Answer (short) | Source pages | Missing |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        short = r["answer"].replace("\n", " ").replace("|", "/")[:140]
        pages = ", ".join(f"p{s['page']}" + (f" {s['label']}" if s["label"] else "") for s in r["sources"]) or "[]"
        missing = "; ".join("/".join(g) for g in r["missing"]) or "-"
        lines.append(f"| {r['id']} | {'✅' if r['passed'] else '❌'} | {'ok' if r['keywords_ok'] else 'NO'} | "
                     f"{'ok' if r['sources_ok'] else 'NO'} | {short} | {pages} | {missing} |")
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run all (or some) questions, merge with old results, save and print the scores."""
    args = sys.argv[1:]
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]
    old = {r["id"]: r for r in json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"]} \
        if RESULTS_JSON.exists() else {}

    search_index = index.load_index()
    results = []
    for item in items:
        if only and item["id"] not in only and item["id"] in old:
            results.append(old[item["id"]])
            continue
        print(f"{item['id']:<4} {item['question'][:70]} ...", flush=True)
        result = run_one(item, search_index)
        print(f"     {'PASS' if result['passed'] else 'FAIL'}  {result['answer'][:90]!r}", flush=True)
        results.append(result)
        RESULTS_JSON.write_text(json.dumps({"results": results + [old[i["id"]] for i in items[len(results):]
                                                                   if i["id"] in old]},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(PAUSE_SECONDS)

    run_info = f"Run: {datetime.now():%Y-%m-%d %H:%M}" + (f" (re-ran: {', '.join(sorted(only))})" if only else "")
    RESULTS_JSON.write_text(json.dumps({"run": run_info, "results": results}, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    write_markdown(results, run_info)
    print("\n" + "\n".join(f"{c:<14} {p}/{t}" for c, p, t in score_table(results)))
    print(f"\nSaved {RESULTS_MD.relative_to(TESTS_DIR.parent)} and {RESULTS_JSON.relative_to(TESTS_DIR.parent)}")


if __name__ == "__main__":
    main()
