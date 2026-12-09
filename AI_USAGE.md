# How I used AI

> DRAFT — I will rewrite this in my own words. Lines marked **TODO (me)** must be filled by me; they must be true.

## Tools and what I used them for
| Tool | Used for |
|---|---|
| **Claude** (Anthropic) | My coding partner. I wrote a detailed plan (stack, phases, checked facts about the PDF) and Claude wrote most of the code phase by phase, with tests. I ran everything on my PC, checked the output, and sent back errors and results. |
| **Gemini** (`gemini-3.5-flash-lite`) | One time only: wrote draft descriptions of 13 figure images (`scripts/describe_figures.py`). |
| **Groq** (`openai/gpt-oss-120b`) | The chatbot's LLM at run time (plan + answer). |

## Which parts the AI mostly wrote
- Most of the Python code in `app/` and `scripts/`, and the pytest files.
- First drafts of README.md, ARCHITECTURE.md, TEST_REPORT.md and this file.
- 5 figure descriptions (1.5.1, 5.2.1, 5.5.1, 7.1.1, 8.1.1), written by Claude after looking at the rendered PNGs; the other 13 by Gemini.

## Which parts I wrote or changed myself
- The master plan: choice of stack, the phases, the 30 evaluation questions and the facts about the PDF (page offset, table/figure lists, Figure 7.1.1 branches checked by eye).
- **TODO (me):** my review of all 18 figure descriptions — which ones I changed and how.
- **TODO (me):** anything else I changed in the code or prompts myself.
- Running and checking every phase on my machine (Windows, Python 3.12) and reporting real errors.

## One AI idea I did not accept, and why
**TODO (me):** write one real example. (Choose something I really rejected during the project.)

## AI mistakes and how I found them
1. **Outdated Gemini model name.** The AI set `gemini-2.5-flash`. When I ran `describe_figures.py`, Google returned *404 NOT_FOUND — no longer available to new users*. I changed the model in `.env` to `gemini-3.5-flash-lite`.
2. **A token-saving change broke the loan-tree question.** To stay under Groq's free limit, the AI cut every excerpt in the plan call to 90 words. On my first real run the loan-tree question got *"I don't know"*. The output showed `tokens in=1615` (only the plan call had run), and printing the shortened excerpt showed that the cut removed exactly the rule "income above 40k = yes AND debt ratio above 0.45 = yes → Reject". Fix: tables, figures and formulas are never cut, and a question that names a figure cannot be refused by the plan alone. A test now covers it.
3. **Retired Groq model in the plan.** My plan named `llama-3.3-70b-versatile`; Groq shut it down on 16 Aug 2026. After mistake 1, the AI checked Groq's deprecation page before running and switched to `openai/gpt-oss-120b`.
4. **Wrong expected answer in the plan.** The plan said softmax(2.0, 1.0, 0.1) ≈ 65.9 / 24.2 / **9.8** %. A unit test showed the exact value is 9.857 % → **9.9 %** (the book says "about 10%"). I fixed the expected answer in `eval_questions.json`.
5. **The fix for mistake 2 was incomplete.** It protected tables and figures, but the evaluation showed
   two text questions (dropout, curse of dimensionality) refused for the same reason: their definitions sat
   after the 90-word cut (word 168 and word 264). I found it by reading the failed answers in
   `eval_results.md` and checking where the definitions are in their chunks. Final fix: the plan can no
   longer refuse on its own.
6. **Rate-limit crash.** The first real run crashed on the 2nd question with Groq 429 (8,000 tokens/minute). The LLM wrapper now reads "try again in X s" and waits.

## How I made sure I understand the code
**TODO (me):** e.g. I read every file, ran `scripts/inspect_pages.py`, `check_retrieval.py --debug`, `ask.py --debug`, and can explain extraction, chunking, hybrid search and the plan → calculate → answer flow.
