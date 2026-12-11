# How I used AI

## AI tools I used

- **Claude (Anthropic):** my main coding partner. I gave it a detailed plan for the project, and it wrote
  the code phase by phase, with tests. I ran every phase on my own laptop (Windows, Python 3.12), checked the
  output, and sent back the errors and results. I also used it to write first drafts of the documents and to
  explain parts of the code I did not understand.
- **Gemini (`gemini-3.5-flash-lite`):** used one time, to write draft text descriptions of 13 figure images
  (`scripts/describe_figures.py`), so the figures can be found by search.
- **Groq (`openai/gpt-oss-120b`):** this is the LLM inside the chatbot. It makes the plan and writes the
  answers when someone asks a question.

## What the AI wrote and what I did myself

The AI mostly wrote:

- most of the Python code in `app/` and `scripts/`, and the pytest files
- the web page (`app/static/`)
- first drafts of README.md, ARCHITECTURE.md and TEST_REPORT.md
- the figure descriptions (5 by Claude from the figure images, 13 by Gemini)

I did myself:

- the master plan: the stack, the phases, the 30 test questions, and facts I checked in the PDF, such as the
  page numbers and the branches of the loan tree in Figure 7.1.1
- setting up and running everything on my PC, and fixing my environment (I had to use Python 3.12 because
  3.15 was too new, and `python -m pip` because Windows blocked `pip.exe`)
- changing the Gemini model in `.env` when the first one did not work
- running the 30-question evaluation several times and reading the answers
- testing the web page myself and finding bugs (see below)
- choosing what to keep and what to change in the reports, and rewriting them in my own words

I did not check all 18 figure descriptions one by one. I checked them through the six figure questions in my
test (F1–F6), and five of them passed.

## One AI idea I did not accept

When the answer is not in the book, the API returns "I don't know. The book does not cover this." But the AI
designed the web page to hide this sentence and show its own message instead: a box titled "Not in the book"
with a longer text. It looked nice, but I did not accept it. The task says the tool must clearly say "I don't
know", and someone testing the web page would never see those words. I asked for the page to show the exact
answer from the API, so the web page and the API now say the same thing.

## One mistake the AI made, and how I found it

To stay under Groq's free token limit, the AI made the planning step read only the first 90 words of each
part of the book. On my first real test, the loan tree question ("income above 40k, debt ratio 0.5,
approve?") got "I don't know", even though the answer is in Figure 7.1.1.

I found it because the output showed only the planning call had run (about 1,600 tokens, no answer call).
When we printed the shortened text that the planning step saw, the 90-word cut had removed exactly the tree
rule that leads to "Reject". The fix was to never shorten tables, figures and formulas.

But the fix was not complete. In my 30-question test, two text questions (dropout and the curse of
dimensionality) also got "I don't know" for the same reason: their definitions came after word 90 in their
chunks. I found this by reading the failed answers in `eval_results.md`. The final fix was that the planning
step can no longer say "not in the book" on its own; only the answer step, which sees the full text, can.

Other AI mistakes I found while running the code:

- it used old model names (`gemini-2.5-flash` returned a 404 error, and Groq had shut down
  `llama-3.3-70b-versatile`)
- the code crashed on the second question because of Groq's rate limit (error 429)
- the expected softmax answer in my plan was 9.8%, but a unit test showed it is 9.9%
