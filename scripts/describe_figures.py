"""ONE-TIME script: ask Gemini (vision) to describe each figure PNG.

The result goes to data/manual/figure_descriptions.json with "reviewed": false.
Then I read each description, fix it by hand, and set "reviewed": true.

Usage:
    python scripts/describe_figures.py              # only figures with no description yet
    python scripts/describe_figures.py --only 2.3.1 # one figure (overwrites a NOT reviewed one)
    python scripts/describe_figures.py --force      # redo all NOT reviewed figures

Reviewed descriptions are never overwritten.
Needs GEMINI_API_KEY in .env. Run scripts/extract_all.py first (it makes the PNGs).
"""

import json
import sys
import time
from pathlib import Path

# Let "from app import ..." work when we run this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, extract  # noqa: E402

PROMPT = (
    "Describe this textbook figure for a search index. List every label, number, axis name, "
    "axis range, legend entry, node, arrow and yes/no branch exactly as written. State the main "
    "facts a student could be asked about. Do not add knowledge that is not visible.\n\n"
    "Figure label: {label}\nCaption: {caption}\nSection: {section}\n"
    "Text found inside the figure (may be out of order): {embedded_text}\n\n"
    "Answer in plain text, at most 180 words, no Markdown."
)
WAIT_SECONDS = 7      # stay under the free-tier rate limit
TIMEOUT_MS = 60_000


def describe_one(client, fig: dict) -> str:
    """Send one PNG + its caption to Gemini and return the description text."""
    from google.genai import types  # imported here so the rest of the project works without it

    png_bytes = (config.ROOT_DIR / fig["png"]).read_bytes()
    prompt = PROMPT.format(**fig)
    for attempt in (1, 2):  # one retry
        try:
            response = client.models.generate_content(
                model=config.GEMINI_VISION_MODEL,
                contents=[types.Part.from_bytes(data=png_bytes, mime_type="image/png"), prompt],
                config=types.GenerateContentConfig(temperature=0),
            )
            return " ".join((response.text or "").split())
        except Exception as error:  # network, quota, bad key ...
            print(f"    attempt {attempt} failed: {error}")
            if attempt == 1:
                time.sleep(WAIT_SECONDS * 3)
    return ""


def main() -> None:
    """Describe the figures that still need a description and save the results."""
    if not config.GEMINI_API_KEY:
        sys.exit("GEMINI_API_KEY is missing in .env")
    from google import genai
    from google.genai import types

    args = sys.argv[1:]
    only = args[args.index("--only") + 1] if "--only" in args else None
    force = "--force" in args

    figures = json.loads(config.FIGURES_JSON.read_text(encoding="utf-8"))
    saved = extract.load_figure_descriptions()
    client = genai.Client(api_key=config.GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=TIMEOUT_MS))

    for fig in figures:
        number = fig["number"]
        old = saved.get(number, {})
        if only and number != only:
            continue
        if old.get("reviewed"):
            print(f"skip {fig['label']} (reviewed)")
            continue
        if old.get("description") and not (force or only):
            print(f"skip {fig['label']} (has a draft; use --force or --only)")
            continue

        print(f"describing {fig['label']} ...")
        text = describe_one(client, fig)
        if text:
            saved[number] = {"description": text, "reviewed": False,
                             "source": f"gemini ({config.GEMINI_VISION_MODEL})"}
            extract.save_json(saved, config.FIGURE_DESCRIPTIONS_JSON)  # save after each one
            print(f"    ok ({len(text.split())} words)")
        time.sleep(WAIT_SECONDS)

    print("\nDone. Now: 1) read data/manual/figure_descriptions.json and fix each description,"
          "\n2) set \"reviewed\": true, 3) run python scripts/extract_all.py again.")


if __name__ == "__main__":
    main()
