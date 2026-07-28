# CLAUDE.md

Project instructions for Claude Code. Read this before doing anything in this repository.

---

## 1. What this project is

A **40-hour Agentic AI training programme for EY FS_ITT**, delivered as
**10 days × 4 hours**. The source syllabus is `Agentic AI - FS 1.1 (1).pdf`
(14 sessions), compressed into 10 days by [TRAINING-PLAN.md](TRAINING-PLAN.md).

The audience is **Financial Services** practitioners. Every example, dataset and
exercise should use banking / insurance / capital-markets framing — loans, cards,
fraud, EMI, KYC, portfolios — not generic "foo/bar" or movie reviews.

The deliverable is **teaching material**. Code here is read aloud in a classroom by
an instructor and then run by beginners. Optimise for *clarity*, never cleverness.

---

## 2. Hard rules

These are not preferences. Breaking any of them breaks the project.

| Rule | Why |
|---|---|
| **Python 3.12 exactly** | gensim has no wheel for 3.13/3.14 and fails to compile on 3.14 (`ma_version_tag` was removed). `requires-python = "==3.12.*"` enforces it. |
| **uv only — never pip** | `uv add`, `uv sync`, `uv run`. Never `pip install`. Anything pip-installed is wiped by the next `uv sync`. |
| **OpenRouter — never OpenAI direct** | All LLM calls go through OpenRouter with `OPENROUTER_API_KEY`. See §5. |
| **Never commit secrets** | `.env` is gitignored. `.env.example` is committed and holds placeholders only. |
| **Never hard-code a key** | Always `os.environ` / `python-dotenv`. |
| **Verify by running** | Never claim a script works without executing it and reading the output. See §7. |

### Observability — trace LLM calls, nothing else

The `observability/` package gives one-line tracing to Langfuse over OpenTelemetry:

```python
from observability import observe

with observe("summarise policy", prompt=prompt) as step:
    reply = client.chat.completions.create(...)
    step.result(tokens=reply.usage.total_tokens)
```

**Use it from Day 3 onwards, and only around LLM calls, retrieval steps and agent
decisions.** Days 1 and 2 are deliberately untraced — they are pure local
computation (pandas, spaCy, numpy) where reading the code is faster than reading
a trace, and wrapping them adds noise to both the lesson and the Langfuse project.

The helper is built so it can never break a lesson: switched off, missing keys or
an unreachable host all fall back to running untraced with empty stderr.

### Dependency landmines (do not "fix" these)

- `numpy<2` + `scipy==1.13.1` + `gensim==4.3.3` are pinned **as a set**. Upgrading
  one alone breaks the others.
- `chromadb` is capped `<1.2` because **crewai requires it**. The separate
  `langchain-chroma` package needs `chromadb>=1.3.5` and can therefore never be
  installed here — the capstone needs RAG *and* CrewAI together. Day 5 uses the
  **chromadb API directly** instead. This is intentional.
- The two spaCy models are declared as **wheel URLs in `pyproject.toml`**, not
  installed via `python -m spacy download`, so `uv sync` reproduces them.
  `en_core_web_sm` has **no word vectors** — anything doing similarity needs
  `en_core_web_md`.

---

## 3. Repository layout

```
.
├── CLAUDE.md                  <- this file
├── TRAINING-PLAN.md           <- the 10-day plan; the source of truth for scope
├── pyproject.toml             <- all dependencies, commented by day
├── uv.lock                    <- committed; reproducible environment
├── .env.example               <- committed placeholders
├── .env                       <- gitignored, real keys
├── Agentic AI - FS 1.1 (1).pdf <- the original client syllabus
└── day_01/ … day_10/
    └── NN_topic_name/         <- one folder per topic within that day
        └── NN_subtopic.py     <- one runnable script per sub-topic
```

### Folder naming

- Day folders: `day_01` … `day_10`. **Underscore, zero-padded to two digits.**
  The padding is not cosmetic — GitHub sorts directory listings as plain text, so
  an unpadded `day-1 … day-10` renders in the order 1, 10, 2, 3 … Padding keeps
  the teaching order and the on-screen order identical.
- Topic folders inside a day: `NN_snake_case_topic`, zero-padded from `01`.
  Example: `day_01/01_nlp_and_text_processing/`, `day_01/02_data_ingestion_and_processing/`.
- Topic folders map to the **Topic** column of the syllabus for that session.
- Use `_` as the separator at every level, never `-`.

### File naming

- Lesson scripts: `NN_snake_case_name.py`, zero-padded from `01`, numbered in
  **teaching order** — the order the instructor walks through them.
- One sub-topic per file. Sub-topics come from the syllabus's **Sub-topics** column.
- Keep the syllabus's own spelling for recognisability (e.g. `09_Word2Vec.py` keeps
  its capitals because the syllabus writes it that way).
- The numbering encodes a **dependency chain**: file `N` may rely on ideas from
  files `1..N-1` and should say so explicitly.

---

## 4. How to write a lesson file

Every lesson file follows this exact shape. Copy the pattern from
[day_01/01_nlp_and_text_processing/01_tokenization.py](day_01/01_nlp_and_text_processing/01_tokenization.py).

```python
# ==============================================================================
#  DAY N · TOPIC NAME · NN — SUBTOPIC IN CAPITALS
# ==============================================================================
#
#  WHAT IS <SUBTOPIC>?
#     An everyday analogy first. No jargon. Assume the reader has never heard
#     the term. Earn the technical definition before giving it.
#
#  WHY DOES IT MATTER / WHY DOES A BANK CARE?
#     A concrete financial-services reason this exists.
#
#  ABOUT THIS FILE
#     What this specific file demonstrates, part by part.
# ==============================================================================

import something                                     # what this library is, in plain words

# ------------------------------------------------------------------------------
#  PART 1 — a readable heading
# ------------------------------------------------------------------------------
print("\n1) HEADING")                                # heading so the output is easy to read
result = do_something(data)                          # what this line does, in simple terms

# ==============================================================================
#  KEY TAKEAWAY
#     The one thing to remember. Then where this idea reappears later in the course.
# ==============================================================================

# -> what the output actually shows
```

### Writing rules

1. **Hard limit of 88 characters per line.** A classroom projector and a split
   editor pane both cut off around there, and a line the class has to scroll
   sideways to read is a line they do not read. This rule wins over rule 2.
2. **Comment every step, but put the comment where it fits.** Short code takes a
   trailing comment; anything longer takes a comment block *above* it. Plain
   language, no jargon — not `# instantiate the vectorizer` but
   `# create the counting tool`.
   Use `print()` for RESULTS and comments for EXPLANATION. Long runs of
   `print(">> ...")` narration belong in a comment block: the instructor reads
   them aloud, the terminal does not need them, and they make a file look twice
   as long as it is.
   *(These two rules replaced "every line gets an end-of-line comment", which
   pushed lines past 130 characters. Day 1 went from 1,734 lines of code with a
   154-character worst case to 1,029 lines with none over 88, and lost no
   teaching content.)*
3. **Header sections** are: *what is it* (analogy) → *why it matters* (FS framing)
   → *about this file*. Then `KEY TAKEAWAY` and a `# ->` output summary at the end.
4. **Build a ladder.** Where possible show the naive approach failing first, then
   the fix. Learners remember the failure.
5. **Show the limits honestly.** Every file should demonstrate where the technique
   breaks, not just where it shines. Several Day 1 files deliberately produce a
   *wrong* result and then explain it — that is the highest-value teaching moment.
6. **Cross-reference by file number**: "remember file 04", "this is fixed in file 08",
   "we use this again on Day 5". The course is one continuous argument.
7. **Numbered `PART` sections** with `print("\n1) ...")` headings so the terminal
   output is navigable while teaching.
8. **British spelling** in prose, to match the existing material.
9. Prefer **plain stdlib output** (`print`, f-strings, `#` bar charts) over plotting
   libraries — it runs anywhere and is visible in a shared terminal.

---

## 5. LLM provider — OpenRouter

This project uses **OpenRouter**, not the OpenAI API directly. One key reaches
Anthropic, OpenAI, Google, Meta and Mistral models through an OpenAI-compatible
endpoint, so the standard SDKs work unchanged.

```python
import os
from dotenv import load_dotenv                       # reads the hidden .env file
from openai import OpenAI                            # the standard SDK, just re-pointed

load_dotenv()                                        # load our settings

client = OpenAI(                                     # the same class, aimed at OpenRouter
    api_key=os.environ["OPENROUTER_API_KEY"],        # our OpenRouter key
    base_url=os.environ["OPENROUTER_BASE_URL"],      # https://openrouter.ai/api/v1
)

reply = client.chat.completions.create(              # ask the model a question
    model=os.environ.get("MODEL", "anthropic/claude-sonnet-4.5"),   # provider/model-name
    messages=[{"role": "user", "content": "Summarise this loan policy."}],
)
```

With LangChain, use `ChatOpenAI` and set `base_url` to the same value.

Model IDs are always `provider/model-name`. Never write `OPENAI_API_KEY` into a
lesson file, and never call `api.openai.com` directly.

---

## 6. Git and GitHub

Follows the **HERE AND NOW AI** standard, with one deliberate deviation.

- Organisation: `hereandnowai` · Slogan: *"AI is Good"* · https://hereandnowai.com
- Default branch `main`. MIT licensed.
- **This repository is PRIVATE.** The house standard defaults to public; the client
  explicitly required private because it contains EY training material. Keep it private.
- **Atomic commits**: commit after each logical change, with a conventional message
  (`feat:`, `docs:`, `fix:`, `chore:`). Push immediately.

---

## 7. Working practice

- **Run every script before saying it works.** Read the actual stdout. Several Day 1
  files initially ran fine while *teaching the wrong thing* — the narration claimed a
  contrast the numbers did not show. Only reading the output caught it.
- **A clean exit is not success.** Check that the printed result actually matches the
  narration in the comments.
- Check `stderr` is empty too — a noisy warning confuses a classroom.
- When a demonstration is weak (scores too close, output too short), **fix the demo**,
  don't soften the claim.
- Prefer real corpora over invented toy data. NLTK's `reuters` corpus (10,788 financial
  news articles) is already used on Day 1 and suits this audience.
- Ask before scope changes. The syllabus is a client contract; every sub-topic in the
  PDF must be covered somewhere.

---

## 8. Common commands

```bash
uv sync                                   # create/refresh the environment
uv run python day_01/01_nlp_and_text_processing/01_tokenization.py
uv add <package>                          # add a dependency (never pip install)
uv lock                                   # re-resolve after editing pyproject.toml

# run every Day 1 lesson and confirm all exit cleanly
for f in day_01/01_nlp_and_text_processing/*.py; do uv run python "$f" >/dev/null || echo "FAIL $f"; done
```

NLTK corpora download themselves on first run via `nltk.download(..., quiet=True)`
inside each script, so there is no separate data setup step.
