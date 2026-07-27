<div align="center">

# Agentic AI Training — EY FS_ITT

### 40 Hours · 10 Days · Hands-on NLP, LLMs, RAG and Multi-Agent Systems

**[HERE AND NOW AI](https://hereandnowai.com)** — *AI is Good*

</div>

---

## About

A complete, runnable 40-hour Agentic AI curriculum built for **Financial Services**
technology practitioners. Delivered as **10 days × 4 hours**, taking participants from
basic text processing through to a deployed, evaluated multi-agent application.

Every example is framed in banking terms — loans, cards, fraud, EMI, KYC, portfolios —
and every script runs, prints readable output, and is commented line by line for
beginners.

The full day-by-day breakdown lives in **[TRAINING-PLAN.md](TRAINING-PLAN.md)**.

---

## The 10 days

| Day | Theme |
|:---:|---|
| 1 | NLP Foundations & Data Ingestion |
| 2 | Deep Learning → Transformers → LLMs |
| 3 | Generative AI, Prompting & Multi-Modal |
| 4 | OpenAI-compatible APIs & LangChain |
| 5 | Embeddings, Vector Databases & First RAG |
| 6 | Production-Grade RAG |
| 7 | Advanced RAG — Corrective, Adaptive, Graph |
| 8 | Agentic AI Fundamentals & Multi-Agent Systems |
| 9 | Planning, MCP, Memory & Orchestration |
| 10 | Deployment, Evaluation, Ethics & Capstone |

**Capstone:** an AI Financial Advisor & Portfolio Assistant — a multi-agent system
with Data, Analysis, Risk, Advisory and QA agents, deployed behind FastAPI with a
Streamlit interface.

---

## Prerequisites

**Must have** — basic Python (variables, loops, functions), basic understanding of
APIs (REST, JSON), basic data handling (CSV, text, JSON).

**Good to have** — intro ML concepts, basic NLP, familiarity with pandas and requests.

**Not required** — deep learning expertise, advanced mathematics, or any prior
experience with LLMs or agents.

---

## Setup

> **Python 3.12 is required — not 3.13 or 3.14.**
> gensim publishes no wheel for those versions and fails to compile against 3.14.
> This is enforced by `requires-python = "==3.12.*"` in `pyproject.toml`.

This project uses **[uv](https://docs.astral.sh/uv/)** for dependency management.
Do not use `pip`.

```bash
# 1. install uv (once, if you do not have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. clone the repository
git clone https://github.com/hereandnowai/ey-agentic-ai-training.git
cd ey-agentic-ai-training

# 3. create the environment — installs Python 3.12, every library
#    and both spaCy models, all pinned by uv.lock
uv sync

# 4. add your API key
cp .env.example .env
#    then open .env and paste your OpenRouter key
```

Verify it worked:

```bash
uv run python day_01/01_nlp_and_text_processing/01_tokenization.py
```

NLTK corpora download themselves on first run, so there is no separate data step.

---

## Running the lessons

```bash
uv run python day_01/01_nlp_and_text_processing/01_tokenization.py
uv run python day_01/01_nlp_and_text_processing/09_Word2Vec.py
```

Run every Day 1 lesson and confirm they all pass:

```bash
for f in day_01/01_nlp_and_text_processing/*.py; do
  uv run python "$f" > /dev/null 2>&1 && echo "PASS $f" || echo "FAIL $f"
done
```

---

## API keys

This project uses **OpenRouter**, not the OpenAI API directly. One key reaches
Anthropic, OpenAI, Google, Meta and Mistral models through a single
OpenAI-compatible endpoint, so the standard SDKs work unchanged and you can switch
models by editing one string.

| Variable | Needed from | Get it at |
|---|---|---|
| `OPENROUTER_API_KEY` | Day 3 | https://openrouter.ai/keys |
| `HUGGINGFACE_TOKEN` | Day 2 *(optional — public models need no token)* | https://huggingface.co/settings/tokens |
| `LANGCHAIN_API_KEY` | Day 10 *(optional — tracing)* | https://smith.langchain.com |

`.env` is gitignored and must never be committed. `.env.example` documents every
variable with placeholder values.

---

## Repository layout

```
day-N/                          one folder per training day
└── NN_topic_name/              one folder per topic in that day
    └── NN_subtopic.py          one runnable, heavily commented script per sub-topic
```

Day 1, for example:

```
day_01/
├── 01_nlp_and_text_processing/     15 scripts: tokenizing → n-gram generation
└── 02_data_ingestion_and_processing/
```

Conventions for naming, numbering and lesson-file structure are documented in
**[CLAUDE.md](CLAUDE.md)**.

---

## Notes for maintainers

A few pins are deliberate and must not be "tidied up":

- `numpy<2`, `scipy==1.13.1` and `gensim==4.3.3` move **as a set**.
- `chromadb` is capped `<1.2` because CrewAI requires it; the separate
  `langchain-chroma` package is therefore incompatible and Day 5 uses the
  ChromaDB API directly.
- The two spaCy models are declared as wheel URLs in `pyproject.toml` so that
  `uv sync` reproduces them. `en_core_web_sm` has **no** word vectors; anything
  measuring similarity needs `en_core_web_md`.

Full reasoning is in [CLAUDE.md](CLAUDE.md).

---

## License

[MIT](LICENSE) © HERE AND NOW AI

---

<div align="center">

**HERE AND NOW AI** · *AI is Good*
[hereandnowai.com](https://hereandnowai.com)

</div>
