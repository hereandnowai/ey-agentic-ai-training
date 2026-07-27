# Agentic AI Training — EY FS_ITT
## 40-Hour Program Plan (10 Days × 4 Hours)

**Source syllabus:** `Agentic AI - FS 1.1 (1).pdf` — 14 sessions
**Delivery:** 10 days, 4 hours/day = 40 hours
**Audience:** Financial Services technology practitioners
**Mode:** Instructor-led, live coding, hands-on labs

---

## 1. The Compression Problem (and how this plan solves it)

The syllabus lists **14 sessions**, but we have **10 delivery days**. A naive 1-session-per-day
mapping does not fit. This plan resolves it three ways:

1. **Merge adjacent sessions** that share tooling (e.g. Session 9 MCP + Session 11 Memory/Orchestration).
2. **Demote pure-theory blocks to demo-only** (Multi-Modal AI, RLHF internals) — watch, don't build.
3. **Run the Capstone as a background thread** from Day 6 onward (20 min/day + take-home), so
   Day 10 is *build & present*, not *start from zero*.

Every sub-topic in the PDF is covered. Nothing is dropped — some are compressed to demo or
discussion format, and that is marked explicitly below with `[DEMO]` or `[DISCUSS]`.

---

## 2. Session → Day Coverage Map

| PDF Session | Topic | Delivered On | Depth |
|---|---|---|---|
| 1 | NLP & Text Processing; Data Ingestion | **Day 1** | Full hands-on |
| 2 | Introduction to Language Models | **Day 2** | Full hands-on |
| 3 | Generative AI; Multi-Modal AI | **Day 3** | Hands-on + `[DEMO]` |
| 4 | AI Platforms; OpenAI API; LangChain | **Day 3 (tail) + Day 4** | Full hands-on |
| 5 | Vector Databases; RAG intro | **Day 5** | Full hands-on |
| 6 | Production RAG | **Day 6** | Full hands-on |
| 7 | Advanced RAG | **Day 7** | Full hands-on |
| 8 | Agentic AI fundamentals | **Day 8** | Full hands-on |
| 10 | Custom Copilots; Case Study | **Day 8 (tail) → Day 9** | Running project |
| 9 | Decision Making & Planning; MCP | **Day 9** | Full hands-on |
| 11 | Memory & Retrieval; Orchestration | **Day 9** | Full hands-on |
| 12 | Learning & Adaptation; Deploy & Monitor | **Day 9 (tail) + Day 10** | Hands-on + `[DEMO]` |
| 13 | Agent Evaluation; Ethics & Governance | **Day 10** | Hands-on + `[DISCUSS]` |
| 14 | Capstone Project | **Day 6→10 thread, Day 10 build/present** | Full project |

---

## 3. Daily Time Structure (applies to every day)

| Block | Duration | Purpose |
|---|---|---|
| Block 1 | 60 min | Concept + live coding |
| Break | 10 min | |
| Block 2 | 55 min | Concept + live coding |
| Break | 10 min | |
| Block 3 | 55 min | Hands-on lab (participants code) |
| Break | 5 min | |
| Block 4 | 45 min | Lab wrap-up, Q&A, capstone thread, take-home brief |
| **Total** | **240 min** | |

From **Day 6** onward, Block 4 includes a fixed **20-minute Capstone Thread** slot.

---

## 4. Day-by-Day Plan

---

### DAY 1 — NLP Foundations & Data Ingestion
**Maps to:** Session 1
**Tools:** Python, NLTK, spaCy, scikit-learn, gensim, pandas, matplotlib

**Learning objectives**
- Convert raw text into machine-usable representations
- Explain why embeddings beat bag-of-words for meaning
- Load, clean, and profile a real text dataset with pandas

| Block | Content |
|---|---|
| 1 (60m) | Program kickoff & environment check. Why NLP still matters in the LLM era. **Tokenization** (word/sentence), **Stemming vs Lemmatization**, **Stop-word removal**, **POS tagging** — live coded in NLTK *and* spaCy side by side. |
| 2 (55m) | **Linguistic analysis & semantic similarity.** Vectorization ladder: One-hot → Bag-of-Words → **TF-IDF** → **Word2Vec** embeddings. Cosine similarity intuition. Live: nearest-neighbour words on a financial corpus. |
| 3 (55m) | **NLP tasks lab:** text classification, sentiment analysis, **NER**, POS tagging on customer-complaint / financial-news text. Plus **text generation using n-grams** (shows the *statistical* ancestor of an LLM — sets up Day 2). |
| 4 (45m) | **Data Ingestion & Processing:** pandas intro, data sources & vaults, pre-processing pipeline overview. **Mini-project:** load a large text dataset → clean → Word2Vec embeddings → KMeans clustering → matplotlib visualisation of semantic clusters. |

**Lab deliverable:** `day_01/labs/` — a notebook that ingests a raw FS text dataset and outputs labelled semantic clusters.
**Take-home:** Run the same pipeline on a second dataset; report the clusters you found.

---

### DAY 2 — From Deep Learning to Transformers to LLMs
**Maps to:** Session 2
**Tools:** TensorFlow/Keras, Hugging Face `transformers`

**Learning objectives**
- Trace the architecture evolution RNN → LSTM → Transformer and know *why* each step happened
- Explain self-attention and multi-head attention without hand-waving
- Choose between encoder / decoder / encoder-decoder models for a given task
- Select a model on a cost-vs-performance basis

| Block | Content |
|---|---|
| 1 (60m) | Deep learning refresher: neurons, layers, loss, backprop. **Evolution:** RNN → LSTM → GAN → why sequence models hit a wall. **Hands-on:** build a small Keras neural net for classification/prediction on Day 1's dataset. |
| 2 (55m) | **Transformers.** Architecture walkthrough + guided review of *"Attention Is All You Need"*. **Self-attention** and **multi-head attention** worked through by hand on a 4-token sentence. **Encoder vs Decoder vs Encoder-Decoder** — BERT vs GPT vs T5. |
| 3 (55m) | **Tokenization strategies:** BPE, WordPiece, SentencePiece — live tokenizer comparison, and why token count = cost. **Training & inference lifecycle:** pretraining → **fine-tuning** → **instruction tuning** → **RLHF/DPO**. |
| 4 (45m) | **LLM vs SLM**, popular model families (GPT, Claude, Llama, Mistral, Phi). **Model selection strategy: cost vs latency vs quality.** **Hands-on:** explore the Hugging Face Hub — load a model, run inference, inspect config. Business uses of LLMs in FS. |

**Lab deliverable:** `day_02/labs/` — Keras classifier + a Hugging Face inference notebook + a filled-in model-selection matrix.
**Take-home:** Pick one FS use case; justify a model choice on cost/latency/quality.

---

### DAY 3 — Generative AI, Prompt Engineering & Multi-Modal AI
**Maps to:** Session 3, plus the platform-landscape part of Session 4
**Tools:** Microsoft Copilot, Azure AI / OpenAI, DALL·E, Whisper

**Learning objectives**
- Write prompts that are reproducible, not lucky
- Tune temperature / top-k / top-p deliberately
- Detect and control hallucination
- Know what multi-modal models can and cannot do today

| Block | Content |
|---|---|
| 1 (60m) | **Prompts & prompt engineering:** zero-shot, few-shot, chain-of-thought, role prompting, structured/JSON output, delimiters. Anti-patterns. **Hands-on:** summarization exercise in Microsoft Copilot, iteratively improved against a rubric. |
| 2 (55m) | **LLM parameters:** temperature, top-k, top-p, max tokens, stop sequences, seed — same prompt run across settings so the effect is *visible*. **Hallucinations:** why they happen, and control levers (grounding, constraints, citations, self-check) — the bridge into RAG on Day 5. |
| 3 (55m) | **Multi-Modal AI `[DEMO]`.** Foundations: Text + Vision + Audio. **Vision AI:** image & video understanding; GPT + vision reasoning. Demo: upload image/video → captions, tags, OCR text extraction → video summarization. **Prompt engineering for multi-modal inputs.** |
| 4 (45m) | **Voice AI `[DEMO]`:** speech-to-text, text-to-speech, real-time transcription & translation; a listen→understand→respond assistant. Then **AI Platform landscape** (Session 4 opener): LangChain vs CrewAI vs AutoGen vs LangGraph vs Azure AI Studio vs Flowise — what each is actually for. |

**Lab deliverable:** `day_03/labs/` — a prompt library (patterns + before/after), parameter-sweep notes, multi-modal demo notes.
**Take-home:** Build a 5-prompt library for your own team's most repetitive task.

---

### DAY 4 — OpenAI API & LangChain
**Maps to:** Session 4 (core)
**Tools:** `requests`, OpenAI/Azure OpenAI SDK, LangChain, AutoGen (intro)

**Learning objectives**
- Call an LLM API directly and understand every field in the payload
- Build chains with prompt templates, tools, and memory
- Handle keys, retries, rate limits, and cost safely

| Block | Content |
|---|---|
| 1 (60m) | **API fundamentals:** REST, JSON, auth headers, status codes. Account creation, **API key generation**, key hygiene (`.env`, never in git). **Hands-on:** a raw `requests` call to OpenAI — messages, model, temperature, and reading the token-usage block. Cost arithmetic. |
| 2 (55m) | **LangChain ecosystem & capabilities.** Basic LLM/Chat model invocation. **Prompt templates:** `SystemMessagePromptTemplate`, `HumanMessagePromptTemplate`, `AIMessagePromptTemplate`. **Input variables**, output parsers, LCEL piping. |
| 3 (55m) | **Chains and tools.** Sequential chains, routing, tool binding, function calling. **Lab: build a quiz bot** that generates questions on a chosen topic, grades answers, and adapts difficulty. |
| 4 (45m) | **Memory:** buffer, window, summary memory — what is actually resent to the model each turn, and the token cost of that. **Lab: a simple chatbot with memory.** Brief intro to AutoGen as a contrast to LangChain. Error handling, retries, timeouts. |

**Lab deliverable:** `day_04/labs/` — raw API script, quiz bot, memory chatbot.
**Take-home:** Extend the quiz bot to persist scores across sessions.

---

### DAY 5 — Embeddings, Vector Databases & Your First RAG
**Maps to:** Session 5
**Tools:** OpenAI embeddings, ChromaDB, FAISS, LangChain

**Learning objectives**
- Explain why a relational DB cannot answer "find me something similar"
- Set up and query a vector store
- Build an end-to-end retrieval pipeline

| Block | Content |
|---|---|
| 1 (60m) | **Text embeddings** revisited (Word2Vec → transformer embeddings). **OpenAI text embeddings**: dimensions, cost, batching. Live: embed FS documents, inspect vectors, compute similarity. |
| 2 (55m) | **What is a vector database?** Why traditional DBs fail at semantic search. **ChromaDB vs FAISS vs Pinecone** (+ pgvector, Azure AI Search). **Architecture of a vector search system:** index, similarity metric, ANN/HNSW, filtering. **Vector DB selection criteria** — a scorecard we fill in together. |
| 3 (55m) | **Hands-on:** set up and configure **ChromaDB** with LangChain — collections, persistence, metadata, upsert, query, delete. **Document loaders** (PDF, DOCX, CSV, web) and **chunking** basics: size, overlap, why boundaries matter. |
| 4 (45m) | **Introduction to RAG:** the problem it solves. **Typical RAG flow:** ingest → chunk → embed → store → retrieve → augment → generate. **Lab: build a simple retrieval pipeline** end-to-end over a small FS document set. |

**Lab deliverable:** `day_05/labs/` — persistent ChromaDB collection + a working baseline RAG Q&A script.
**Take-home:** Ingest a document set from your own domain into the pipeline.

---

### DAY 6 — Production-Grade RAG
**Maps to:** Session 6
**Tools:** LangChain, Azure OpenAI, ChromaDB, BM25, cross-encoder re-rankers, RAGAS

**Learning objectives**
- Build a RAG system that survives contact with real documents
- Diagnose retrieval failures rather than blaming the LLM
- Measure RAG quality with numbers, not vibes

**Running demo (the syllabus's HR-Policies progression, re-themed to FS policy documents):**
1. LLM **without** RAG → produce a hallucination on purpose
2. Basic RAG pipeline
3. Advanced retrieval: **Hybrid Search (Vector + BM25)** → **Cross-Encoder Reranking** → **Query Rewriting** → **Metadata Filtering**
4. Production evaluation

| Block | Content |
|---|---|
| 1 (60m) | **Document ingestion pipeline** at production scale: loaders, parsers, tables, OCR fallbacks, dedup, incremental refresh. **Chunking strategies:** fixed, recursive, semantic, document-structure-aware. **Aggressive chunking / high-recall design.** Step 1 & 2 of the demo. |
| 2 (55m) | **Query transformation & rewriting** (HyDE, multi-query, step-back). **Retriever vs Re-ranker** — the two-stage retrieval mental model. **Hybrid retrieval:** vector + BM25 fusion. Demo step 3. |
| 3 (55m) | **Lab:** participants upgrade their Day 5 pipeline to hybrid + reranked + metadata-filtered retrieval and A/B the answers against the baseline. |
| 4 (45m) | **Context window optimization.** **RAG latency breakdown:** embedding vs retrieval vs LLM. **Caching:** embedding cache, response cache, semantic cache. **RAG evaluation: RAGAS, Recall@k, Faithfulness, Answer Relevancy** — demo step 4. **→ Capstone Thread starts (20m): capstone brief issued.** |

**Lab deliverable:** `day_06/labs/` — advanced RAG pipeline + an evaluation report comparing baseline vs advanced.
**Take-home:** Run RAGAS on your own corpus; bring the worst-scoring question to Day 7.

---

### DAY 7 — Advanced RAG: Corrective, Adaptive, Graph & Agentic
**Maps to:** Session 7
**Tools:** LangChain, LangGraph (light), Azure OpenAI, a graph store

**Learning objectives**
- Choose the right RAG architecture for a given failure mode
- Reason about latency/accuracy/cost trade-offs explicitly
- Decide RAG vs fine-tuning with evidence

| Block | Content |
|---|---|
| 1 (60m) | **RAG types map.** **Naïve vs Advanced vs Agentic RAG.** **Multi-hop reasoning** and **query planning** — decomposing a question into sub-queries. Live: a question that single-shot RAG *cannot* answer, then solved with multi-hop. |
| 2 (55m) | **Corrective RAG (CRAG):** grade retrieved docs, fall back to web/other source. **Adaptive RAG with a router:** classify the query, pick the strategy. Live-coded. |
| 3 (55m) | **Knowledge graph integration & Graph RAG:** entities + relationships, when a graph beats a vector index (counterparty networks, ownership chains, KYC). Demo + lab. |
| 4 (45m) | **Trade-offs: latency, accuracy, cost.** **RAG vs fine-tuning — when to use which.** **Cost optimization strategies.** **Retrieval pipelines with fallback strategies.** **Guardrails & hallucination mitigation** (grounding checks, citation enforcement, refusal design). **Capstone Thread (20m): retrieval design for the capstone.** |

**Lab deliverable:** `day_07/labs/` — corrective RAG + adaptive router + a Graph RAG demo, plus a decision matrix.
**Take-home:** Pick one advanced pattern and justify it for your capstone.

---

### DAY 8 — Agentic AI Fundamentals & Multi-Agent Systems
**Maps to:** Session 8, plus the kickoff of Session 10
**Tools:** LangChain, CrewAI, AutoGen

**Learning objectives**
- State precisely what makes a system *agentic* rather than just a chained LLM call
- Give an agent tools and control what it is allowed to do
- Design a multi-agent system with clear roles and handoffs

| Block | Content |
|---|---|
| 1 (60m) | **Fundamentals of agents:** perceive → reason → plan → act → observe. Real-world FS use cases. **Agent lifecycle & planning.** ReAct explained and traced live. **Frameworks:** LangChain vs CrewAI vs AutoGen — introduction and honest comparison. |
| 2 (55m) | **Tools:** defining a tool, schemas/docstrings, **connecting to external APIs**. **Agent architectures: router vs autonomous** — and why routers are the safer default in production. **Lab: single-agent system — Travel Activity Planner with a Weather tool/agent.** |
| 3 (55m) | **Single-agent vs multi-agent.** **Collaboration models:** centralized (supervisor) vs decentralized (peer). **Communication protocols:** message passing vs shared memory/blackboard. **Lab: multi-agent Researcher → Summarizer → Critique** in CrewAI. |
| 4 (45m) | **State management:** stateless vs stateful agents. **Retry & failure handling:** timeouts, max-iterations, circuit breakers, human-in-the-loop escalation. **Custom Copilots** intro (Session 10) + **case-study kickoff: the Multi-Modal Travel Planner** — agent roster and architecture drawn together. **Capstone Thread (20m).** |

**Lab deliverable:** `day_08/labs/` — single-agent travel planner, CrewAI 3-agent pipeline, travel-planner architecture diagram.
**Take-home:** Add one new tool to your single agent and record where it fails.

---

### DAY 9 — Planning, MCP, Memory & Orchestration
**Maps to:** Session 9, Session 11, Session 10 build-out, and the RL portion of Session 12
**Tools:** Claude/MCP, LangGraph, CrewAI, Flowise, Azure AI Studio

**Learning objectives**
- Design goal-directed planning for autonomous agents
- Stand up an MCP server and connect an LLM to real tools and data
- Give agents memory that improves answers instead of inflating token bills
- Orchestrate a multi-agent workflow as an explicit state machine

| Block | Content |
|---|---|
| 1 (60m) | **Decision making & planning in agents:** goal setting, task decomposition. **Hierarchical vs reactive planning.** **Multi-agent strategies.** **Reinforcement loops in planning** — plus the Session 12 essentials: RL fundamentals, **RLHF**, reward systems, **hardcoded vs adaptive behaviour**. `[DISCUSS]` Group activity: design a reward system for a learning agent. |
| 2 (55m) | **MCP fundamentals.** MCP vs OpenAI function calling vs LangChain tools — what each solves. **MCP Server** and **MCP Client** anatomy. **Hands-on: set up an MCP server** exposing tools (APIs/functions), data sources (files/DBs), and services. Use cases: IDE agents, multi-tool orchestration. |
| 3 (55m) | **Memory architectures:** short-term vs long-term, **vector vs symbolic**, **episodic vs semantic**. **Memory compression & summarization.** **Implementing Agentic RAG.** Demo: memory in a customer-support agent. Lab: add memory to yesterday's agent and measure the response-quality delta. |
| 4 (45m) | **Orchestration: LangGraph fundamentals** (state machines, nodes, edges, conditional routing, checkpointing). Building agent graphs. **CrewAI orchestration** and **LangGraph vs CrewAI** compared. **Flowise** as the no-code option `[DEMO]`. **Resilient workflow design + observability.** **Lab: upgrade the Travel Planner with memory + LangGraph orchestration** (Planner, Budget, Explorer, QA). **Capstone Thread (20m).** |

**Lab deliverable:** `day_09/labs/` — a running MCP server, a memory-enabled agent, and the LangGraph-orchestrated travel planner.
**Take-home:** Rebuild one agent flow in Flowise or CrewAI and compare developer experience.

---

### DAY 10 — Deployment, Evaluation, Ethics & Capstone
**Maps to:** Session 12 (deployment), Session 13, Session 14
**Tools:** FastAPI, Streamlit, Hugging Face Spaces, LangSmith, OpenTelemetry

**Learning objectives**
- Ship an agent behind an API with a UI and observability
- Evaluate and debug an agent with metrics and traces
- Apply responsible-AI controls to an autonomous system
- Present a working multi-agent FS application

| Block | Content |
|---|---|
| 1 (60m) | **Deploying agentic systems.** Application structure: **API + Worker + Vector DB + caching layers.** **Hosting options:** cloud, serverless, embedded. **API deployment walk-through (FastAPI)** + **Streamlit UI** + Hugging Face Spaces. **Latency optimization basics.** **Monitoring & cost monitoring**, performance testing. **Observability with LangSmith / OpenTelemetry.** |
| 2 (55m) | **Agent evaluation & debugging.** Why it is hard. **Metrics:** task success, coherence, correctness, coverage, latency, cost. Logging & tracing. Manual vs automated. **LLM-as-a-judge**, human eval loops, benchmark datasets. **Hallucination detection** and **guardrail testing**. **Failure modes:** tool misuse, infinite loops, hallucinated tool calls, context overflow. **Activity: fix a deliberately broken agent from its LangSmith trace.** |
| 3 (55m) | **Ethics, Safety & Governance `[DISCUSS]`:** responsible AI; risks of autonomous agents (bias, hallucination, misuse); data privacy & consent; **designing a safety layer** (rate limiting, content filtering, PII redaction, approval gates); review of real-world agent failures. **Group debate: should AI agents make decisions independently?** — FS-regulatory framing. Then **capstone build time**. |
| 4 (45m) | **Capstone presentations & program close.** Each team demos the **AI Financial Advisor & Portfolio Assistant**, walks its architecture, shows evaluation numbers, and states what it would fix next. Feedback, learning-path guidance, close. |

---

## 5. The Capstone Thread — AI Financial Advisor & Portfolio Assistant
**Maps to:** Session 14
**Tools:** LangChain, LangGraph, FastAPI, Streamlit, Azure AI Studio

The capstone is **not** a Day-10 surprise. It is issued on Day 6 and built incrementally.

**Agents**
| Agent | Responsibility |
|---|---|
| Data Agent | Ingests bank statements / transaction data |
| Analysis Agent | Categorizes expenses, detects patterns |
| Risk Agent | Evaluates risk profile (conservative / moderate / aggressive) |
| Advisory Agent | Suggests investments & savings strategies |
| QA Agent | Answers user queries ("Can I afford a car loan?") |

**Orchestration:** Input → Data → Analysis → Risk → Advisory → Response, with a feedback loop for quality.

**Incremental schedule**
| Day | Capstone milestone |
|---|---|
| Day 6 | Brief issued; team formation; data sourcing (synthetic statements) |
| Day 7 | Retrieval design — what the QA Agent grounds against |
| Day 8 | Multi-agent architecture + data-flow diagram |
| Day 9 | Orchestration graph + memory design |
| Day 10 | Build, evaluate, deploy (FastAPI + Streamlit), present |

**Evaluation criteria:** evaluation dataset used, success metrics defined, faithfulness of QA answers,
graceful failure handling, deployment working end-to-end, clarity of the architecture story.

---

## 6. Proposed Repository Structure

Day folders `day_01` … `day_10` are created. Contents to follow:

```
202607271750-ey-agentic-ai-prof/
├── TRAINING-PLAN.md          <- this file
├── README.md                 <- participant-facing start here
├── SETUP.md                  <- environment, keys, installs (send before Day 1)
├── requirements.txt
├── .env.example
├── day_01/                    <- NLP Foundations & Data Ingestion
│   ├── README.md             <- agenda, objectives, timings
│   ├── slides/               <- teaching notes / deck source
│   ├── demos/                <- instructor live-coding scripts
│   ├── labs/                 <- participant exercises (+ starter code)
│   ├── solutions/            <- reference solutions
│   ├── data/                 <- datasets for the day
│   └── takehome.md
├── day_02/                    <- Deep Learning → Transformers → LLMs
├── day_03/                    <- GenAI, Prompting & Multi-Modal
├── day_04/                    <- OpenAI API & LangChain
├── day_05/                    <- Embeddings, Vector DBs & First RAG
├── day_06/                    <- Production-Grade RAG
├── day_07/                    <- Advanced RAG
├── day_08/                    <- Agentic AI Fundamentals & Multi-Agent
├── day_09/                    <- Planning, MCP, Memory & Orchestration
├── day_10/                   <- Deployment, Evaluation, Ethics & Capstone
└── capstone/
    ├── README.md             <- brief, teams, milestones, rubric
    ├── data/                 <- synthetic bank statements
    └── starter/              <- scaffold: agents, orchestrator, API, UI
```

Each day folder uses the same six-part shape so participants always know where to look.

---

## 7. Pre-Program Requirements

**Must have (per the syllabus)**
- Basic Python — variables, loops, functions
- Basic understanding of APIs — REST, JSON
- Basic data handling — CSV, text, JSON

**Good to have**
- Intro ML concepts; basic NLP (tokenization, embeddings); pandas & requests

**Not required**
- Deep learning expertise, advanced mathematics, prior LLM/agent experience

**Environment (must be ready before Day 1 — send `SETUP.md` a week ahead)**
- **Python 3.12 specifically** — *not* 3.13 or 3.14. gensim (needed for Word2Vec
  on Day 1) publishes no wheel for them and fails to compile against 3.14.
  This is verified, not theoretical — see the notes in `requirements.txt`.
- VS Code, Git
- `pip install -r requirements.txt` (versions are pinned; numpy/scipy/gensim
  must be upgraded together or not at all)
- `python -m spacy download en_core_web_sm` **and** `en_core_web_md`
  (the `md` model carries the word vectors Day 1 needs; `sm` has none)
- **API keys:** OpenRouter (required, from Day 3 — one key reaches Anthropic,
  OpenAI, Google and Meta models through an OpenAI-compatible endpoint),
  Langfuse public + secret keys (observability, from Day 3), Hugging Face token
  (optional, Day 2 — public models need none)

**Observability runs as a thread from Day 3, not just as a Day 10 topic.**
Every LLM call is traced to Langfuse via OpenTelemetry, so participants see
prompts, responses, token counts and cost from their very first API call. Days 1
and 2 are deliberately untraced: they run entirely on the local machine, where
reading the code is faster than reading a trace. Day 10 then covers observability
as a subject in its own right — what to measure, and how to debug from a trace.
- Azure AI Studio access for the multi-modal and Copilot demos (Day 3)
- Docker (optional, for Flowise on Day 9)
- No GPU needed — everything runs on CPU or against hosted APIs

---

## 8. Delivery Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Corporate network blocks API endpoints | Test on Day 0 from a participant machine; keep a proxy/hotspot fallback and cached responses for demos |
| API keys not provisioned in time | Instructor keeps a shared classroom key with a hard spend cap |
| Mixed Python skill levels | Day 1 Block 1 doubles as a levelling check; starter code is always provided so no one is blocked on syntax |
| Days 9–10 are the densest | Flowise, RLHF internals, and the voice demos are marked `[DEMO]`/`[DISCUSS]` and can be trimmed first if running late |
| Capstone scope creep | Scaffold provided in `capstone/starter/`; teams must ship 3 working agents, not 5 half-built ones |
| Azure AI Studio access limited to some participants | Day 3 multi-modal is instructor-demo by design; participants observe rather than provision |

---

## 9. Open Questions for the Instructor

1. **Datasets:** may we use EY/FS-realistic synthetic data throughout, or is there a preferred public FS dataset?
2. **Cloud:** is it OpenAI direct, Azure OpenAI, or both? This changes every code sample from Day 4 onward.
3. **Class size and machine setup:** individual laptops with admin rights, or a shared/locked-down environment?
4. **Capstone teams:** individual or teams of 3–4? Affects Day 10's presentation timing.
5. **Assessment:** is a formal score/certificate required, or is the capstone demo sufficient?
