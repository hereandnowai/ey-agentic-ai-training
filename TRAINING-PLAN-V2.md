# Training Plan v2 — Days 2 to 10

**Supersedes [TRAINING-PLAN.md](TRAINING-PLAN.md) for Days 2 onwards.**
Day 1 was delivered on 28 July 2026 and the original plan did not survive
contact with the classroom. This version is built from what actually happened.

---

## 1. What we learned on Day 1

| | |
|---|---:|
| Files planned for the session | 19 |
| Files actually covered | **4** |
| Lines of code typed and explained | **115** |
| Measured pace | **29 lines per hour** |
| Of those 115 lines, taught nothing | 17 |

The four covered were tokenization, stemming, lemmatization and vectorization.
Stop words, linguistic analysis and similarity were skipped — the instructor
jumped straight to the file that led somewhere.

**The instructor talks and types every line himself.** Learners watch. So the
constraint is his typing and explaining speed, and the unit that matters is
**lines of code**, not files.

### The audience, stated plainly

- Hardcore **Java** developers and **testers**
- **No Python.** None.
- **No AI background.** None.
- They came to **build something with agentic AI** — not to study deep learning

### The consequence

Day 2 as currently written is 1,051 lines of code. At the measured pace that is
**9.1 sessions**. The remaining nine days hold nine sessions in total. The old
plan cannot reach the agent material at all, which is the only part the audience
actually came for.

---

## 2. The budget

> **~115 lines of code per 4-hour session. Treat it as a hard ceiling.**

Nine sessions remain, so **roughly 1,000 lines of code for all of Days 2–10**,
including the capstone.

### Design rules that follow

1. **No boilerplate in lesson files.** Imports, warning suppression, seeds and
   datasets move to a `common.py` per day. On Day 1, 15% of everything typed
   taught nothing; on Day 2's files it is worse. Every typed line must be
   substance.
2. **3–4 files per session, 25–40 substance lines each.**
3. **Output-heavy, code-light.** Printing a large table is free. Typing is not.
   Ten lines that produce forty lines of output beat forty lines of code.
4. **Comments carry the teaching**, because they are read aloud while typing.
   Keep them; they cost nothing at the keyboard.
5. **Demote, never delete.** The syllabus is a client contract. Material that
   moves to instructor-demo is still covered — the detailed files stay in the
   repo as reference for anyone who wants them.

---

## 3. The through-line: one project that grows

A **bank customer-support assistant**, gaining one capability per session.

    Day 2   it answers from a model
    Day 3   it answers reliably, and refuses to invent
    Day 4   it is wired together properly
    Day 5   it can find the right document
    Day 6   it answers FROM the bank's documents
    Day 7   it retrieves well enough to trust
    Day 8   it can take actions
    Day 9   several of them cooperate, and it remembers
    Day 10  it is evaluated, governed, and presented

Testers and Java developers learn by changing something and watching it break.
One codebase that grows suits them far better than 19 unconnected demos.

---

## 4. Days 2 to 10

Each session: 3 files, ~115 lines total.

### DAY 2 — Python, and your first LLM call
*Covers PDF session 2. Foundations become demo; the API call moves forward.*

| File | ~lines | What it does |
|---|---:|---|
| `01_python_for_java_developers.py` | 45 | Only the constructs our files use, each beside its Java equivalent |
| `02_what_an_llm_actually_is.py` | 35 | Tokens, cost, and why it invents things. Demo-led, no maths |
| `03_your_first_api_call.py` | 35 | They call a model, see the tokens, see the bill |

**The deviation to flag:** the Python primer is not in the PDF. They cannot type
a language they have never seen, and without it every later day pays the tax —
it will look like "the AI is hard" when it is "the syntax is unfamiliar".

**Demoted to instructor demo:** neurons, RNN, LSTM, GAN, transformer internals,
self-attention, encoder/decoder. The existing 16 files remain as reference, and
`day_01/.../19_all_concepts_in_one_file.py` already recaps Day 1 in 15 seconds.

**They leave having called a model.** After two sessions of theory, that matters.

### DAY 3 — Making it behave
*PDF session 3.* Prompts and prompt patterns · temperature, top-p and what they
actually change · hallucination, measured on a banking term, and the controls.

### DAY 4 — Wiring it together
*PDF session 4.* Why a framework at all · LangChain basics: prompt, model,
parser · structured output a Java developer can trust.

### DAY 5 — Finding the right document
*PDF session 5.* Embeddings as a map (Day 1 file 08, reused not rebuilt) · a
vector store with the bank's documents · retrieval, and where it misses.

### DAY 6 — Answering from your own documents
*PDF session 6.* RAG end to end · chunking, and why it decides everything ·
citing sources so an answer can be checked.

### DAY 7 — Retrieval you can trust
*PDF session 7.* Hybrid search (Day 1's TF-IDF earns its keep) · re-ranking ·
evaluating retrieval rather than guessing.

### DAY 8 — Giving it hands
*PDF session 8.* What makes an agent different from a chatbot · tools, and
letting the model call them · the agent loop, and when to stop it.

### DAY 9 — Many agents, memory, orchestration
*PDF sessions 9 and 11.* Multi-agent with CrewAI · memory across turns ·
LangGraph for control. **Heavy — expect to demo MCP and Flowise rather than
build them.**

### DAY 10 — Judge it, govern it, ship it
*PDF sessions 10, 12, 13, 14.* Evaluating an agent · observability and cost in
production · ethics, red lines and what an LLM must never decide · capstone
presentations.

---

## 5. Risks

| Risk | Mitigation |
|---|---|
| Python is still the bottleneck after Day 2 | Keep a Java-to-Python crib sheet open all course; reuse the same constructs rather than introducing new ones |
| Days 9 and 10 carry four PDF sessions between them | Mark MCP, Flowise and Azure Studio as `[DEMO]` from the outset, not on the day |
| 115 lines proves optimistic once API latency is in the room | Each session's third file is the one designed to be dropped |
| Client notices the Python primer is not in the PDF | Offer it as pre-work rather than session time |

---

## 6. What is NOT changing

- Python 3.12, `uv`, OpenRouter, private repo, no committed secrets
- British spelling, FS framing throughout
- **Verify by running.** Every file executes cleanly, and the printed output is
  read and checked against the narration before it is called done
- Days 1 and 2's existing files stay in the repo as reference material
