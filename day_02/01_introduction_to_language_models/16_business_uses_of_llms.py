# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 16 — BUSINESS USES IN FS
# ============================================================================
#
#  WHY THIS FILE EXISTS
#     Everything so far has been "how does it work". This is "what is it FOR,
#     and which parts of a bank should be nowhere near it". It closes Day 2
#     and bridges to the rest of the course, because every use case below
#     becomes something you build between Day 5 and Day 10.
#
#  THE ONE IDEA FOR EVERY CLIENT CONVERSATION
#     A language model is very good at TEXT and very bad at TRUTH.
#     So it belongs where the job is to read, rewrite, summarise, classify or
#     draft — and NOT where the job is to be arithmetically correct,
#     auditable, or legally accountable on its own.
#     File 13 proved the second half: a fluent, confident, wrong definition of
#     EMI, produced twice, two different ways, in one run.
#
#  THE SHAPE OF A GOOD FS USE CASE
#     1. the input is unstructured text nobody enjoys reading
#     2. a human still signs the outcome
#     3. being wrong is recoverable, and detectably wrong
#     Score a proposal against those three and most bad ideas fail on the third.
#
#  ABOUT THIS FILE
#     Score real use cases, work out which technique each one actually needs,
#     size one properly, then go through the places an LLM must not decide.
#
#  NO API KEY, no network, no downloads. This file is arithmetic and
#  judgement, which is the point — most of this job is not code.
# ============================================================================

from lesson_data import (FS_FAILURES, RED_LINES, STILL_MISSING,
                         TECHNIQUE_ROUTING, USE_CASES)


# ----------------------------------------------------------------------------
#  PART 1 — Score real use cases
# ----------------------------------------------------------------------------
#  Each scored 0-3 on: messy text input, human still signs, mistake
#  recoverable. A low total is not "hard" — it is "wrong tool".
print("\n1) SCORING REAL USE CASES")
print(f"   {'USE CASE':<38}{'TEXT':>5}{'HUMAN':>7}{'RECOV':>7}{'TOTAL':>7}  BUILD")
for name, text, human, recoverable, day in USE_CASES:
    print(f"   {name:<38}{text:>5}{human:>7}{recoverable:>7}"
          f"{text + human + recoverable:>7}  {day}")

#  READ THE BOTTOM THREE ROWS. They score zero on "messy text" and zero on
#  "recoverable", for the same reason in all three: the input is NUMBERS and
#  the output is a DECISION somebody is legally accountable for. That is a
#  database and a rules engine. A language model would make it slower, dearer
#  and unauditable.
#
#  "Flag a transaction as suspicious" scores in between, and that is honest.
#  An LLM can WRITE the case narrative for a human reviewer; the detection
#  itself is a model built on numeric features.


# ----------------------------------------------------------------------------
#  PART 2 — The cheapest technique that actually works
# ----------------------------------------------------------------------------
print("\n2) THE CHEAPEST THING THAT WORKS")
print(f"   {'JOB':<38}CHEAPEST TOOL")
for job, tool, _note in TECHNIQUE_ROUTING:
    print(f"   {job:<38}{tool}")
print()
for job, _tool, note in TECHNIQUE_ROUTING:
    print(f"   {job:<38}{note}")

#  THREE OF THESE SEVEN WERE FINISHED ON DAY 1 with scikit-learn. Reach for an
#  LLM there and you are paying per token, adding latency and giving up
#  auditability — to do the job worse.
#  "Which is the cheapest technique that works?" is a better first question
#  than "which model should we use?"


# ----------------------------------------------------------------------------
#  PART 3 — Sizing one case properly
# ----------------------------------------------------------------------------
#  Every input below is an ASSUMPTION, clearly labelled, so a client can argue
#  with the inputs rather than with the conclusion.
COMPLAINTS_PER_DAY = 50_000                # ASSUMPTION, matching file 15
MINUTES_SAVED = 1.5                        # ASSUMPTION: triage time per complaint
HOURLY_COST = 900.0                        # ASSUMPTION: rupees, fully loaded
WORKING_DAYS = 250                         # ASSUMPTION
MODEL_COST_USD = 112.0                     # MEASURED in file 15
USD_TO_INR = 88.0                          # ASSUMPTION: moves daily

hours = COMPLAINTS_PER_DAY * MINUTES_SAVED * WORKING_DAYS / 60
value = hours * HOURLY_COST
cost = MODEL_COST_USD * 12 * USD_TO_INR

print("\n3) SIZING COMPLAINT ROUTING")
print(f"   hours saved per year: {hours:,.0f}")
print(f"   value of those hours: Rs.{value:,.0f}")
print(f"   model cost per year : Rs.{cost:,.0f}")
print(f"   ratio               : {value / cost:,.0f}x")

#  The model is not the expensive part. It is nowhere near it. Almost every
#  failed LLM project failed on integration, change management and data
#  access — never on the token bill.
#
#  SO BE SUSPICIOUS OF THIS ARITHMETIC. The saving is real ONLY if the freed
#  time is actually redeployed. If those 1.5 minutes simply spread out across
#  the same headcount, the bank has bought a nicer working day and no saving
#  at all. Say that out loud in the meeting — it is the CFO's first question.


# ----------------------------------------------------------------------------
#  PART 4 — How these projects fail
# ----------------------------------------------------------------------------
print("\n4) HOW THEY FAIL, AND THE CONTROL FOR EACH")
for name, what, control in FS_FAILURES:
    print(f"   {name}")
    print(f"      what : {what}")
    print(f"      fix  : {control}")

#  Every one has a control, and every control is a topic later in this course.
#  None of them is solved by choosing a better model.


# ----------------------------------------------------------------------------
#  PART 5 — The red lines
# ----------------------------------------------------------------------------
print("\n5) WHERE AN LLM MUST NEVER DECIDE")
for line in RED_LINES:
    words, current = line.split(), "   - "
    for word in words:                     # wrap neatly at the margin
        if len(current) + len(word) > 74:
            print(current)
            current = "     " + word
        else:
            current += (" " if current.strip() else "") + word
    print(current)
    print()

#  NOTICE THE PATTERN. An LLM may DRAFT, SUMMARISE and EXPLAIN around every
#  one of these. It just may not DECIDE. That single distinction keeps most FS
#  projects on the right side of the line.


# ----------------------------------------------------------------------------
#  PART 6 — What you can build now, and what comes next
# ----------------------------------------------------------------------------
print("\n6) AFTER TWO DAYS YOU CAN ALREADY:")
for item in ["classify and route text", "score sentiment", "extract entities",
             "measure similarity between documents", "predict token cost"]:
    print(f"   - {item}")

print("\n   STILL MISSING, and where it arrives:")
for gap, day in STILL_MISSING:
    print(f"   {gap:<42} -> {day}")

#  Tomorrow, Day 3, we make the first real API call and start tracing it. From
#  that point every LLM call in this course is observable — because a call you
#  cannot see is a call you cannot debug, cost or defend.


# ============================================================================
#  KEY TAKEAWAY
#     Language models are for TEXT, not for TRUTH. Put them where the input is
#     messy prose, a human still signs, and a mistake is both recoverable and
#     detectable. Keep them away from arithmetic, from decisions a customer
#     can appeal, and from anything a regulator can demand you reproduce.
#     THE COMMERCIAL SURPRISE: the token bill is almost never what makes these
#     projects fail, and it is almost always the only thing that gets budgeted.
# ============================================================================

# -> three of seven common "LLM" jobs were already solved on Day 1 without one
# -> the worked case returns far more than the model costs — but only if the
#    freed time is genuinely redeployed, which is the CFO's first question
# -> hallucination, no audit trail, prompt injection and silent drift each
#    have a control, and none is fixed by choosing a better model
# -> an LLM may draft, summarise and explain around a decision. Not decide it.
