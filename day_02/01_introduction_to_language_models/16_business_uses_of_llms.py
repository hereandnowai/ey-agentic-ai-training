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

from lesson_data import (FS_FAILURES, RED_LINES, STILL_MISSING,   # every table this file needs, from the shared data file
                         TECHNIQUE_ROUTING, USE_CASES)


# ----------------------------------------------------------------------------
#  PART 1 — Score real use cases
# ----------------------------------------------------------------------------
#  Each scored 0-3 on: messy text input, human still signs, mistake
#  recoverable. A low total is not "hard" — it is "wrong tool".
print("\n1) SCORING REAL USE CASES")   # a heading for the scoring table
print(f"   {'USE CASE':<38}{'TEXT':>5}{'HUMAN':>7}{'RECOV':>7}{'TOTAL':>7}  BUILD")   # column headings for the table below
for name, text, human, recoverable, day in USE_CASES:   # go through the ten banking jobs
    print(f"   {name:<38}{text:>5}{human:>7}{recoverable:>7}"   # print the job, its three scores, the total, and where we build it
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
print("\n2) THE CHEAPEST THING THAT WORKS")   # a heading for the technique-matching table
print(f"   {'JOB':<38}CHEAPEST TOOL")   # column headings for the table below
for job, tool, _note in TECHNIQUE_ROUTING:   # go through the seven jobs
    print(f"   {job:<38}{tool}")   # print the job and the cheapest tool that actually solves it
print()   # a blank line, to separate the table from the notes
for job, _tool, note in TECHNIQUE_ROUTING:   # go through the same seven jobs again
    print(f"   {job:<38}{note}")   # print the note explaining why that tool is enough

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

hours = COMPLAINTS_PER_DAY * MINUTES_SAVED * WORKING_DAYS / 60   # total hours saved in a year, converting minutes to hours
value = hours * HOURLY_COST   # what those hours are worth at the assumed rate
cost = MODEL_COST_USD * 12 * USD_TO_INR   # what the model costs for a year, converted into rupees

print("\n3) SIZING COMPLAINT ROUTING")   # a heading for the business case
print(f"   hours saved per year: {hours:,.0f}")   # print the hours saved
print(f"   value of those hours: Rs.{value:,.0f}")   # print what they are worth
print(f"   model cost per year : Rs.{cost:,.0f}")   # print what the model costs
print(f"   ratio               : {value / cost:,.0f}x")   # print the ratio between the two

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
print("\n4) HOW THEY FAIL, AND THE CONTROL FOR EACH")   # a heading for the failure modes
for name, what, control in FS_FAILURES:   # go through the four ways these projects fail
    print(f"   {name}")   # print the name of this failure
    print(f"      what : {what}")   # print what actually goes wrong
    print(f"      fix  : {control}")   # print the control that manages it

#  Every one has a control, and every control is a topic later in this course.
#  None of them is solved by choosing a better model.


# ----------------------------------------------------------------------------
#  PART 5 — The red lines
# ----------------------------------------------------------------------------
print("\n5) WHERE AN LLM MUST NEVER DECIDE")   # a heading for the red lines
for line in RED_LINES:   # go through the four rules
    words, current = line.split(), "   - "   # split the rule into words, and start the first line with a dash
    for word in words:                     # wrap neatly at the margin
        if len(current) + len(word) > 74:   # this word would push the line past the margin
            print(current)   # so print the line we have built so far
            current = "     " + word   # and start a fresh, indented line with this word
        else:   # the word still fits
            current += (" " if current.strip() else "") + word   # so add it to the line we are building
    print(current)   # print whatever is left over at the end
    print()   # a blank line between rules

#  NOTICE THE PATTERN. An LLM may DRAFT, SUMMARISE and EXPLAIN around every
#  one of these. It just may not DECIDE. That single distinction keeps most FS
#  projects on the right side of the line.


# ----------------------------------------------------------------------------
#  PART 6 — What you can build now, and what comes next
# ----------------------------------------------------------------------------
print("\n6) AFTER TWO DAYS YOU CAN ALREADY:")   # a heading for what two days already enable
for item in ["classify and route text", "score sentiment", "extract entities",   # five things the class can now do
             "measure similarity between documents", "predict token cost"]:
    print(f"   - {item}")   # print each one as a bullet

print("\n   STILL MISSING, and where it arrives:")   # a heading for what is still missing
for gap, day in STILL_MISSING:   # go through the five gaps
    print(f"   {gap:<42} -> {day}")   # print the gap and which day fills it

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
