# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 16 — BUSINESS USES OF LLMs IN FS
# ==============================================================================
#
#  WHY THIS FILE EXISTS
#     Everything so far has been "how does it work". This file is "what is it
#     FOR, and which parts of a bank should be nowhere near it". It closes
#     Day 2 and it is the bridge to the rest of the course, because every
#     use case below becomes something you build between Day 5 and Day 10.
#
#  THE ONE IDEA TO CARRY INTO EVERY CLIENT CONVERSATION
#     A language model is very good at TEXT and very bad at TRUTH.
#     So it belongs wherever the job is to read, rewrite, summarise, classify
#     or draft — and it does NOT belong where the job is to be arithmetically
#     correct, auditable, or legally accountable on its own.
#     File 13 proved the second half: a fluent, confident, wrong definition of
#     EMI, produced twice, two different ways.
#
#  THE SHAPE OF A GOOD FS USE CASE
#     1. The input is unstructured text nobody enjoys reading.
#     2. A human still signs the outcome.
#     3. Being wrong is recoverable, and detectably wrong.
#     Score a proposal against those three and most bad ideas fail on the third.
#
#  ABOUT THIS FILE
#     We score real FS use cases against those criteria, work out which
#     technique from Days 1 and 2 each one actually needs, size the value of
#     one of them, and then go carefully through the places an LLM must not be
#     the decision-maker.
#
#  NOTE: no API key, no network, no model downloads. This file is arithmetic
#        and judgement, which is the point — most of this job is not code.
# ==============================================================================

print("\n" + "=" * 78)                               # a divider line
print("  WHAT LANGUAGE MODELS ARE ACTUALLY FOR, IN A BANK")   # the title
print("=" * 78)                                      # a divider line


# ------------------------------------------------------------------------------
#  PART 1 — Score real use cases against the three criteria
# ------------------------------------------------------------------------------
#  Each use case is scored 0-3 on: is the input messy text, does a human still
#  sign it off, and is a mistake recoverable. A low total is not "hard" — it is
#  "wrong tool".
# ------------------------------------------------------------------------------
print("\n1) SCORING REAL USE CASES")                 # heading

#  (name, messy text input, human still signs, mistakes recoverable, day we build it)
USE_CASES = [
    ("Route incoming complaints",          3, 3, 3, "Day 8"),
    ("Summarise a call transcript",        3, 3, 3, "Day 4"),
    ("Answer 'where is my refund?'",       3, 2, 3, "Day 6"),
    ("Draft a KYC review note",            3, 3, 2, "Day 6"),
    ("Extract terms from a loan agreement", 3, 3, 2, "Day 7"),
    ("Explain a product to a customer",    2, 2, 2, "Day 6"),
    ("Search internal policy documents",   3, 3, 3, "Day 5"),
    ("Flag a transaction as suspicious",   1, 3, 1, "Day 8"),
    ("Approve or decline a loan",          0, 1, 0, "never"),
    ("Calculate a customer's interest",    0, 1, 0, "never"),
    ("Produce a regulatory return",        0, 1, 0, "never"),
]

print(f"   {'USE CASE':<38} {'TEXT':>5} {'HUMAN':>6} {'RECOV':>6} {'TOTAL':>6}  build")   # column titles
print("   " + "-" * 78)                              # a divider line
for name, text_score, human, recoverable, day in USE_CASES:   # walk through each use case
    total = text_score + human + recoverable         # add the three criteria
    print(f"   {name:<38} {text_score:>5} {human:>6} {recoverable:>6} {total:>6}  {day}")   # print the row

print("\n   >> Read the bottom three rows. They score zero on 'messy text' and")   # the pattern
print("      zero on 'recoverable', and the reason is the same in all three:")     # why they fail
print("      the input is NUMBERS and the output is a DECISION somebody is")       # numbers and decisions
print("      legally accountable for. That is a database and a rules engine.")     # the right tool
print("      A language model would make it slower, dearer and unauditable.")      # and worse in every way
print("   >> 'Flag a transaction as suspicious' scores in between, and that is")   # the interesting middle
print("      honest: an LLM can WRITE the case narrative for a human reviewer,")   # what it can do
print("      but the detection itself is a model built on numeric features.")      # what it cannot


# ------------------------------------------------------------------------------
#  PART 2 — Which technique does each job actually need?
# ------------------------------------------------------------------------------
#  Not every text problem needs a language model. Several of these were fully
#  solved on Day 1, for a tiny fraction of the cost.
# ------------------------------------------------------------------------------
print("\n2) THE CHEAPEST TECHNIQUE THAT ACTUALLY WORKS")   # heading

ROUTING = [
    ("Route complaints to a team",
     "Day 1 classifier (file 11)", "no LLM needed — cents, milliseconds, auditable"),
    ("Find the 10 angriest customers",
     "Day 1 sentiment (file 12)", "no LLM needed — but see its misranking limit"),
    ("Pull names, amounts, dates from a form",
     "Day 1 NER (file 13)", "no LLM needed — and it is faster"),
    ("Find the policy doc that answers a question",
     "embeddings + retrieval (Day 5)", "an LLM is optional here; retrieval is the hard part"),
    ("Summarise a 40-minute call",
     "an LLM", "genuinely needs one — there is no cheaper way"),
    ("Write a reply in the bank's tone of voice",
     "an LLM", "genuinely needs one"),
    ("Answer questions about our own documents",
     "retrieval + an LLM = RAG (Day 6)", "needs both, and the retrieval matters more"),
]
print(f"   {'JOB':<44} {'CHEAPEST THING THAT WORKS':<32}")   # column titles
print("   " + "-" * 78)                              # a divider line
for job, tool, _note in ROUTING:                     # walk through each job
    print(f"   {job:<44} {tool:<32}")                # print the row
print()                                              # a blank line
for job, _tool, note in ROUTING:                     # now the commentary
    print(f"   {job:<44} {note}")                    # what to notice

print("\n   >> Three of these seven were finished on Day 1 with scikit-learn.")   # the count
print("      If you reach for an LLM there you are paying per token, adding")     # what it costs you
print("      latency and giving up auditability — to do worse. 'Which is the")    # and getting less
print("      cheapest technique that works?' is a better first question than")     # the better question
print("      'which model should we use?'")          # the question people actually ask


# ------------------------------------------------------------------------------
#  PART 3 — Sizing one use case properly
# ------------------------------------------------------------------------------
#  A business case needs a number, so here is one worked end to end. Every input
#  is an assumption, clearly labelled, so a client can argue with the inputs
#  rather than with the conclusion.
# ------------------------------------------------------------------------------
print("\n3) SIZING ONE CASE — COMPLAINT ROUTING AND SUMMARY")   # heading

#  ASSUMPTIONS — replace every one of these with the client's own figures.
COMPLAINTS_PER_DAY = 50_000                          # ASSUMPTION: volume, matching file 15
MINUTES_SAVED_EACH = 1.5                             # ASSUMPTION: triage time saved per complaint
LOADED_HOURLY_COST = 900.0                           # ASSUMPTION: rupees per hour, fully loaded
WORKING_DAYS = 250                                   # ASSUMPTION: working days per year
LLM_COST_PER_MONTH_USD = 112.0                       # MEASURED in file 15 for gpt-4o-mini at this volume
USD_TO_INR = 88.0                                    # ASSUMPTION: exchange rate, moves daily

minutes_saved_year = COMPLAINTS_PER_DAY * MINUTES_SAVED_EACH * WORKING_DAYS   # total minutes saved
hours_saved_year = minutes_saved_year / 60           # convert to hours
value_year = hours_saved_year * LOADED_HOURLY_COST   # what those hours are worth
llm_cost_year = LLM_COST_PER_MONTH_USD * 12 * USD_TO_INR   # what the model costs for a year

print("   ASSUMPTIONS (argue with these, not with the answer)")   # be explicit
print(f"      complaints per day        : {COMPLAINTS_PER_DAY:,}")   # volume
print(f"      minutes saved per complaint: {MINUTES_SAVED_EACH}")     # the efficiency claim
print(f"      loaded cost per hour      : Rs.{LOADED_HOURLY_COST:,.0f}")   # the labour rate
print(f"      working days per year     : {WORKING_DAYS}")           # the calendar
print(f"      model cost per month      : ${LLM_COST_PER_MONTH_USD:,.0f}  (MEASURED in file 15)")   # the one real number
print()                                              # a blank line
print(f"   hours saved per year      : {hours_saved_year:,.0f}")     # the headline benefit
print(f"   value of those hours      : Rs.{value_year:,.0f}")        # in money
print(f"   model cost per year       : Rs.{llm_cost_year:,.0f}")     # what we pay
print(f"   ratio                     : {value_year/llm_cost_year:,.0f}x")   # the return

print("\n   >> The model is not the expensive part. It is nowhere near the")   # the real finding
print("      expensive part. Almost every failed LLM project failed on")       # what actually fails
print("      integration, change management and data access — never on the")   # the real risks
print("      token bill.")                           # which is what everyone budgets for
print("   >> So be suspicious of this arithmetic. The saving is real ONLY if")  # the honest caveat
print("      the freed time is actually redeployed. If those 1.5 minutes")      # the condition
print("      simply spread out across the same headcount, the bank has")        # what usually happens
print("      bought a nicer working day and no saving at all. Say that out")    # be honest about it
print("      loud in the meeting; it is the question the CFO will ask.")        # they will ask


# ------------------------------------------------------------------------------
#  PART 4 — The four ways FS deployments actually fail
# ------------------------------------------------------------------------------
print("\n4) HOW THESE PROJECTS FAIL")                # heading

for name, what, control in [
    ("HALLUCINATION",
     "confident, fluent, wrong — file 13 produced it twice on one banking term",
     "ground every answer in retrieved documents and cite them (Days 5-6)"),
    ("NO AUDIT TRAIL",
     "'why did it say that?' has no answer, which a regulator will not accept",
     "log prompt, retrieved context, response and model version (Day 10)"),
    ("PROMPT INJECTION",
     "text inside a customer's document instructs your model to misbehave",
     "never let retrieved text be treated as instructions (Days 7-8)"),
    ("SILENT DRIFT",
     "the vendor updates the model and your outputs change with no warning",
     "pin versions, keep an evaluation set, re-run it on every change (file 15)"),
]:
    print(f"   {name}")                              # the failure mode
    print(f"      what it is : {what}")              # what goes wrong
    print(f"      the control: {control}")           # and how it is managed

print("\n   >> Every one of these has a control, and every control is a topic")   # the reassurance
print("      later in this course. None of them is solved by choosing a")         # not a model choice
print("      better model.")                         # worth repeating


# ------------------------------------------------------------------------------
#  PART 5 — Where a language model must never be the decision-maker
# ------------------------------------------------------------------------------
print("\n5) THE RED LINES")                          # heading

for line in [
    "Credit decisions — a customer has a right to an explanation, and 'the "
    "model said so' is not one. Use interpretable models; an LLM may draft the "
    "letter AFTER a human decides.",
    "Any published number — capital ratios, regulatory returns, interest "
    "calculations. Arithmetic belongs in code that can be tested, not in a "
    "system that predicts plausible-looking digits.",
    "Anything a regulator can demand you reproduce exactly. Sampling makes the "
    "same prompt give different answers on different days.",
    "Final AML or sanctions decisions. An LLM can summarise the case for a "
    "human investigator; it cannot be the investigator.",
]:
    print(f"   - {line[:74]}")                       # the first line of the rule
    remaining = line[74:]                            # whatever is left
    while remaining:                                 # wrap the rest neatly
        print(f"     {remaining[:74]}")              # indented continuation
        remaining = remaining[74:]                   # move along
    print()                                          # a blank line between rules

print("   >> Notice the pattern: an LLM may DRAFT, SUMMARISE and EXPLAIN")   # what is always allowed
print("      around every one of these. It just may not DECIDE. That single")  # what is never allowed
print("      distinction will keep most FS projects on the right side of")     # the practical rule
print("      the line.")                             # and it is easy to remember


# ------------------------------------------------------------------------------
#  PART 6 — Where the rest of the course goes
# ------------------------------------------------------------------------------
print("\n6) WHAT YOU CAN BUILD AFTER TWO DAYS, AND WHAT COMES NEXT")   # heading

print("   ALREADY POSSIBLE with Days 1-2 alone:")    # what they can do today
for item in ["classify and route text", "score sentiment", "extract entities",
             "measure similarity between documents", "count tokens and predict cost"]:
    print(f"      - {item}")                         # each capability

print("\n   STILL MISSING, and which day supplies it:")   # what is not yet possible
for gap, day in [
    ("the model cannot see your documents", "Days 5-6 — retrieval and RAG"),
    ("the model cannot use tools or take actions", "Day 8 — agents"),
    ("the model has no memory between turns", "Day 9 — memory and orchestration"),
    ("you cannot yet tell whether it is any good", "Day 10 — evaluation"),
    ("you cannot see what it did in production", "Day 3 onwards — observability"),
]:
    print(f"      {gap:<44} -> {day}")               # the gap and its answer

print("\n   >> Tomorrow, Day 3, we make the first real API call and start")   # what happens next
print("      tracing it. From that point every LLM call in this course is")   # observability begins
print("      observable, because a call you cannot see is a call you cannot")  # why it matters
print("      debug, cost or defend.")                # three reasons


# ==============================================================================
#  KEY TAKEAWAY
#     Language models are for text, not for truth. Put them where the input is
#     messy prose, a human still signs the outcome, and a mistake is both
#     recoverable and detectable. Keep them away from arithmetic, from
#     decisions a customer can appeal, and from anything a regulator can
#     demand you reproduce exactly.
#     THE COMMERCIAL SURPRISE
#       The token bill is almost never what makes these projects fail, and it
#       is almost always the only thing that gets budgeted.
# ==============================================================================

# -> three of seven common "LLM" jobs were already solved on Day 1 without one
# -> the worked business case returns far more than the model costs — but only
#    if the freed time is genuinely redeployed, which is the CFO's first question
# -> hallucination, no audit trail, prompt injection and silent drift each have
#    a control, and none of them is fixed by choosing a better model
# -> an LLM may draft, summarise and explain around a decision. It may not decide.
