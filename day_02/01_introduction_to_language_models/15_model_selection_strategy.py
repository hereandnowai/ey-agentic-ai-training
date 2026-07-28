# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 15 — MODEL SELECTION STRATEGY
# ==============================================================================
#
#  THE QUESTION
#     There are hundreds of models. Which one do you use? "The best one" is not
#     an answer, because best at what, at what price, answering how fast, and
#     hosted where?
#
#  THE THREE AXES — AND YOU ONLY GET TO PICK TWO
#     COST     — you pay per token, on every single request, forever (file 11).
#     LATENCY  — how long the customer waits. In a chat window this IS quality.
#     QUALITY  — how often the answer is good enough for the job.
#     A fourth constraint sits above all three in financial services:
#     RESIDENCY — is this data allowed to leave the building at all? That one
#     is not a trade-off. It is a gate, and it is usually decided by someone
#     who does not attend your architecture meetings.
#
#  THE MISTAKE THIS FILE EXISTS TO PREVENT
#     Teams pick the strongest model on day one because it makes the demo work,
#     and never revisit it. The demo runs a hundred times. Production runs a
#     hundred thousand times a day. We are going to put real numbers on that
#     difference, using live prices fetched while you watch.
#
#  ABOUT THIS FILE
#     We fetch today's real prices from OpenRouter, count the real tokens in a
#     real banking prompt, and turn the two into a monthly bill. Then we find
#     the volume at which self-hosting becomes cheaper, and finish with a
#     selection procedure you can run in front of a client.
#
#  NOTE: no API key needed. OpenRouter's model catalogue is public. If the
#        network is unavailable the file falls back to prices captured on
#        2026-07-28 and says so clearly.
# ==============================================================================

import json                                          # for reading the price list, which arrives as JSON
import urllib.request                                # for fetching it, using only the standard library
import urllib.error                                  # so we can catch network failures politely

import tiktoken                                      # the token counter from Day 1 file 17

CATALOGUE_URL = "https://openrouter.ai/api/v1/models"   # OpenRouter's public list of every model it serves

#  Captured from the live endpoint on 2026-07-28 so this file still teaches when
#  the network is blocked. Prices are US dollars per MILLION tokens.
FALLBACK = {
    "anthropic/claude-sonnet-4.5":      (3.000, 15.000, 1_000_000),
    "anthropic/claude-haiku-4.5":       (1.000,  5.000,   200_000),
    "openai/gpt-4o":                    (2.500, 10.000,   128_000),
    "openai/gpt-4o-mini":               (0.150,  0.600,   128_000),
    "meta-llama/llama-3.1-8b-instruct": (0.050,  0.080,   131_072),
    "qwen/qwen-2.5-7b-instruct":        (0.040,  0.100,    32_768),
}
FALLBACK_DATE = "2026-07-28"                         # when those numbers were true

print("\n" + "=" * 78)                               # a divider line
print("  MODEL SELECTION — WITH TODAY'S REAL PRICES")   # the title
print("=" * 78)                                      # a divider line


# ------------------------------------------------------------------------------
#  PART 1 — Fetch the live price list
# ------------------------------------------------------------------------------
print("\n1) FETCHING TODAY'S PRICES")                # heading

prices = {}                                          # will hold model id -> (input price, output price, context)
live = False                                         # did we manage to fetch live data?

try:                                                 # the network might be blocked in a corporate classroom
    with urllib.request.urlopen(CATALOGUE_URL, timeout=25) as response:   # ask OpenRouter for its catalogue
        catalogue = json.loads(response.read())["data"]   # read the list of models
    by_id = {m["id"]: m for m in catalogue}          # index it so we can look models up
    for model_id in FALLBACK:                        # for each model we want to compare
        entry = by_id.get(model_id)                  # is it still in the catalogue?
        if entry:                                    # if the id still exists
            prices[model_id] = (                     # record today's real numbers
                float(entry["pricing"]["prompt"]) * 1e6,       # dollars per million input tokens
                float(entry["pricing"]["completion"]) * 1e6,   # dollars per million output tokens
                int(entry["context_length"]),                  # how much text it can read at once
            )
    live = True                                      # we got real data
    print(f"   fetched {len(catalogue):,} models from OpenRouter")   # how big the catalogue is
    print(f"   matched {len(prices)} of our {len(FALLBACK)} comparison models")   # how many we found
    missing = set(FALLBACK) - set(prices)            # which ones have disappeared
    if missing:                                      # if any have gone
        print(f"   no longer listed: {sorted(missing)}")   # name them
        print("   >> Model ids are RETIRED without notice. Any code that hard-codes")   # the lesson
        print("      one will break. Look the id up at call time.")   # what to do instead
except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:   # any failure at all
    print(f"   could not reach OpenRouter ({type(e).__name__}) — using cached prices")   # say so honestly
    print(f"   these were true on {FALLBACK_DATE} and will have moved since")   # and warn about staleness

if not prices:                                       # if nothing was fetched, fall back entirely
    prices = dict(FALLBACK)                          # use the captured numbers
    live = False                                     # and remember they are not live

source = "LIVE, fetched just now" if live else f"CACHED from {FALLBACK_DATE}"   # label for the tables below
print(f"   price source: {source}")                  # so nobody mistakes cached for live


# ------------------------------------------------------------------------------
#  PART 2 — Count the tokens in a REAL request
# ------------------------------------------------------------------------------
#  You are billed per token, so a cost estimate starts by counting tokens — not
#  by guessing. This is exactly the tiktoken tool from Day 1 file 17.
# ------------------------------------------------------------------------------
print("\n2) COUNTING THE TOKENS IN ONE REAL REQUEST")   # heading

SYSTEM_PROMPT = (                                    # the instructions we send on every single request
    "You are a customer service assistant for a retail bank. Read the customer "
    "complaint below and reply with: (1) the team it should be routed to, from "
    "CARD, LOAN, FRAUD or OTHER; (2) an urgency from 1 to 5; (3) a one-sentence "
    "summary. Be concise and never invent account details."
)
CUSTOMER_MESSAGE = (                                 # a realistic complaint
    "I have been trying to reach someone for three days. My card was declined "
    "at a petrol station on the 14th even though I had money in the account, "
    "and now I can see two charges of Rs.2,400 that I did not make. Please "
    "block the card and tell me how I get the money back."
)
TYPICAL_REPLY_TOKENS = 90                            # a short structured reply, measured from similar tasks

encoder = tiktoken.get_encoding("cl100k_base")       # the tokenizer from Day 1 file 17
system_tokens = len(encoder.encode(SYSTEM_PROMPT))   # count the instructions
message_tokens = len(encoder.encode(CUSTOMER_MESSAGE))   # count the customer's text
input_tokens = system_tokens + message_tokens        # what we send, in total

print(f"   system prompt   : {system_tokens:>4} tokens  (sent on EVERY request)")   # the fixed overhead
print(f"   customer message: {message_tokens:>4} tokens")   # the variable part
print(f"   INPUT TOTAL     : {input_tokens:>4} tokens")     # the total we pay for as input
print(f"   expected reply  : {TYPICAL_REPLY_TOKENS:>4} tokens (output is billed at a higher rate)")   # output
print("   >> Notice the system prompt is a fixed cost paid on every request.")   # an easy saving
print("      Trimming it by 100 tokens saves 100 tokens a million times over.")   # the leverage


# ------------------------------------------------------------------------------
#  PART 3 — Turn tokens into a monthly bill
# ------------------------------------------------------------------------------
print("\n3) WHAT ONE MONTH COSTS")                   # heading

REQUESTS_PER_DAY = 50_000                            # a mid-sized bank's complaint volume
DAYS = 30                                            # a month
monthly_requests = REQUESTS_PER_DAY * DAYS           # total requests in the month

print(f"   assumption: {REQUESTS_PER_DAY:,} complaints/day = {monthly_requests:,} requests/month")   # state it
print(f"   price source: {source}\n")                # remind them where prices came from

print(f"   {'MODEL':<34} {'IN $/M':>8} {'OUT $/M':>8} {'PER 1K REQ':>11} {'PER MONTH':>12}")   # column titles
print("   " + "-" * 78)                              # a divider line

rows = []                                            # collect the results so we can reuse them
for model_id, (in_price, out_price, _ctx) in sorted(prices.items(), key=lambda kv: -kv[1][0]):   # dearest first
    cost_one = (input_tokens / 1e6) * in_price + (TYPICAL_REPLY_TOKENS / 1e6) * out_price   # cost of one request
    rows.append((model_id, cost_one))                # remember it
    print(f"   {model_id:<34} {in_price:>8.3f} {out_price:>8.3f} "   # the two prices
          f"{cost_one*1000:>10.2f}$ {cost_one*monthly_requests:>11,.0f}$")   # per 1000, and per month

cheapest = min(rows, key=lambda r: r[1])             # the cheapest option we priced
dearest = max(rows, key=lambda r: r[1])              # the most expensive
print("   " + "-" * 78)                              # a divider line
print(f"   >> Same task, same prompt, same volume: {dearest[0]} costs")   # the comparison
print(f"      {dearest[1]/cheapest[1]:.0f}x what {cheapest[0]} costs.")   # the measured multiple
print(f"      That is ${dearest[1]*monthly_requests:,.0f} versus ${cheapest[1]*monthly_requests:,.0f} a month.")   # in money
print("   >> Nobody notices this in a demo of ten requests. Everybody notices")   # why it gets missed
print("      it in the quarterly review.")           # when it surfaces


# ------------------------------------------------------------------------------
#  PART 4 — When does self-hosting win?
# ------------------------------------------------------------------------------
#  An API costs money per request and nothing when idle. Your own GPU costs the
#  same every hour whether you use it or not. So there is always a break-even
#  volume, and the only question is which side of it you are on.
# ------------------------------------------------------------------------------
print("\n4) API vs SELF-HOSTING — FINDING THE BREAK-EVEN")   # heading

#  This rate is the ONE number in this file you must replace with your own.
#  Cloud GPU pricing varies by region, provider and commitment, so we state the
#  assumption openly rather than pretending there is a single right answer.
GPU_DOLLARS_PER_HOUR = 1.20                          # ASSUMPTION: one mid-range cloud GPU, on demand
GPU_COUNT = 2                                        # two, so one can fail without an outage
gpu_monthly = GPU_DOLLARS_PER_HOUR * GPU_COUNT * 24 * 30   # what that costs for a month, always on

print(f"   ASSUMED cost of self-hosting: {GPU_COUNT} GPUs x ${GPU_DOLLARS_PER_HOUR}/hour")   # state the assumption
print(f"   = ${gpu_monthly:,.0f} per month, fixed, whether you use it or not")   # the fixed cost
print("   >> Replace that rate with your own cloud bill before quoting anyone.")   # be honest about it
print("      It is an assumption, not a measurement.\n")   # clearly labelled

print(f"   {'MODEL (via API)':<34} {'PER REQUEST':>12} {'BREAK-EVEN / MONTH':>20}")   # column titles
print("   " + "-" * 70)                              # a divider line
for model_id, cost_one in sorted(rows, key=lambda r: -r[1]):   # dearest first
    break_even = gpu_monthly / cost_one              # how many requests before the GPU is cheaper
    verdict = "self-host" if monthly_requests > break_even else "stay on the API"   # which side are we on
    print(f"   {model_id:<34} {cost_one:>11.5f}$ {break_even:>15,.0f} req   {verdict}")   # the row

print("\n   >> Read the break-even column against our 1,500,000 requests/month.")   # how to use it
print("      For the expensive models we are far past it, so owning hardware")   # the expensive end
print("      would be cheaper. For the cheap models we would need many times")   # the cheap end
print("      our volume before a GPU pays for itself.")   # the conclusion
print("   >> BUT the arithmetic is not the whole decision. Self-hosting adds")   # the honest caveat
print("      an on-call rota, a patching schedule, capacity planning and a")     # the hidden costs
print("      model-upgrade project every few months. Those are salaries, and")   # they are not free
print("      they do not appear in any of these columns.")   # which is why the sums mislead


# ------------------------------------------------------------------------------
#  PART 5 — The procedure
# ------------------------------------------------------------------------------
print("\n5) HOW TO ACTUALLY CHOOSE — IN THIS ORDER")   # heading

steps = [                                            # the order matters more than the list
    ("1 RESIDENCY",
     "May this data leave our network? If no, you are self-hosting. Stop here "
     "and choose from open-weight models only."),
    ("2 CONTEXT",
     "Does the longest realistic input fit? A 512-token model cannot read a "
     "loan agreement (file 14). This is pass/fail, not a preference."),
    ("3 BUILD AN EVALUATION SET",
     "50-200 real examples from YOUR data with known right answers. Without "
     "this every later step is opinion."),
    ("4 START WITH THE CHEAPEST CREDIBLE MODEL",
     "Measure it against the set. Very often it passes and you are finished."),
    ("5 ESCALATE ONLY ON FAILURE",
     "Move up a tier only where the cheap model measurably failed. Route by "
     "difficulty: the cheap model for the easy 90%, the strong one for the rest."),
    ("6 RE-MEASURE QUARTERLY",
     "Prices fall, models are retired, better small models ship. Today's "
     "correct answer expires."),
]
for name, what in steps:                             # walk through the procedure
    print(f"   {name}")                              # the step
    print(f"      {what}")                           # what it means

print("\n   >> Step 3 is the one teams skip, and skipping it makes steps 4 to 6")   # the critical step
print("      impossible. Without an evaluation set, 'is the cheap model good")      # you cannot decide
print("      enough?' has no answer and the argument is won by whoever is most")    # so opinion wins
print("      senior in the room.")                   # which is not engineering


# ------------------------------------------------------------------------------
#  PART 6 — Where these numbers mislead
# ------------------------------------------------------------------------------
print("\n6) THE HONEST CAVEATS")                     # heading

for headline, detail in [                            # what the arithmetic above does not capture
    ("Cheap models can cost more",
     "if a weak model needs three attempts, or a longer prompt with more "
     "examples, its real cost per SUCCESS may exceed the strong model's."),
    ("Output tokens cost several times input tokens",
     "look at the two price columns. A verbose model is expensive twice over: "
     "more tokens, at the higher rate. 'Be concise' is a cost control."),
    ("Latency is not in any column here",
     "and in a live chat it decides whether the feature is used at all."),
    ("Published prices are list prices",
     "committed-use discounts, cached input pricing and batch endpoints can "
     "change the ranking entirely."),
    ("Quality is task-specific",
     "a public leaderboard is not evidence about your complaints. Only your "
     "evaluation set is."),
]:
    print(f"   {headline}")                          # the caveat
    print(f"      {detail}")                         # why it matters


# ==============================================================================
#  KEY TAKEAWAY
#     Model selection is an arithmetic problem with a legal gate in front of it.
#     Check residency first, context second, then measure the cheapest credible
#     model against YOUR evaluation set and escalate only where it fails.
#     THE NUMBER THAT SURPRISES PEOPLE
#       The same task, prompt and volume differed by more than a HUNDRED times
#       in monthly cost on the day this was last run — decided entirely by
#       which model somebody picked in week one. The exact multiple moves with
#       the market, which is why the file computes it rather than quoting it.
# ==============================================================================

# -> prices are fetched live; retired model ids are reported, not silently skipped
# -> one routing request measured ~150 input tokens, most of it the system prompt
# -> at 1.5M requests/month the dearest model cost >100x the cheapest when
#    last run — the file recomputes this each time, so do not quote it from here
# -> self-hosting has a real break-even, but the arithmetic omits the salaries
# -> choose in this order: residency, context, evaluation set, cheapest first
