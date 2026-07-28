# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 15 — MODEL SELECTION
# ============================================================================
#
#  THE QUESTION
#     There are hundreds of models. Which one? "The best one" is not an
#     answer: best at what, at what price, answering how fast, hosted where?
#
#  THE THREE AXES — YOU GET TO PICK TWO
#     COST     you pay per token, on every request, for ever (file 11)
#     LATENCY  how long the customer waits. In a chat window this IS quality
#     QUALITY  how often the answer is good enough for the job
#     And a fourth constraint sits ABOVE all three in financial services:
#     RESIDENCY  may this data leave the building at all? That is not a
#     trade-off, it is a gate — usually decided by someone who does not
#     attend your architecture meetings.
#
#  THE MISTAKE THIS FILE PREVENTS
#     Teams pick the strongest model on day one because it makes the demo
#     work, and never revisit it. The demo runs a hundred times. Production
#     runs a hundred thousand times a day.
#
#  ABOUT THIS FILE
#     Fetch today's real prices, count real tokens, turn them into a monthly
#     bill, find the self-hosting break-even, and finish with a procedure you
#     can run in front of a client.
#
#  NO API KEY NEEDED. OpenRouter's model catalogue is public. If the network
#  is blocked we fall back to prices in lesson_data.py and say so clearly.
# ============================================================================

import json
import urllib.error
import urllib.request

import tiktoken                            # the token counter from Day 1

from lesson_data import (PRICE_DATE, PRICE_FALLBACK, ROUTING_EXAMPLE,
                         ROUTING_SYSTEM_PROMPT, SELECTION_STEPS)

CATALOGUE = "https://openrouter.ai/api/v1/models"


# ----------------------------------------------------------------------------
#  PART 1 — Today's real prices
# ----------------------------------------------------------------------------
prices, live = {}, False
try:
    with urllib.request.urlopen(CATALOGUE, timeout=25) as response:
        catalogue = json.loads(response.read())["data"]
    by_id = {m["id"]: m for m in catalogue}
    for model_id in PRICE_FALLBACK:
        entry = by_id.get(model_id)
        if entry:                          # the id might have been retired
            prices[model_id] = (float(entry["pricing"]["prompt"]) * 1e6,
                                float(entry["pricing"]["completion"]) * 1e6,
                                int(entry["context_length"]))
    live = True
    print(f"\n1) PRICES — fetched {len(catalogue):,} models from OpenRouter")
    print(f"   matched {len(prices)} of our {len(PRICE_FALLBACK)} comparisons")
    missing = set(PRICE_FALLBACK) - set(prices)
    if missing:
        print(f"   NO LONGER LISTED: {sorted(missing)}")
        #  Model ids are RETIRED without notice. Any code that hard-codes one
        #  will break. Look the id up at call time.
except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as e:
    print(f"\n1) PRICES — could not reach OpenRouter ({type(e).__name__})")
    print(f"   using cached prices from {PRICE_DATE}, which have moved since")

if not prices:
    prices = dict(PRICE_FALLBACK)
    live = False
source = "LIVE" if live else f"CACHED from {PRICE_DATE}"
print(f"   price source: {source}")


# ----------------------------------------------------------------------------
#  PART 2 — Count the tokens in one real request
# ----------------------------------------------------------------------------
encoder = tiktoken.get_encoding("cl100k_base")
system_tokens = len(encoder.encode(ROUTING_SYSTEM_PROMPT))
message_tokens = len(encoder.encode(ROUTING_EXAMPLE))
input_tokens = system_tokens + message_tokens
REPLY_TOKENS = 90                          # a short structured reply

print("\n2) ONE REAL REQUEST")
print(f"   system prompt   : {system_tokens:>4} tokens (sent EVERY time)")
print(f"   customer message: {message_tokens:>4} tokens")
print(f"   input total     : {input_tokens:>4} tokens")
print(f"   expected reply  : {REPLY_TOKENS:>4} tokens (billed at a higher rate)")

#  The system prompt is a FIXED cost paid on every single request. Trimming it
#  by 100 tokens saves 100 tokens a million times over — one of the cheapest
#  optimisations available, and one almost nobody does.


# ----------------------------------------------------------------------------
#  PART 3 — What one month costs
# ----------------------------------------------------------------------------
PER_DAY, DAYS = 50_000, 30
monthly = PER_DAY * DAYS

print(f"\n3) ONE MONTH AT {PER_DAY:,} COMPLAINTS/DAY = {monthly:,} REQUESTS")
print(f"   {'MODEL':<34}{'IN $/M':>8}{'OUT $/M':>9}{'PER MONTH':>12}")
rows = []
for model_id, (in_price, out_price, _ctx) in sorted(
        prices.items(), key=lambda kv: -kv[1][0]):
    each = (input_tokens / 1e6) * in_price + (REPLY_TOKENS / 1e6) * out_price
    rows.append((model_id, each))
    print(f"   {model_id:<34}{in_price:>8.3f}{out_price:>9.3f}"
          f"{each * monthly:>11,.0f}$")

cheapest, dearest = min(rows, key=lambda r: r[1]), max(rows, key=lambda r: r[1])
print(f"\n   dearest is {dearest[1] / cheapest[1]:.0f}x the cheapest, for the "
      f"same task")

#  Nobody notices that in a demo of ten requests. Everybody notices it in the
#  quarterly review.


# ----------------------------------------------------------------------------
#  PART 4 — When does self-hosting win?
# ----------------------------------------------------------------------------
#  An API costs money per request and nothing when idle. Your own GPU costs
#  the same every hour whether you use it or not. So there is always a
#  break-even volume; the only question is which side of it you are on.
GPU_PER_HOUR, GPU_COUNT = 1.20, 2          # ASSUMPTION — replace with your own
gpu_monthly = GPU_PER_HOUR * GPU_COUNT * 24 * 30

print(f"\n4) API vs SELF-HOSTING")
print(f"   ASSUMED: {GPU_COUNT} GPUs x ${GPU_PER_HOUR}/hour "
      f"= ${gpu_monthly:,.0f}/month, fixed")
print(f"   {'MODEL (via API)':<34}{'PER REQUEST':>12}{'BREAK-EVEN':>14}")
for model_id, each in sorted(rows, key=lambda r: -r[1]):
    break_even = gpu_monthly / each
    verdict = "self-host" if monthly > break_even else "stay on the API"
    print(f"   {model_id:<34}{each:>11.5f}$ {break_even:>12,.0f}  {verdict}")

#  That GPU rate is the ONE number here you must replace with your own cloud
#  bill. It is an assumption, not a measurement.
#  AND THE ARITHMETIC IS NOT THE WHOLE DECISION. Self-hosting adds an on-call
#  rota, a patching schedule, capacity planning, and a model-upgrade project
#  every few months. Those are salaries, and they appear in none of these
#  columns.


# ----------------------------------------------------------------------------
#  PART 5 — The procedure
# ----------------------------------------------------------------------------
print("\n5) HOW TO CHOOSE — IN THIS ORDER")
for name, what in SELECTION_STEPS:
    print(f"   {name}")
    print(f"      {what}")

#  STEP 3 IS THE ONE TEAMS SKIP, and skipping it makes steps 4 to 6
#  impossible. Without an evaluation set, "is the cheap model good enough?"
#  has no answer, and the argument is won by whoever is most senior in the
#  room rather than by evidence.


# ----------------------------------------------------------------------------
#  PART 6 — Where these numbers mislead
# ----------------------------------------------------------------------------
print("\n6) THE HONEST CAVEATS")
for headline, detail in [
    ("Cheap models can cost more",
     "if a weak model needs three attempts or a longer prompt, its cost per "
     "SUCCESS may exceed the strong model's."),
    ("Output costs several times input",
     "look at the two price columns. A verbose model is expensive twice "
     "over. 'Be concise' is a cost control."),
    ("Latency is in none of these columns",
     "and in a live chat it decides whether the feature gets used at all."),
    ("These are list prices",
     "committed-use discounts, cached input pricing and batch endpoints can "
     "change the ranking entirely."),
    ("Quality is task-specific",
     "a public leaderboard is not evidence about YOUR complaints."),
]:
    print(f"   {headline}")
    print(f"      {detail}")


# ============================================================================
#  KEY TAKEAWAY
#     Model selection is an arithmetic problem with a legal gate in front of
#     it. Check residency first, context second, then measure the cheapest
#     credible model against YOUR evaluation set and escalate only where it
#     fails.
#     THE NUMBER THAT SURPRISES PEOPLE: the same task, prompt and volume can
#     differ by more than a hundred times in monthly cost, decided entirely by
#     which model somebody picked in week one.
# ============================================================================

# -> prices are fetched live; retired ids are reported, not silently skipped
# -> one routing request is ~150 input tokens, most of it the system prompt
# -> the dearest model cost over 100x the cheapest when last run
# -> self-hosting has a real break-even, but the sums omit the salaries
# -> choose in this order: residency, context, evaluation set, cheapest first
