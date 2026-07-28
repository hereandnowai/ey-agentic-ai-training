# ============================================================================
#  DAY 2 · 02 — WHAT AN LLM ACTUALLY IS
# ============================================================================
#
#  ONE SENTENCE
#     It predicts the next piece of text. That is all it does. Everything you
#     have seen ChatGPT do is that, repeated.
#
#  YOU ALREADY BUILT ONE
#     Day 1, the n-gram file. Read a lot of text, note what usually follows
#     what, then guess and repeat. It wrote real-looking sentences that
#     wandered off the subject, because it could only remember two words.
#     A modern model does the SAME JOB with a much longer memory. The idea did
#     not change. The memory did.
#
#  THE THREE THINGS YOU ACTUALLY NEED TO KNOW
#     1. It reads TOKENS, not words — and tokens are what you are billed for
#     2. Its memory has a hard limit, so long documents simply will not fit
#     3. It was never trained to be RIGHT, only to sound right
#
#  ABOUT THIS FILE
#     No maths, no training, no network. We look at the pieces it reads, turn
#     them into money, and see where the limits bite.
# ============================================================================

import tiktoken                            # counts tokens the way OpenAI does

counter = tiktoken.get_encoding("cl100k_base")   # the vocabulary GPT-4 uses


# ----------------------------------------------------------------------------
#  PART 1 — It does not read words. It reads pieces.
# ----------------------------------------------------------------------------
TEXT = "The bank approved an unaffordable mortgage."

print("\n1) WHAT IT ACTUALLY READS")
print(f"   the sentence : {TEXT}")
print(f"   words        : {len(TEXT.split())}")
print(f"   pieces       : {[counter.decode([n]) for n in counter.encode(TEXT)]}")

#  Common words stay whole. "unaffordable" is rare, so it shatters into bits.
#  That is deliberate: about 50,000 pieces can spell ANY word ever written,
#  including your surname and your internal product codes. Nothing is ever
#  unknown — but rare words cost you several pieces each.


# ----------------------------------------------------------------------------
#  PART 2 — Pieces are money
# ----------------------------------------------------------------------------
#  You are billed per piece, not per word. So the same meaning can cost
#  wildly different amounts depending only on how it is written.
SAMPLES = {
    "plain English": "The bank approved the housing loan for the customer.",
    "Indian finance": "Priya paid the EMI of Rs.45,000 on a loan of Rs.85,00,000.",
    "Hindi": "बैंक ने ग्राहक के लिए आवास ऋण स्वीकृत किया।",
}

print("\n2) THE SAME MEANING, DIFFERENT BILLS")
print(f"   {'STYLE':<17}{'WORDS':<8}{'PIECES':<9}PIECES PER WORD")
for style, sentence in SAMPLES.items():
    words = len(sentence.split())
    pieces = len(counter.encode(sentence))
    print(f"   {style:<17}{words:<8}{pieces:<9}{pieces / words:.1f}")

#  READ THE LAST COLUMN. English costs about one piece per word. The SAME
#  sentence in Hindi costs several times more, because the pieces were learned
#  mostly from English text and other scripts have to be spelled out almost
#  letter by letter.
#  For a bank serving Indian customers that is a real budget line, and it is
#  completely invisible until somebody measures it.


# ----------------------------------------------------------------------------
#  PART 3 — Turning pieces into rupees
# ----------------------------------------------------------------------------
LETTER = ("Dear customer, your housing loan application has been approved. "
          "The EMI of Rs.45,000 will be debited on the 5th of each month.")
pieces = len(counter.encode(LETTER))
PRICE_PER_MILLION = 3.00                   # US dollars, a realistic rate

print("\n3) WHAT IT COSTS TO READ ONE LETTER, A MILLION TIMES")
print(f"   one letter = {pieces} pieces")
for how_many in [1_000, 100_000, 1_000_000]:
    total = pieces * how_many
    print(f"   {how_many:>9,} letters = {total:>12,} pieces"
          f" = ${total / 1_000_000 * PRICE_PER_MILLION:,.2f}")

#  Nobody notices this when they try it ten times to see whether it works.
#  Everybody notices it in the quarterly review.


# ----------------------------------------------------------------------------
#  PART 4 — The memory limit, and why it stops projects
# ----------------------------------------------------------------------------
CONTEXT = 128_000                          # a typical modern limit, in pieces

print("\n4) HOW MUCH CAN IT HOLD AT ONCE?")
print(f"   its memory      : {CONTEXT:,} pieces")
print(f"   your letter     : {pieces} pieces")
print(f"   letters that fit: about {CONTEXT // pieces:,}")

#  Sounds generous. Now put your bank's entire policy library in front of it
#  and it is nowhere near enough — and every piece you send is charged for,
#  every single time.
#  So the answer is NOT a bigger memory. The answer is to find the three
#  relevant pages first and send only those. That is Days 5 and 6.


# ----------------------------------------------------------------------------
#  PART 5 — It was never trained to be right
# ----------------------------------------------------------------------------
print("\n5) THE PART THAT MATTERS MOST")
print("   It predicts. It does not look anything up.")

#  There is no database inside it. It produces text SHAPED like an answer,
#  which is a completely different thing from an answer.
#  It was trained by people rating replies as helpful or unhelpful — and
#  nobody ever rated them TRUE. So it is fluent and confident by design, and
#  accurate only by luck. Those are separate properties.
#  A confident wrong answer is the dangerous one: it survives a quick read by
#  a busy colleague, where an obvious error would not.
#  You will watch exactly this happen in the next file, on your first call.


# ============================================================================
#  KEY TAKEAWAY
#     An LLM predicts the next piece of text — the same job as Day 1's n-gram
#     model, with a far longer memory.
#     It reads PIECES, and pieces are money: the same meaning costs several
#     times more in Hindi than in English.
#     It has a hard memory limit, which is why you retrieve the right pages
#     rather than sending everything.
#     And it was trained to sound right, never to BE right.
# ============================================================================

# -> rare words shatter into several pieces; common words stay whole
# -> the same sentence in Hindi costs several times what it costs in English
# -> the memory limit is why RAG exists, not a bigger context window
# -> fluent, confident and wrong is the failure mode to plan for
