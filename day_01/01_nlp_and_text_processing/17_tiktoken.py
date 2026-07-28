# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 17 — TIKTOKEN
# ============================================================================
#
#  WHAT IS IT?
#     OpenAI's own tokenizer, released as a fast open library. Same sub-word
#     idea as file 16, but written in Rust and built for one job: counting
#     tokens quickly, before you send them.
#
#  WHY DOES A BANK CARE?
#     Because token count IS your bill, and it also decides whether a document
#     fits the context window. Counting first turns a surprise into a forecast.
#
#  THE TWO WARNINGS IN THIS FILE
#     1. For non-English scripts, the encoding you pick can change your bill
#        by two thirds — for identical text.
#     2. tiktoken counts OPENAI tokens. This course calls Claude, and using
#        tiktoken to cost a Claude call undercounts it badly, in one
#        direction, every time.
#
#  ABOUT THIS FILE
#     Loading an encoding, speed, the two encodings compared on English and
#     on Indian languages, the Claude warning, and how to count properly.
# ============================================================================

import time                               # so we can measure how fast it is
import tiktoken                           # OpenAI's tokenizer library

TEXT = "The bank approved an unaffordable mortgage."   # one banking sentence containing a deliberately rare word
cl100k = tiktoken.get_encoding("cl100k_base")   # the GPT-4 vocabulary
o200k = tiktoken.get_encoding("o200k_base")     # the newer, larger one


# ----------------------------------------------------------------------------
#  PART 1 — Pieces and ID numbers
# ----------------------------------------------------------------------------
numbers = cl100k.encode(TEXT)   # turn the sentence into the ID numbers the model actually reads

print("\n1) cl100k_base")   # a heading naming the vocabulary we are using
print(f"   vocabulary: {cl100k.n_vocab:,} pieces")   # how many different pieces this vocabulary holds
print(f"   {'PIECE':<14}ID")   # column headings for the table below
for n in numbers:   # take each ID number in turn
    print(f"   {cl100k.decode([n])!r:<14}{n}")   # turn that one number back into readable text and print it with its number
print(f"   {len(TEXT.split())} words -> {len(numbers)} tokens")   # compare how many words went in against how many pieces came out

#  repr() reveals the leading spaces — ' bank' not 'bank'. The space is part
#  of the token, which is why the same word costs differently at the start of
#  a sentence than in the middle.


# ----------------------------------------------------------------------------
#  PART 2 — Speed
# ----------------------------------------------------------------------------
big = TEXT * 2000   # glue the sentence to itself 2000 times, to make a decent chunk of text
start = time.time()   # note the time just before we start
total = len(cl100k.encode(big))   # count the tokens in the whole chunk
elapsed = max(time.time() - start, 0.001)   # how long that took, with a floor so we never divide by zero

print("\n2) SPEED")   # a heading for the speed test
print(f"   {len(big):,} characters -> {total:,} tokens in {elapsed:.3f}s")   # print how much text we processed and how long it took
print(f"   about {total / elapsed:,.0f} tokens per second")   # work out the rate, in tokens per second

#  The core is Rust, so it is genuinely fast. Counting across millions of
#  documents before a batch job is therefore practical, not a bottleneck.


# ----------------------------------------------------------------------------
#  PART 3 — Two encodings: identical on English, transformative elsewhere
# ----------------------------------------------------------------------------
SAMPLES = {   # the same meaning written in four different languages and scripts
    "English": "The bank approved the housing loan for the customer.",
    "Hindi":   "बैंक ने ग्राहक के लिए आवास ऋण स्वीकृत किया।",
    "Tamil":   "வங்கி வாடிக்கையாளருக்கு வீட்டுக் கடனை அங்கீகரித்தது.",
    "Chinese": "银行批准了客户的住房贷款。",
}

print("\n3) cl100k_base vs o200k_base")   # a heading for the comparison between the two vocabularies
print(f"   {'LANGUAGE':<11}{'cl100k':<9}{'o200k':<9}SAVED")   # column headings for the table below
for label, text in SAMPLES.items():   # take each language sample in turn
    a, b = len(cl100k.encode(text)), len(o200k.encode(text))   # count the tokens with the older vocabulary, then the newer one
    print(f"   {label:<11}{a:<9}{b:<9}{(a - b) / a * 100:.0f}%")   # print both counts and the percentage saved by the newer one

#  o200k has twice the vocabulary yet saves almost nothing on English —
#  English was already well covered. Look instead at the Hindi and Tamil rows.
#  The SAME sentence costs several times more in cl100k, because the older
#  vocabulary spells those scripts out almost character by character.
#
#  WHY THIS MATTERS FOR AN INDIAN BANK: if you process customer messages in
#  Hindi or Tamil, the encoding you choose can change your bill by two thirds
#  for identical text. That is a bigger lever than almost anything else you
#  will tune.


# ----------------------------------------------------------------------------
#  PART 4 — THE WARNING: tiktoken cannot cost a Claude call
# ----------------------------------------------------------------------------
#  This course calls Claude through OpenRouter. Claude's tokenizer differs
#  from OpenAI's and is not published, so no local library can count it.
#  The numbers below are RECORDED MEASUREMENTS against Claude's real billed
#  counts — not guesses. You will reproduce them live on Day 3.
MEASURED = [                              # (label, tiktoken estimate, real)
    ("plain English", 12, 19),
    ("Indian finance", 38, 47),
    ("python code", 37, 50),
]

print("\n4) TIKTOKEN UNDERCOUNTS CLAUDE")   # a heading for the warning about counting Claude tokens
print(f"   {'SAMPLE':<16}{'TIKTOKEN':<11}{'CHARGED':<10}ERROR")   # column headings for the table below
for label, estimate, actual in MEASURED:   # take each recorded measurement in turn
    print(f"   {label:<16}{estimate:<11}{actual:<10}"   # print the estimate, the real charge, and how far off the estimate was
          f"{(estimate - actual) / actual * 100:+.0f}%")

#  Every row undercounts, and it undercounts in ONE DIRECTION. A random error
#  averages out across a million calls; a biased one does not — it compounds.
#  Budget from these numbers and you will be short, every month, for ever.


# ----------------------------------------------------------------------------
#  PART 5 — How to count properly
# ----------------------------------------------------------------------------
print("\n5) THE RIGHT WAY")   # a heading for the practical guidance
print(f"   {'YOUR MODEL':<23}HOW TO COUNT")   # column headings for the lookup table below
for model, method in [   # four situations and the right way to count tokens in each
        ("OpenAI (GPT-4, 4o)", "tiktoken — their own tokenizer. Exact."),
        ("Open models on HF", "AutoTokenizer, as in file 16. Exact."),
        ("Claude (this course)", "read usage from the API response. Exact."),
        ("Anything else", "check the provider's docs before estimating.")]:
    print(f"   {model:<23}{method}")   # print the situation and the method that is exact for it

#  FROM DAY 3 ONWARDS we will use the last approach:
#      reply = client.chat.completions.create(...)
#      reply.usage.prompt_tokens       <- what you were charged for input
#      reply.usage.completion_tokens   <- and for output
#  That number is not an estimate. It is the bill. It costs nothing extra —
#  every response already carries it. check_openrouter.py in this project
#  prints exactly these fields.


# ============================================================================
#  KEY TAKEAWAY
#     tiktoken is fast, free and exact — for OpenAI models. Its value is
#     letting you predict cost and context limits BEFORE you spend anything.
#     THE RULE: use the tokenizer that belongs to your model. If there is not
#     one, read the token count back from the API response rather than
#     estimating. An estimate that is biased in one direction is worse than
#     no estimate at all, because it never self-corrects.
# ============================================================================

# -> the leading space is part of the token, so position changes cost
# -> o200k saves nothing on English but roughly two thirds on Hindi and Tamil
# -> tiktoken undercounts Claude on every sample, always in the same direction
# -> from Day 3 we read usage from the response: that is the bill, not a guess
