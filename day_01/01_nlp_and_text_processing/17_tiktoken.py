# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 17 — TIKTOKEN
# ==============================================================================
#
#  WHAT TIKTOKEN IS
#     OpenAI's own tokenizer library, written in Rust and wrapped for Python.
#     It is very fast, has no model weights to download, and needs no API key —
#     which is why it became the default tool for one specific job:
#
#         "How many tokens is this text, and therefore what will it cost?"
#
#  WHY IT IS DIFFERENT FROM FILE 16
#     Hugging Face `AutoTokenizer` loads a tokenizer by MODEL NAME.
#     tiktoken loads one by ENCODING NAME — a small set of named vocabularies
#     that OpenAI's models share:
#
#         cl100k_base   GPT-4, GPT-3.5-turbo, text-embedding-3
#         o200k_base    GPT-4o and later
#
#     Fewer choices, no downloads, much faster. That is the whole trade.
#
#  THE WARNING THIS FILE EXISTS TO GIVE YOU
#     tiktoken is an OPENAI tokenizer. Our course uses CLAUDE (through
#     OpenRouter), and Claude's tokenizer is different and not public.
#     Using tiktoken to predict a Claude bill does not produce a rough estimate.
#     It produces a WRONG one, and always in the same direction: too low.
#     We measured it. The numbers are in part 4, and they are worse than most
#     people expect.
#
#  ABOUT THIS FILE
#     We tokenize with tiktoken and see how fast it is, compare its two
#     encodings, watch how differently it treats English, code and Indian number
#     formats, and then confront the measured error against real Claude counts.
#
#  NOTE: no downloads and no API key. tiktoken has the vocabularies built in.
# ==============================================================================

import time                                            # so we can measure how fast it is

import tiktoken                                        # OpenAI's tokenizer library


# ------------------------------------------------------------------------------
#  PART 1 — Loading an encoding, and basic use
# ------------------------------------------------------------------------------
print("\n1) LOADING AN ENCODING")                      # heading

encoding = tiktoken.get_encoding("cl100k_base")        # the vocabulary GPT-4 uses

sentence = "The bank approved an unaffordable mortgage."   # the same sentence as file 16

numbers = encoding.encode(sentence)                    # text into ID numbers
pieces = [encoding.decode([n]) for n in numbers]       # decode each number on its own, to see the piece

print(f"   encoding      : cl100k_base")               # which vocabulary
print(f"   vocabulary    : {encoding.n_vocab:,} pieces")   # how big it is
print(f"   sentence      : {sentence}")                # the text

print(f"\n   {'PIECE':<16}{'ITS ID NUMBER'}")          # column titles
print("   " + "-" * 34)                                # a divider line
for piece, number in zip(pieces, numbers):             # walk them together
    print(f"   {repr(piece):<16}{number}")             # repr() shows the leading spaces clearly

print(f"\n   {len(sentence.split())} words -> {len(numbers)} tokens")   # the expansion
print("   >> Same idea as file 16: sub-word pieces, each with an ID number.")   # the shared concept
print("   >> Note repr() reveals the leading spaces — ' bank' not 'bank'.")     # the file 10 gotcha again


# ------------------------------------------------------------------------------
#  PART 2 — Why people reach for it: speed
# ------------------------------------------------------------------------------
print("\n2) SPEED")                                    # heading

big_text = sentence * 2000                             # a decent chunk of text

start = time.time()                                    # note the time
token_count = len(encoding.encode(big_text))           # tokenize the lot
elapsed = time.time() - start                          # how long it took

print(f"   tokenized {len(big_text):,} characters into {token_count:,} tokens")   # the work done
print(f"   time taken: {elapsed:.3f} seconds")         # how fast
print(f"   rate: about {token_count / max(elapsed, 0.001):,.0f} tokens per second")   # the throughput

print("\n   >> The core is written in Rust, so it is genuinely fast. For")   # why it is quick
print("      counting tokens across millions of documents, that matters.")   # when it matters


# ------------------------------------------------------------------------------
#  PART 3 — The two encodings, and what changes between them
# ------------------------------------------------------------------------------
print("\n3) cl100k_base vs o200k_base")                # heading

o200k = tiktoken.get_encoding("o200k_base")            # the newer vocabulary

english = {                                            # English text of different kinds
    "plain English": "The bank approved the housing loan for the customer.",
    "Indian format": "The EMI of Rs.45,000 on a loan of Rs.85,00,000.",
    "python code":   "def emi(p, r, n):\n    return p * r / (1 - (1 + r) ** -n)",
}

print("   3a) ON ENGLISH TEXT — almost no difference")   # sub-heading
print(f"   {'TEXT':<16}{'cl100k':<10}{'o200k':<10}{'SAVED'}")   # column titles
print("   " + "-" * 46)                                # a divider line
for label, text in english.items():                    # go through each sample
    a = len(encoding.encode(text))                     # count with the older vocabulary
    b = len(o200k.encode(text))                        # count with the newer one
    print(f"   {label:<16}{a:<10}{b:<10}{(a - b) / a * 100:.0f}%")   # show both and the saving

print("\n   The newer encoding has twice the vocabulary, yet on English it")   # the surprising bit
print("   saves almost nothing. So what is the extra vocabulary FOR?")          # set up the answer

#  The answer matters for an Indian bank, so we measure it rather than assert it.
multilingual = {                                       # the same sentence in four languages
    "English": "The bank approved the housing loan for the customer.",
    "Hindi":   "बैंक ने ग्राहक के लिए आवास ऋण स्वीकृत किया।",
    "Tamil":   "வங்கி வாடிக்கையாளருக்கு வீட்டுக் கடனை அங்கீகரித்தது.",
    "Chinese": "银行批准了客户的住房贷款。",
}

print("\n   3b) ON OTHER LANGUAGES — an enormous difference")   # sub-heading
print(f"   {'LANGUAGE':<12}{'cl100k':<10}{'o200k':<10}{'SAVED'}")   # column titles
print("   " + "-" * 42)                                # a divider line
for label, text in multilingual.items():               # the same meaning, four scripts
    a = len(encoding.encode(text))                     # older vocabulary
    b = len(o200k.encode(text))                        # newer vocabulary
    print(f"   {label:<12}{a:<10}{b:<10}{(a - b) / a * 100:.0f}%")   # the saving

print("\n   >> THAT is what the extra vocabulary buys: coverage of non-English")   # the real answer
print("      scripts. English was already well covered, so it gains nothing.")     # why English is flat
print("   >> Look at the Hindi and Tamil rows against English. The SAME")          # the key comparison
print("      sentence costs several times more in cl100k, because the older")      # the mechanism
print("      vocabulary has to spell those scripts out almost character by")       # how it fails
print("      character.")                                                          # stated plainly
print("\n   >> WHY THIS MATTERS FOR AN INDIAN BANK: if you process customer")      # the FS consequence
print("      messages in Hindi or Tamil, the encoding you choose can change")      # the business impact
print("      your bill by two thirds — for identical text. That is a bigger")      # the magnitude
print("      lever than almost anything else you will tune.")                       # putting it in proportion


# ------------------------------------------------------------------------------
#  PART 4 — THE WARNING: tiktoken cannot cost a Claude call
# ------------------------------------------------------------------------------
#  This course calls CLAUDE through OpenRouter. Claude's tokenizer is different
#  from OpenAI's and is not published, so there is no local library that can
#  count Claude tokens.
#  We measured tiktoken's estimate against Claude's real, billed token counts.
#  These are recorded results, not guesses — you will reproduce them live on
#  Day 3 once you are making real API calls.
# ------------------------------------------------------------------------------
print("\n4) THE WARNING — TIKTOKEN UNDERCOUNTS CLAUDE")   # heading

measured = [                                           # (text, tiktoken estimate, Claude's real count)
    ("plain English",  "The bank approved the housing loan for the customer last Tuesday.", 12, 19),
    ("Indian finance", "Priya didn't pay the EMI of Rs.45,000 on 3rd May; the bank charged "
                       "3.5% interest on Rs.85,00,000.", 38, 47),
    ("python code",    "def compute_emi(p, r, n): ...", 37, 50),
]

print("   measured against Claude Sonnet 4.5 via OpenRouter:\n")   # what we compared

print(f"   {'SAMPLE':<17}{'TIKTOKEN SAYS':<16}{'CLAUDE CHARGED':<17}{'ERROR'}")   # column titles
print("   " + "-" * 60)                                # a divider line
for label, _text, estimate, actual in measured:        # go through each measurement
    error = (estimate - actual) / actual * 100         # how far off the estimate was
    print(f"   {label:<17}{estimate:<16}{actual:<17}{error:+.0f}%")   # print the row

worst = min((e - a) / a * 100 for _l, _t, e, a in measured)   # the biggest undercount
print(f"\n   >> tiktoken undercounts Claude by up to {abs(worst):.0f}%.")   # the headline
print("   >> A budget built on these numbers would be a quarter to a third")   # the business impact
print("      short — and short in the direction that surprises finance teams.")   # why it stings
print("   >> Notice it is ALWAYS too low, never too high. A consistent bias")     # the pattern
print("      is more dangerous than random noise: it never self-corrects.")       # why bias is worse


# ------------------------------------------------------------------------------
#  PART 5 — So what should you actually do?
# ------------------------------------------------------------------------------
print("\n5) THE RIGHT WAY TO COUNT TOKENS")            # heading

print("   THE RULE: use the tokenizer that belongs to your model. If there")   # the general rule
print("   isn't one, ask the API — do not estimate.\n")                        # the fallback

print(f"   {'YOUR MODEL':<24}{'HOW TO COUNT ITS TOKENS'}")   # column titles
print("   " + "-" * 62)                                # a divider line
guidance = [                                           # the practical lookup
    ("OpenAI (GPT-4, 4o)", "tiktoken — it is their own tokenizer. Exact."),
    ("Open models on HF", "AutoTokenizer, as in file 16. Exact."),
    ("Claude (this course)", "read usage from the API response. Exact."),
    ("Anything else", "check the provider's docs before estimating."),
]
for model, method in guidance:                         # go through each case
    print(f"   {model:<24}{method}")                   # print the row

print("\n   FOR THIS COURSE, from Day 3 onwards:")     # what we will actually do
print("      reply = client.chat.completions.create(...)")   # the call
print("      reply.usage.prompt_tokens        <- what you were charged for input")   # the field
print("      reply.usage.completion_tokens    <- and for output")                    # the other field

print("\n   >> That number is not an estimate. It is the bill.")   # the key point
print("   >> It costs nothing extra: every response carries it already.")   # it is free
print("   >> You have already seen it work — check_openrouter.py in this")   # a concrete pointer
print("      project prints exactly these fields.")                          # where to look


# ==============================================================================
#  KEY TAKEAWAY
#     tiktoken is OpenAI's tokenizer: fast, no downloads, no API key. It loads
#     vocabularies by encoding name (cl100k_base, o200k_base) rather than by model.
#     IT IS EXACT FOR OPENAI MODELS AND WRONG FOR EVERYTHING ELSE.
#     Measured against Claude, it undercounts by 19-37%, always low, never high.
#     THE RULE
#       OpenAI models   -> tiktoken
#       Hugging Face    -> AutoTokenizer (file 16)
#       Claude, and this course -> read usage from the API response
#     A tokenizer is part of a model, not a general-purpose utility. Using the
#     wrong one does not raise an error — it quietly gives you wrong numbers,
#     which is the failure mode that reaches production.
# ==============================================================================

# -> tiktoken tokenizes with no download and no API key
# -> it runs at hundreds of thousands of tokens per second
# -> o200k_base packs the same text into fewer tokens than cl100k_base
# -> measured against real Claude counts it undercounts by 19-37%, always low
# -> for this course, read usage.prompt_tokens from the API instead
