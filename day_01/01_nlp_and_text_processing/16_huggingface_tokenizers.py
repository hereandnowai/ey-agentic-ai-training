# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 16 — HUGGING FACE TOKENIZERS
# ==============================================================================
#
#  WHERE THIS FITS
#     File 01 cut text into WORDS with NLTK and spaCy. That is the right tool for
#     classical NLP — counting, tagging, parsing.
#     Files 16, 17 and 18 cover a different family: the tokenizers that feed
#     LANGUAGE MODELS. They do not produce words. They produce the numbered
#     pieces a model was actually trained on, and they are the unit you are
#     billed in from Day 3 onwards.
#
#  WHY A DIFFERENT TOOL IS NEEDED AT ALL
#     A model has a fixed vocabulary — typically 50,000 to 200,000 entries. It
#     cannot invent a slot for a word it has never seen. So instead of whole
#     words, models use SUB-WORD pieces: common words stay whole, rare ones are
#     broken up. "loan" is one piece; "creditworthiness" becomes several.
#     That way a fixed vocabulary can spell anything, including your surname and
#     your bank's internal product codes.
#
#  WHAT HUGGING FACE `tokenizers` IS
#     The library that loads the EXACT tokenizer a given published model was
#     trained with. That exactness is the whole point: a tokenizer is not
#     interchangeable. Feed BERT text tokenized by GPT-2's tokenizer and you get
#     nonsense, because the numbers mean different things to each model.
#     You almost always reach it through `transformers.AutoTokenizer`, which
#     looks up the right tokenizer by model name and downloads it.
#
#  ABOUT THIS FILE
#     We load two real tokenizers by name, look at the pieces AND the numbers
#     they produce, show why the numbers are model-specific, decode back to text,
#     and finish with the two practical uses: counting cost, and checking whether
#     your text fits in a model's context window.
#
#  NOTE: the first run downloads a few MB of tokenizer files. No API key needed.
# ==============================================================================

import os                                              # lets us set options before the libraries load
os.environ["TRANSFORMERS_VERBOSITY"] = "error"         # only show real errors
os.environ["TOKENIZERS_PARALLELISM"] = "false"         # avoid a noisy threading warning
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"       # keep the classroom output clean

import warnings                                        # lets us silence library warnings
warnings.filterwarnings("ignore")                      # keep the output tidy

from transformers import AutoTokenizer                 # loads the right tokenizer for a named model


# ------------------------------------------------------------------------------
#  PART 1 — Loading a real model's tokenizer by name
# ------------------------------------------------------------------------------
print("\n1) LOADING TOKENIZERS BY MODEL NAME")        # heading

gpt2 = AutoTokenizer.from_pretrained("gpt2")           # the tokenizer GPT-2 was trained with
bert = AutoTokenizer.from_pretrained("bert-base-uncased")   # the one BERT was trained with

print("   loaded two tokenizers, each tied to its own model:")   # what we just did
print(f"      gpt2                : vocabulary of {gpt2.vocab_size:,} pieces")   # its size
print(f"      bert-base-uncased   : vocabulary of {bert.vocab_size:,} pieces")   # its size

print("\n   >> AutoTokenizer looks up the model by name and fetches the exact")   # what the tool does
print("      tokenizer that model was trained with. You never choose one")        # the important part
print("      yourself — it is fixed by whoever trained the model.")               # stated plainly


# ------------------------------------------------------------------------------
#  PART 2 — Pieces, and the numbers behind them
# ------------------------------------------------------------------------------
print("\n2) PIECES AND THEIR NUMBERS")                 # heading

sentence = "The bank approved an unaffordable mortgage."   # a banking sentence with one rare word

pieces = gpt2.tokenize(sentence)                       # split into sub-word pieces
numbers = gpt2.encode(sentence)                        # the same thing, as the model's ID numbers

print(f"   sentence: {sentence}")                      # show it
print(f"\n   {'PIECE':<16}{'ITS ID NUMBER'}")          # column titles
print("   " + "-" * 34)                                # a divider line
for piece, number in zip(pieces, numbers):             # walk pieces and numbers together
    print(f"   {piece:<16}{number}")                   # print each pair

print(f"\n   {len(sentence.split())} words became {len(pieces)} pieces.")   # the expansion
print("   >> The MODEL never sees letters. It only ever sees that list of")   # what really goes in
print("      numbers. The pieces are just a readable view for us.")           # the pieces are for humans
print("   >> Notice 'unaffordable' is split up — it is rare enough that the")  # why it split
print("      vocabulary has no single slot for it.")                           # the sub-word idea


# ------------------------------------------------------------------------------
#  PART 3 — The same word means a different number to a different model
# ------------------------------------------------------------------------------
print("\n3) NUMBERS ARE NOT PORTABLE BETWEEN MODELS")   # heading

word = " loan"                                         # the leading space matters for GPT-2 (see file 10)

print(f"   the word '{word.strip()}':")                # what we are looking up
print(f"      GPT-2 calls it  {gpt2.encode(word)}")    # its ID in GPT-2's vocabulary
print(f"      BERT calls it   {bert.encode('loan', add_special_tokens=False)}")   # its ID in BERT's

print("\n   Now decode GPT-2's number using BERT's vocabulary:")   # the mistake to demonstrate
gpt2_id = gpt2.encode(word)[0]                         # take GPT-2's number for "loan"
print(f"      GPT-2 number {gpt2_id} means '{gpt2.decode([gpt2_id])}' to GPT-2")   # what it means correctly
print(f"      the same number {gpt2_id} means '{bert.decode([gpt2_id])}' to BERT")   # what it means wrongly

print("\n   >> Same number, completely different word. This is why you must")   # the consequence
print("      use the tokenizer that belongs to your model. Mixing them does")   # the rule
print("      not error — it silently produces nonsense.")                       # why it is dangerous


# ------------------------------------------------------------------------------
#  PART 4 — Going back: numbers to text
# ------------------------------------------------------------------------------
print("\n4) DECODING — TURNING NUMBERS BACK INTO TEXT")   # heading

encoded = gpt2.encode(sentence)                        # text to numbers
decoded = gpt2.decode(encoded)                         # numbers back to text

print(f"   original : {sentence}")                     # what went in
print(f"   encoded  : {encoded[:8]} ... ({len(encoded)} numbers)")   # the numbers
print(f"   decoded  : {decoded}")                      # what came back
print(f"   identical to the original? {decoded == sentence}")   # a round-trip check

print("\n   >> Decoding is how you read a model's ANSWER. A model replies with")   # why decode matters
print("      numbers; the tokenizer turns them back into words you can show.")     # the practical use
print("   >> GPT-2's tokenizer is lossless — text survives the round trip")        # a real property
print("      exactly. Not every tokenizer is (BERT's lowercases everything).")     # the caveat


# ------------------------------------------------------------------------------
#  PART 5 — Practical use one: what will this cost?
# ------------------------------------------------------------------------------
print("\n5) COUNTING TOKENS TO ESTIMATE COST")         # heading

document = (                                           # a short policy paragraph
    "This agreement is made between the Bank and the Borrower. The Bank sanctions "
    "a housing loan of Rs.85,00,000 at an interest rate of 8.5 percent per annum "
    "for a term of 20 years, effective from 1st August 2026."
)

count = len(gpt2.encode(document))                     # how many tokens this costs
words = len(document.split())                          # how many words a human sees

print(f"   the paragraph: {words} words -> {count} tokens ({count / words:.2f} per word)")   # the ratio

PRICE = 3.00                                           # a typical price in dollars per million tokens
print(f"\n   at ${PRICE:.2f} per million tokens:")     # the pricing assumption
for many in [1_000, 100_000, 1_000_000]:               # increasing volumes
    total = count * many                               # total tokens
    print(f"      {many:>9,} documents = {total:>13,} tokens = ${total / 1_000_000 * PRICE:,.2f}")

print("\n   >> IMPORTANT: this is an ESTIMATE using GPT-2's tokenizer. If your")   # the honest caveat
print("      model is not GPT-2, the real number differs — sometimes badly.")       # why it matters
print("      File 17 measures exactly how badly. Read it before you trust a")       # the forward link
print("      cost model built this way.")                                           # stated plainly


# ------------------------------------------------------------------------------
#  PART 6 — Practical use two: will it fit?
# ------------------------------------------------------------------------------
print("\n6) CHECKING IF TEXT FITS THE CONTEXT WINDOW")   # heading

print("   Every model has a maximum number of tokens it can read at once.")   # the constraint
print(f"   this tokenizer's model limit: {gpt2.model_max_length:,} tokens\n")   # GPT-2's own limit

print(f"   {'HOW MANY COPIES':<20}{'TOKENS':<12}{'FITS IN 1,024?'}")   # column titles
print("   " + "-" * 48)                                # a divider line
for copies in [1, 5, 10, 20]:                          # increasing amounts of text
    total = len(gpt2.encode(document * copies))        # tokenize the repeated text
    verdict = "yes" if total <= 1024 else "NO - too long"   # does it fit?
    print(f"   {copies:<20}{total:<12,}{verdict}")     # print the row

print("\n   >> This check is what stops a pipeline failing in production. Count")   # why it matters
print("      BEFORE you send, and split or summarise if it will not fit.")          # the practical habit
print("   >> It is also the argument for RAG on Day 5: rather than growing the")    # the link to RAG
print("      window, retrieve only the parts that matter.")                          # what RAG does


# ==============================================================================
#  KEY TAKEAWAY
#     Hugging Face `tokenizers` (reached via `AutoTokenizer`) loads the EXACT
#     tokenizer a published model was trained with. That exactness is the point.
#     A model only ever sees NUMBERS. Pieces are a readable view for us.
#     Token IDs are NOT portable — the same number means different words to
#     different models, and mixing them fails silently rather than erroring.
#     TWO EVERYDAY USES: estimating cost, and checking text fits the context window.
#     WHEN TO REACH FOR IT
#       whenever you work with a model from the Hugging Face Hub — which is most
#       open models. File 17 covers OpenAI's own tool, and file 18 covers training
#       a tokenizer from scratch on your own text.
# ==============================================================================

# -> AutoTokenizer loads GPT-2's and BERT's real tokenizers by name
# -> every piece has an ID number, and the model only ever sees the numbers
# -> the same ID decodes to a different word in a different model's vocabulary
# -> tokenizing a policy paragraph gives a cost estimate and a fit check
