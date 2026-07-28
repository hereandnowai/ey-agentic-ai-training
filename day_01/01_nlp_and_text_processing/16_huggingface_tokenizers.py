# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 16 — HUGGING FACE TOKENIZERS
# ============================================================================
#
#  WHY ANOTHER TOKENIZER FILE?
#     File 01 cut text into whole words. Real language models cannot do that:
#     English has millions of word forms and new ones appear daily, so a slot
#     per word is impossible. Instead they use SUB-WORD pieces — common words
#     stay whole, rare words break into parts. Nothing is ever unknown.
#
#  WHY DOES A BANK CARE?
#     Two reasons, both commercial. You are billed per TOKEN, not per word.
#     And every model has a maximum number of tokens it can read at once, so
#     "will this document fit?" is a question you must answer before sending.
#
#  THE RULE THIS FILE EXISTS TO TEACH
#     You never choose a tokenizer. It is fixed by whoever trained the model,
#     and the ID numbers are NOT portable between models. Use the wrong one
#     and the model reads gibberish.
#
#  ABOUT THIS FILE
#     Loading tokenizers by model name, pieces and their ID numbers, proof
#     that IDs are not portable, cost estimation, and the context-window check.
# ============================================================================

import os                                 # set options before the libraries load
os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # tell the library to print only real errors, not chatty notices
os.environ["TOKENIZERS_PARALLELISM"] = "false"   # avoid a threading warning
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # switch off download progress bars, which clutter a classroom screen

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")         # keep the classroom output clean

from transformers import AutoTokenizer    # fetches the right tokenizer by name

TEXT = "The bank approved an unaffordable mortgage."   # one banking sentence containing a deliberately rare word


# ----------------------------------------------------------------------------
#  PART 1 — Load two tokenizers, and see the pieces
# ----------------------------------------------------------------------------
gpt2 = AutoTokenizer.from_pretrained("gpt2")   # fetch the exact tokenizer that GPT-2 was trained with
bert = AutoTokenizer.from_pretrained("bert-base-uncased")   # fetch the exact tokenizer that BERT was trained with

print("\n1) TWO TOKENIZERS, EACH TIED TO ITS MODEL")   # a heading for this first part
print(f"   gpt2             {gpt2.vocab_size:,} pieces")   # how many different pieces GPT-2's vocabulary holds
print(f"   bert-base-uncased {bert.vocab_size:,} pieces")   # how many BERT's holds, which is a completely different number

print(f"\n2) PIECES AND ID NUMBERS — \"{TEXT}\"")   # a heading showing the sentence we are about to cut up
print(f"   {'PIECE':<16}ID")   # column headings for the table below
for piece, number in zip(gpt2.tokenize(TEXT), gpt2.encode(TEXT)):   # walk the readable pieces and their ID numbers together
    print(f"   {piece:<16}{number}")   # print each piece next to the number the model actually sees
print(f"\n   {len(TEXT.split())} words became {len(gpt2.tokenize(TEXT))} pieces")   # compare how many words went in against how many pieces came out

#  The MODEL never sees letters — only that list of numbers. The pieces are a
#  readable view for us. Note "unaffordable" is split up: it is rare enough
#  that the vocabulary has no single slot for it.
#  BERT marks continuations with "##"; GPT-2 marks word starts with a leading
#  space. Different conventions, same sub-word idea.
print("   BERT splits it as:", bert.tokenize(TEXT))   # show how BERT cuts the same sentence, using its own conventions


# ----------------------------------------------------------------------------
#  PART 3 — ID numbers are NOT portable between models
# ----------------------------------------------------------------------------
WORD = " loan"                            # the leading space matters for GPT-2

print("\n3) THE SAME WORD, TWO MODELS")   # a heading for the part about ID numbers not being portable
gpt2_id = gpt2.encode(WORD)[0]   # ask GPT-2 for the ID number it gives this word
bert_id = bert.encode("loan", add_special_tokens=False)[0]   # ask BERT for the ID number IT gives the same word
print(f"   gpt2 calls it {gpt2_id}, bert calls it {bert_id}")   # print both numbers side by side — they are different
print(f"   gpt2 id {gpt2_id} decoded by BERT = {bert.decode([gpt2_id])!r}")   # feed GPT-2's number to BERT and print the different word it reads

#  Feed GPT-2's numbers to BERT and you get a different word entirely. The
#  model does not error — it simply reads something else. This is why
#  AutoTokenizer looks the tokenizer up by MODEL NAME: the pairing is fixed.


# ----------------------------------------------------------------------------
#  PART 4 — Counting tokens for cost and for context limits
# ----------------------------------------------------------------------------
DOC = ("Dear customer, your housing loan application has been approved. "   # one realistic customer letter, written across two lines
       "The EMI of Rs.45,000 will be debited on the 5th of each month.")
count = len(gpt2.encode(DOC))   # count how many pieces that letter costs
PRICE = 3.00                              # dollars per million tokens, as an example

print("\n4) COST AND CONTEXT")   # a heading for the cost and context part
print(f"   this document = {count} tokens")   # print the piece count for one letter
for volume in [1_000, 100_000, 1_000_000]:   # three increasing volumes of letters
    total = count * volume   # total pieces at this volume
    print(f"   {volume:>9,} documents = {total:>12,} tokens"   # print the volume, the total pieces, and what they would cost
          f" = ${total / 1_000_000 * PRICE:,.2f}")

print(f"\n   this model reads at most {gpt2.model_max_length:,} tokens at once")   # print the largest amount of text this model can read in one go
for copies in [1, 5, 10, 20]:   # four increasing amounts of text
    total = len(gpt2.encode(DOC * copies))   # count the pieces in that many copies of the letter
    print(f"   {copies:>3} copies = {total:>6,} tokens  "   # print how many copies, how many pieces, and whether it still fits
          f"{'fits' if total <= 1024 else 'TOO LONG'}")

#  IMPORTANT: that cost is an ESTIMATE using GPT-2's tokenizer. If your model
#  is not GPT-2 the real number differs — file 17 measures exactly how badly.
#  The context check is what stops a pipeline failing in production: count
#  BEFORE you send, and split or summarise if it will not fit.
#  It is also the argument for RAG on Day 5 — rather than growing the window,
#  retrieve only the parts that matter.


# ============================================================================
#  KEY TAKEAWAY
#     Sub-word tokenization means no word is ever unknown, at the cost of rare
#     words consuming several tokens each.
#     THE RULE: one line, AutoTokenizer.from_pretrained(model_name), gets you
#     the exact tokenizer that model was trained with. Never mix them — the
#     ID numbers mean different things in different models, and nothing warns
#     you when you get it wrong.
# ============================================================================

# -> "unaffordable" splits into pieces; common words stay whole
# -> the model only ever sees ID numbers, never letters
# -> the same ID means a different word in a different model
# -> counting tokens first is how you predict cost and avoid context errors
