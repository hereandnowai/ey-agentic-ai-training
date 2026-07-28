# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 06 — THE TRANSFORMER
# ============================================================================
#
#  THE PAPER THAT CHANGED EVERYTHING
#     "Attention Is All You Need", Vaswani et al., Google, 2017. Eight
#     authors, twelve pages. GPT, Claude, Gemini, Llama and BERT are all
#     descendants of it. If you read one AI paper in your career, read that.
#     The title is a boast and a summary: the previous generation used
#     recurrence with a little attention bolted on. The claim was that you can
#     throw the recurrence away entirely.
#
#  THE TWO PROBLEMS IT HAD TO SOLVE
#     From files 03 and 04, recurrence has two flaws:
#       1. it FORGETS across long distances — we measured this
#       2. it CANNOT be parallelised — step 100 waits for step 99
#     Flaw 2 is the killer. Training time scales with text length, so
#     internet-scale training is impossible however much hardware you buy.
#
#  THE IDEA, IN ONE SENTENCE
#     Stop passing information along a chain. Let EVERY position look DIRECTLY
#     at every other position, all at the same time.
#       RNN         : word1 -> word2 -> word3 -> word4   (a relay, 4 steps)
#       TRANSFORMER : every word sees every other word   (one step)
#
#  ABOUT THIS FILE
#     The architecture as a diagram, the one thing that surprises people, the
#     problem "all at once" creates, how positional encoding fixes it, and an
#     honest scorecard against recurrence.
# ============================================================================

import numpy as np

np.random.seed(42)


# ----------------------------------------------------------------------------
#  PART 1 — What is inside a transformer
# ----------------------------------------------------------------------------
print("""
1) THE ARCHITECTURE

   TEXT IN:  "the bank approved the loan"
        |
   [1] TOKENIZER      split into tokens          (Day 1 file 01, and file 10)
        |
   [2] EMBEDDINGS     each token -> numbers      (Day 1 file 08)
        |
   [3] + POSITIONAL   "where in the sentence am I?"   (part 3 below)
        |
   ========== TRANSFORMER BLOCK, repeated N times ==========
   |  [4] SELF-ATTENTION   every token looks at every other  |
   |  [5] ADD & NORMALISE  keep the original, steady the numbers
   |  [6] FEED FORWARD     a small network on each position  |
   |  [7] ADD & NORMALISE                                    |
   =========================================================
        |
   [8] OUTPUT LAYER   -> probabilities for the next token
        |
   TEXT OUT: "approved\"""")

#  THE PART THAT SURPRISES PEOPLE: only step [4] moves information BETWEEN
#  words. Everything else processes each position independently. All the
#  "understanding of context" in a transformer happens in one step, and that
#  step is file 07.
#
#  "N times" is the depth. GPT-2 small stacks 12 of these blocks; large models
#  stack 80 or more. It is the same block repeated, not 80 different designs.


# ----------------------------------------------------------------------------
#  PART 2 — The problem that "all at once" creates
# ----------------------------------------------------------------------------
print("\n2) THE PROBLEM WITH LOOKING ALL AT ONCE")

#  An RNN knows word order for free: it reads left to right, so position is
#  built into the process. A transformer reads everything simultaneously, so
#  it has NO idea which word came first.
#
#  Without a fix, these are identical to a transformer:
#      "the bank approved the loan"
#      "loan the approved bank the"
#  We are straight back to Day 1's bag of words, which is not progress.
print("   to a transformer with no position information, these are the same:")
print("      the bank approved the loan")
print("      loan the approved bank the")


# ----------------------------------------------------------------------------
#  PART 3 — Positional encoding, the fix
# ----------------------------------------------------------------------------
#  Give every POSITION its own signature of numbers, and add it to the word's
#  embedding. Now "the" at position 0 and "the" at position 3 arrive at
#  attention as different things.
def positional_encoding(position, dims):
    #  each pair of slots uses a sine and a cosine at a different frequency
    encoding = np.zeros(dims)
    for i in range(0, dims, 2):
        angle = position / (10000 ** (i / dims))
        encoding[i] = np.sin(angle)
        if i + 1 < dims:
            encoding[i + 1] = np.cos(angle)
    return encoding


WORDS = ["the", "bank", "approved", "the", "loan"]   # note "the" appears twice
DIMS = 8

print("\n3) POSITIONAL ENCODING")
print(f"   {'POS':<6}{'WORD':<11}SIGNATURE (first 6 numbers)")
for pos, word in enumerate(WORDS):
    signature = positional_encoding(pos, DIMS)
    print(f"   {pos:<6}{word:<11}"
          + "  ".join(f"{v:+.2f}" for v in signature[:6]))

gap = np.abs(positional_encoding(0, DIMS)
             - positional_encoding(3, DIMS)).sum()
print(f"\n   the two copies of 'the' differ by {gap:.2f} in total")

#  Same word, different signatures. Once added to the embedding, the model can
#  tell them apart — it knows one belongs to the subject and one to the object.
#
#  WHY SINE AND COSINE rather than just numbering the positions 1, 2, 3?
#    - the pattern never repeats within any practical length
#    - it extends to sentences longer than anything seen in training
#    - the DIFFERENCE between two positions is consistent, so the model can
#      reason about "three words earlier" without being taught to


# ----------------------------------------------------------------------------
#  PART 4 — The honest scorecard
# ----------------------------------------------------------------------------
print("\n4) TRANSFORMER vs RECURRENCE")
print(f"   {'PROPERTY':<24}{'RNN / LSTM':<24}TRANSFORMER")
for prop, rnn, tfm in [
    ("long distances", "poor — we measured it", "excellent — one hop"),
    ("parallelisable", "no — fatal for scale", "yes — the whole point"),
    ("cost as text grows", "linear but sequential", "quadratic but parallel"),
    ("knows word order", "built in", "added by positional encoding"),
]:
    print(f"   {prop:<24}{rnn:<24}{tfm}")

#  READ THE THIRD ROW CAREFULLY, because it is the transformer's real cost.
#  Every word looking at every other word means 100 words = 10,000 comparisons,
#  and 1,000 words = 1,000,000. The cost grows with the SQUARE of the length.
#  A transformer is not cheaper than an RNN. It is more EXPENSIVE — but the
#  work can all happen at once, so a machine with thousands of cores can do it
#  in one pass. Recurrence could not use that hardware at all.
#  That trade — more total work, but parallel — is what made modern models
#  possible, and it is also why context windows cost what they do (file 15).


# ============================================================================
#  KEY TAKEAWAY
#     A transformer replaces the relay race with "everyone looks at everyone",
#     which fixes forgetting AND unlocks parallel hardware.
#     The price is quadratic cost and losing word order, and positional
#     encoding buys the order back.
#     Only ONE step in the whole block moves information between words. That
#     step is self-attention, and it is the next file.
# ============================================================================

# -> only self-attention moves information between positions; the rest is
#    per-position work, which is exactly why it parallelises
# -> reading all at once loses word order, so positions get their own signature
# -> the two copies of "the" get measurably different signatures
# -> the cost grows with the SQUARE of the text length — the real price paid
