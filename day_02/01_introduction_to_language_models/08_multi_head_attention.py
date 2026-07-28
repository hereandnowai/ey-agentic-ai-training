# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 08 — MULTI-HEAD ATTENTION
# ============================================================================
#
#  THE PROBLEM WITH ONE ATTENTION
#     File 07 gave every word ONE attention budget of 100% to spend.
#     Now read: "The bank that approved the loan yesterday has raised its
#     rates." To understand "has", the model must track several things at once:
#       GRAMMAR   which noun is the subject?   -> "bank"
#       MEANING   what topic is this?          -> rates, lending
#       TIME      when did it happen?          -> "yesterday"
#       REFERENCE what does "its" point at?    -> "bank"
#     One head must choose. Spend 90% on grammar and 10% is left for the rest.
#
#  THE FIX — A COMMITTEE
#     Run several attentions in parallel, each with its own weights, and let
#     each become a specialist. Then combine what they found.
#     Like sending four colleagues to read the same contract: a lawyer, an
#     accountant, a risk officer and a customer-service lead. Each notices
#     different things, and the meeting afterwards combines them.
#
#  THE CLEVER PART
#     It costs NOTHING extra. The numbers are DIVIDED between the heads, not
#     copied. Four heads with 2 numbers each, not four heads with 8 each. We
#     prove that in part 4.
#
#  ABOUT THIS FILE
#     Splitting the dimensions, running four heads, joining them back
#     together, proving the cost is identical, and real model configurations.
# ============================================================================

import numpy as np

np.random.seed(7)
np.set_printoptions(precision=2, suppress=True)


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------------------
#  PART 1 — Splitting the dimensions
# ----------------------------------------------------------------------------
WORDS = ["the", "bank", "approved", "the", "loan", "yesterday"]
D_MODEL, N_HEADS = 8, 4                    # 8 numbers per word, 4 specialists
D_HEAD = D_MODEL // N_HEADS                # each head gets a SLICE, not a copy

print("\n1) SPLITTING THE DIMENSIONS")
print(f"   sentence        : {' '.join(WORDS)}")
print(f"   numbers per word: {D_MODEL}")
print(f"   heads           : {N_HEADS}")
print(f"   per head        : {D_MODEL} / {N_HEADS} = {D_HEAD}")

#  DIVIDED, not copied. That single design choice is why four perspectives
#  cost the same as one — proved in part 4.

embeddings = np.random.randn(len(WORDS), D_MODEL) * 0.6


# ----------------------------------------------------------------------------
#  PART 2 — Four heads, each with its own view
# ----------------------------------------------------------------------------
heads = [{"q": np.random.randn(D_MODEL, D_HEAD) * 0.8,
          "k": np.random.randn(D_MODEL, D_HEAD) * 0.8,
          "v": np.random.randn(D_MODEL, D_HEAD) * 0.8} for _ in range(N_HEADS)]

outputs, all_weights = [], []
for head in heads:
    Q, K, V = embeddings @ head["q"], embeddings @ head["k"], embeddings @ head["v"]
    w = softmax(Q @ K.T / np.sqrt(D_HEAD))   # the same five steps as file 07
    all_weights.append(w)
    outputs.append(w @ V)

print("\n2) WHAT EACH HEAD LOOKED AT")
print("   (the word 'approved' — where did each head send its attention?)")
row = WORDS.index("approved")
print(f"   {'':<9}" + "".join(f"{w:>11}" for w in WORDS))
for h, w in enumerate(all_weights):
    print(f"   head {h}  " + "".join(f"{w[row][j]:>10.0%} " for j in range(len(WORDS))))

#  The four rows are DIFFERENT. Each head learned its own idea of what matters
#  when processing "approved". These weights are random here, so the specific
#  pattern means nothing — but in a trained model heads reliably specialise,
#  and researchers have found individual heads that track grammatical subjects,
#  or pair up brackets, or follow pronouns.


# ----------------------------------------------------------------------------
#  PART 3 — Joining the heads back together
# ----------------------------------------------------------------------------
joined = np.concatenate(outputs, axis=1)   # glue the four slices side by side
W_output = np.random.randn(D_MODEL, D_MODEL) * 0.5   # one more LEARNED matrix
final = joined @ W_output

print("\n3) COMBINING THEM")
print(f"   four heads x {D_HEAD} numbers = {joined.shape[1]} joined")
print(f"   after mixing            = {final.shape[1]} numbers per word")

#  Back to the committee: the four specialists have reported, and W_output is
#  the chairperson writing the combined recommendation.


# ----------------------------------------------------------------------------
#  PART 4 — PROOF that four heads cost the same as one
# ----------------------------------------------------------------------------
one_head = 3 * D_MODEL * D_MODEL           # Q, K, V at the full width
four_heads = N_HEADS * 3 * D_MODEL * D_HEAD   # four heads, each on a slice

print("\n4) THE COST")
print(f"   1 head using all {D_MODEL} numbers : {one_head:,} parameters")
print(f"   {N_HEADS} heads using {D_HEAD} numbers each: {four_heads:,} parameters")
print(f"   identical? {one_head == four_heads}")

#  Four independent perspectives for exactly the same price. This is one of
#  the neatest ideas in the 2017 paper: you are not buying more capacity, you
#  are USING the capacity you already had more intelligently, by splitting it
#  into specialists.


# ----------------------------------------------------------------------------
#  PART 5 — Real models
# ----------------------------------------------------------------------------
print("\n5) HEADS IN REAL MODELS")
print(f"   {'MODEL':<16}{'WIDTH':<9}{'HEADS':<8}{'PER HEAD':<11}LAYERS")
for name, width, n_heads, layers in [
    ("BERT base", 768, 12, 12),
    ("BERT large", 1024, 16, 24),
    ("GPT-2 small", 768, 12, 12),
    ("GPT-2 large", 1280, 20, 36),
]:
    print(f"   {name:<16}{width:<9}{n_heads:<8}{width // n_heads:<11}{layers}")

#  Notice "per head" stays around 64 in every row. That is not a coincidence —
#  it is a rule of thumb the field settled on. Bigger models add more heads
#  rather than making each head wider.
#  And multiply it out: GPT-2 large has 20 heads in each of 36 layers, so 720
#  attention patterns are computed for every single token you send it.


# ============================================================================
#  KEY TAKEAWAY
#     Multi-head attention runs several attentions in parallel, each on a
#     SLICE of the numbers, so each can specialise — grammar, meaning, time,
#     reference — and none has to choose between them.
#     The numbers are divided rather than copied, so four perspectives cost
#     exactly what one costs. That is the whole trick.
# ============================================================================

# -> the dimensions are DIVIDED between heads, never copied
# -> each head produces a different attention pattern for the same word
# -> 4 heads on a slice each = 1 head on the full width, in parameters
# -> real models keep about 64 numbers per head and add heads as they grow
