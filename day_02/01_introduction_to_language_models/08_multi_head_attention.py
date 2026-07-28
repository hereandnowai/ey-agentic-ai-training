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

import numpy as np   # a library for working with grids of numbers

np.random.seed(7)   # fix the randomness so your numbers match these notes
np.set_printoptions(precision=2, suppress=True)   # print numbers to two decimal places, without scientific notation


def softmax(x):   # a helper turning a row of scores into percentages that add up to 100%
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))   # make every score positive in a way that keeps the ordering
    return e / e.sum(axis=-1, keepdims=True)   # divide each by the row total, so the row adds up to 1


# ----------------------------------------------------------------------------
#  PART 1 — Splitting the dimensions
# ----------------------------------------------------------------------------
WORDS = ["the", "bank", "approved", "the", "loan", "yesterday"]   # the six-word sentence we work through
D_MODEL, N_HEADS = 8, 4                    # 8 numbers per word, 4 specialists
D_HEAD = D_MODEL // N_HEADS                # each head gets a SLICE, not a copy

print("\n1) SPLITTING THE DIMENSIONS")   # a heading for the splitting part
print(f"   sentence        : {' '.join(WORDS)}")   # show the sentence we are working on
print(f"   numbers per word: {D_MODEL}")   # how many numbers describe each word in total
print(f"   heads           : {N_HEADS}")   # how many specialists we are going to run
print(f"   per head        : {D_MODEL} / {N_HEADS} = {D_HEAD}")   # how many numbers each specialist gets — divided, not copied

#  DIVIDED, not copied. That single design choice is why four perspectives
#  cost the same as one — proved in part 4.

embeddings = np.random.randn(len(WORDS), D_MODEL) * 0.6   # the words as numbers; random here, standing in for trained ones


# ----------------------------------------------------------------------------
#  PART 2 — Four heads, each with its own view
# ----------------------------------------------------------------------------
heads = [{"q": np.random.randn(D_MODEL, D_HEAD) * 0.8,   # give each specialist its own three sets of weights
          "k": np.random.randn(D_MODEL, D_HEAD) * 0.8,
          "v": np.random.randn(D_MODEL, D_HEAD) * 0.8} for _ in range(N_HEADS)]

outputs, all_weights = [], []   # somewhere to collect what each specialist produced
for head in heads:   # run the five attention steps once per specialist
    Q, K, V = embeddings @ head["q"], embeddings @ head["k"], embeddings @ head["v"]   # turn the words into this specialist's question, offer and content
    w = softmax(Q @ K.T / np.sqrt(D_HEAD))   # the same five steps as file 07
    all_weights.append(w)   # remember where this specialist sent its attention
    outputs.append(w @ V)   # blend the content together using this specialist's percentages

print("\n2) WHAT EACH HEAD LOOKED AT")   # a heading for what each specialist looked at
print("   (the word 'approved' — where did each head send its attention?)")   # explain which word's row of attention we are showing
row = WORDS.index("approved")   # find where the word 'approved' sits in the sentence
print(f"   {'':<9}" + "".join(f"{w:>11}" for w in WORDS))   # print the column headings, one per word
for h, w in enumerate(all_weights):   # go through the four specialists
    print(f"   head {h}  " + "".join(f"{w[row][j]:>10.0%} " for j in range(len(WORDS))))   # print this specialist's number and where it sent its attention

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
final = joined @ W_output   # mix the four specialists' findings together into one answer per word

print("\n3) COMBINING THEM")   # a heading for the combining step
print(f"   four heads x {D_HEAD} numbers = {joined.shape[1]} joined")   # how many numbers we had after gluing the four slices side by side
print(f"   after mixing            = {final.shape[1]} numbers per word")   # how many we have after mixing, which is back to the original width

#  Back to the committee: the four specialists have reported, and W_output is
#  the chairperson writing the combined recommendation.


# ----------------------------------------------------------------------------
#  PART 4 — PROOF that four heads cost the same as one
# ----------------------------------------------------------------------------
one_head = 3 * D_MODEL * D_MODEL           # Q, K, V at the full width
four_heads = N_HEADS * 3 * D_MODEL * D_HEAD   # four heads, each on a slice

print("\n4) THE COST")   # a heading for the cost comparison
print(f"   1 head using all {D_MODEL} numbers : {one_head:,} parameters")   # how many numbers one specialist using the full width would need
print(f"   {N_HEADS} heads using {D_HEAD} numbers each: {four_heads:,} parameters")   # how many four specialists on a slice each actually need
print(f"   identical? {one_head == four_heads}")   # check whether those two totals are the same

#  Four independent perspectives for exactly the same price. This is one of
#  the neatest ideas in the 2017 paper: you are not buying more capacity, you
#  are USING the capacity you already had more intelligently, by splitting it
#  into specialists.


# ----------------------------------------------------------------------------
#  PART 5 — Real models
# ----------------------------------------------------------------------------
print("\n5) HEADS IN REAL MODELS")   # a heading for the real-model table
print(f"   {'MODEL':<16}{'WIDTH':<9}{'HEADS':<8}{'PER HEAD':<11}LAYERS")   # column headings for the table below
for name, width, n_heads, layers in [   # four published models and their real configurations
    ("BERT base", 768, 12, 12),
    ("BERT large", 1024, 16, 24),
    ("GPT-2 small", 768, 12, 12),
    ("GPT-2 large", 1280, 20, 36),
]:
    print(f"   {name:<16}{width:<9}{n_heads:<8}{width // n_heads:<11}{layers}")   # print the model, its width, its head count, the split, and its depth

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
