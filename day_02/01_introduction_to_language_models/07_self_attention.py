# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 07 — SELF-ATTENTION
# ============================================================================
#
#  THIS IS THE ONE
#     Understand this file and you understand the core of every modern
#     language model. Everything else — layers, scale, training — is
#     engineering around this single mechanism.
#
#  THE PROBLEM IT SOLVES
#     Read this and answer instantly:
#         "The bank approved the loan because IT had a strong credit history."
#     Does "it" mean the bank or the loan?
#     You knew: the loan. You did it by looking BACK at the other words and
#     deciding which ones matter. You paid attention to some and ignored
#     others. That is the whole idea.
#
#  THE LIBRARY ANALOGY — learn this and the jargon stops being scary
#     QUERY (Q)  what I am looking for    "I am 'it' — what do I refer to?"
#     KEY   (K)  what each book advertises  every word's "here is what I am"
#     VALUE (V)  what the book actually says  the content you take away
#     You compare your QUERY against every KEY, and take a mix of the VALUES,
#     weighted by how well each key matched. That is it.
#
#  THE FIVE STEPS
#     1. make Q, K, V   2. score every query against every key
#     3. scale          4. softmax into percentages   5. mix the values
#
#  ABOUT THIS FILE
#     All five steps by hand on a five-word sentence, then the pronoun puzzle
#     above, solved and inspectable.
# ============================================================================

import numpy as np   # a library for working with grids of numbers

np.random.seed(42)   # fix the randomness so your numbers match these notes


def softmax(x):   # a helper turning a row of scores into percentages that add up to 100%
    #  turn a row of scores into percentages that add up to 100%
    shifted = x - x.max(axis=-1, keepdims=True)   # keeps the maths stable
    e = np.exp(shifted)   # make every score positive in a way that keeps the ordering
    return e / e.sum(axis=-1, keepdims=True)   # divide each by the row total, so the row adds up to 1


# ----------------------------------------------------------------------------
#  PART 1 — The sentence as numbers
# ----------------------------------------------------------------------------
WORDS = ["the", "bank", "approved", "the", "loan"]   # the five-word sentence we work through by hand
EMBEDDINGS = np.array([   # each word as four numbers, written out below
    [0.1, 0.0, 0.1, 0.0],      # "the"      glue word, little meaning
    [0.9, 0.8, 0.1, 0.2],      # "bank"     an institution
    [0.2, 0.1, 0.9, 0.7],      # "approved" an action
    [0.1, 0.0, 0.1, 0.0],      # "the"      the same glue word again
    [0.8, 0.9, 0.2, 0.3],      # "loan"     a product, deliberately near "bank"
])
n, d_model = EMBEDDINGS.shape   # find out how many words there are and how many numbers describe each

print("\n1) THE SENTENCE AS NUMBERS")   # a heading for the starting numbers
for word, vector in zip(WORDS, EMBEDDINGS):   # walk the words and their numbers together
    print(f"   {word:<11}{vector}")   # print each word next to its four numbers

#  "bank" and "loan" have similar numbers on purpose — they are related.
#  Both copies of "the" are identical here: we left positional encoding out
#  of this file (file 06) so the attention maths stays readable.


# ----------------------------------------------------------------------------
#  PART 2 — Make Q, K and V (step 1 of 5)
# ----------------------------------------------------------------------------
W_query = np.random.randn(d_model, d_model) * 0.5   # all three are LEARNED
W_key = np.random.randn(d_model, d_model) * 0.5     # during training; they
W_value = np.random.randn(d_model, d_model) * 0.5   # start random, as here

Q = EMBEDDINGS @ W_query       # every word asks its question
K = EMBEDDINGS @ W_key         # every word advertises what it offers
V = EMBEDDINGS @ W_value       # every word carries its content

print("\n2) THREE VIEWS OF EACH WORD")   # a heading for the three views
print(f"   {'WORD':<11}QUERY (what I am looking for)")   # column headings for the table below
for word, q in zip(WORDS, Q):   # walk the words and their questions together
    print(f"   {word:<11}{np.round(q, 2)}")   # print each word next to the question it is asking

#  These three weight matrices are exactly what training adjusts. Nothing else
#  in attention is learned — the rest is fixed arithmetic.


# ----------------------------------------------------------------------------
#  PART 3 — Score, scale, softmax (steps 2, 3 and 4)
# ----------------------------------------------------------------------------
scores = Q @ K.T               # every query against every key
scaled = scores / np.sqrt(d_model)   # step 3: keep the numbers manageable
weights = softmax(scaled)      # step 4: turn them into percentages

print("\n3) WHO LOOKS AT WHOM (as percentages)")   # a heading for the attention grid
print(f"   {'':<11}" + "".join(f"{w:>9}" for w in WORDS))   # print the column headings, one per word
for i, word in enumerate(WORDS):   # one row of the grid per word
    print(f"   {word:<11}" + "".join(f"{weights[i][j]:>8.0%} " for j in range(n)))   # print the word, then how much of its attention went to each other word

#  Read a ROW as: "when processing this word, how much does each other word
#  matter to me?" Every row adds up to 100%.
#
#  WHY DIVIDE BY THE SQUARE ROOT (step 3)? Without it, longer vectors produce
#  bigger raw scores, softmax turns those into something very close to
#  100%/0%, and training stalls because there is no gradient left to learn
#  from. It is a small detail with a large effect — hence the name of the
#  operation: SCALED dot-product attention.


# ----------------------------------------------------------------------------
#  PART 4 — Mix the values (step 5)
# ----------------------------------------------------------------------------
output = weights @ V   # blend the words' content together, weighted by those percentages

print("\n4) THE RESULT")   # a heading for the result
print(f"   {'WORD':<11}{'BEFORE':<26}AFTER")   # column headings for the before-and-after table
for i, word in enumerate(WORDS):   # go through the words one at a time
    print(f"   {word:<11}{str(np.round(EMBEDDINGS[i], 2)):<26}"   # print the word, its numbers before attention, and after
          f"{np.round(output[i], 2)}")

#  Every word now carries a blend of the words it attended to. The word "loan"
#  no longer means "loan in general" — it means "loan, in a sentence where a
#  bank approved it". THAT is contextual meaning, and it is exactly what Day 1
#  file 08's fixed embeddings could not do.


# ----------------------------------------------------------------------------
#  PART 5 — The pronoun puzzle, solved
# ----------------------------------------------------------------------------
#  The weights above came from RANDOM matrices, so they mean nothing yet. Here
#  we hand-build embeddings resembling what a TRAINED model would hold, to
#  show what attention looks like once it works.
SENTENCE = ["the", "bank", "approved", "loan", "because", "it", "had",   # a nine-word sentence containing the pronoun we want resolved
            "credit", "history"]
TRAINED = np.array([   # hand-built numbers resembling what a TRAINED model would hold
    [0.10, 0.10, 0.10, 0.10, 0.10, 0.00],   # the
    [0.90, 0.20, 0.10, 0.80, 0.10, 0.00],   # bank
    [0.10, 0.90, 0.10, 0.10, 0.20, 0.00],   # approved
    [0.20, 0.10, 0.95, 0.20, 0.90, 0.10],   # loan
    [0.00, 0.10, 0.10, 0.10, 0.00, 0.90],   # because
    [0.15, 0.10, 0.90, 0.15, 0.95, 0.10],   # it  <- built close to "loan"
    [0.10, 0.80, 0.10, 0.10, 0.10, 0.10],   # had
    [0.30, 0.10, 0.40, 0.60, 0.20, 0.00],   # credit
    [0.30, 0.10, 0.30, 0.50, 0.20, 0.00],   # history
])
SHARPNESS = 6.0                # trained models are far more confident than random ones

trained_weights = softmax(TRAINED @ TRAINED.T * SHARPNESS   # run the same attention maths on those trained-looking numbers
                          / np.sqrt(TRAINED.shape[1]))
it_row = trained_weights[SENTENCE.index("it")]   # pull out just the row showing where the word 'it' looked

print("\n5) WHAT DOES 'it' POINT AT?")   # a heading for the pronoun question
print("   'the bank approved the loan because IT had a strong credit history'")   # show the sentence we are asking about
for word, weight in zip(SENTENCE, it_row):   # walk every word and how much attention 'it' gave it
    mark = "  <- itself" if word == "it" else ""   # flag the word 'it' itself, since every word attends to itself somewhat
    print(f"   {word:<10}{weight:>5.0%}  {'#' * int(weight * 60)}{mark}")   # print the word, its share of attention, and a bar you can eyeball

others = sorted(((w, s) for w, s in zip(SENTENCE, it_row) if w != "it"),   # sort every word except 'it' itself, strongest attention first
                key=lambda pair: -pair[1])
print(f"\n   ignoring itself, 'it' points at '{others[0][0]}' "   # print the winner and the runner-up, so the margin is visible
      f"({others[0][1]:.0%}) against '{others[1][0]}' ({others[1][1]:.0%})")

#  Every token attends to itself somewhat — that is normal.
#  Ignoring that, the model resolved the pronoun correctly and decisively.
#
#  THIS is what attention buys you. Not a vague notion of "focus" — a
#  concrete, INSPECTABLE decision about which words belong together. When a
#  model gets something wrong, attention maps are one of the few windows into
#  why, which is exactly the skill Day 10 needs for debugging agents.


# ============================================================================
#  KEY TAKEAWAY
#     Self-attention: every word asks a QUERY, compares it against every KEY,
#     and takes a weighted mix of the VALUES. Five steps, all arithmetic, and
#     only three weight matrices are ever learned.
#     WHAT IT BUYS: contextual meaning. The same word gets different numbers
#     in different sentences — the limit that ended Day 1 file 08.
#     AND IT IS READABLE, which almost nothing else in a model is.
# ============================================================================

# -> every row of the attention grid adds up to 100%
# -> dividing by the square root keeps softmax from saturating and stalling
# -> after attention, "loan" means "loan, in a sentence where a bank approved it"
# -> given trained-looking embeddings, "it" resolves to "loan" decisively
