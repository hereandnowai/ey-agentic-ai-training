# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 07 — SELF-ATTENTION
# ==============================================================================
#
#  THIS IS THE ONE
#     If you understand this file, you understand the core of every modern
#     language model. Everything else — the layers, the scale, the training — is
#     engineering around this single mechanism.
#
#  THE PROBLEM ATTENTION SOLVES
#     Read this sentence and answer instantly:
#         "The bank approved the loan because IT had a strong credit history."
#     What does "it" refer to — the bank, or the loan?
#     You knew immediately: the loan. You did it by looking BACK at the other
#     words and deciding which ones matter for understanding "it". You paid
#     attention to some words and ignored others.
#     That is the whole idea, and now we make a computer do it.
#
#  THE LIBRARY ANALOGY (learn this and the jargon stops being scary)
#     Self-attention works exactly like looking something up in a library.
#       QUERY  (Q)  what I am looking for        -> "I am the word 'it', what do I refer to?"
#       KEY    (K)  what each book advertises    -> every word's "here is what I offer"
#       VALUE  (V)  what the book actually says  -> the content you take away
#     For each word: compare my QUERY against every KEY to get a relevance score,
#     turn those scores into percentages, then take a weighted blend of the VALUES.
#     Q, K and V are not mysterious. They are three different views of the same
#     word, produced by three sets of learned weights.
#
#  THE FIVE STEPS
#     1. make Q, K, V for every word
#     2. score  = Q dot K            (how relevant is each word to me?)
#     3. scale  = score / sqrt(d)    (stop the numbers getting too large)
#     4. weights = softmax(scaled)   (turn scores into percentages summing to 1)
#     5. output = weights x V        (a blend of the words that matter)
#
#  ABOUT THIS FILE
#     We do all five steps in plain arithmetic on a real banking sentence, print
#     every intermediate number, and read the resulting attention map. Then we
#     show why step 3 exists, and why this is called SELF-attention.
# ==============================================================================

import numpy as np                                     # for working with grids of numbers
from observability import observe            # our one-line tracing helper (from Day 1)

np.random.seed(42)                                     # fixed randomness so your results match these notes
np.set_printoptions(precision=2, suppress=True)        # print numbers readably, no scientific notation


# ------------------------------------------------------------------------------
#  PART 1 — Our sentence, as embeddings
# ------------------------------------------------------------------------------
print("\n1) THE SENTENCE AS NUMBERS")                  # heading

words = ["the", "bank", "approved", "the", "loan"]     # a short banking sentence
n_words = len(words)                                   # how many tokens we have
d_model = 4                                            # how many numbers describe each word (tiny, so it prints)

#  In a real model these come from the embedding table (Day 1, file 08) with the
#  positional encoding from file 06 already added. We use small handmade numbers
#  so that every step below is readable.
embeddings = np.array([
    [0.1, 0.0, 0.1, 0.0],                              # "the"      - a glue word, little meaning
    [0.9, 0.8, 0.1, 0.2],                              # "bank"     - an institution
    [0.2, 0.1, 0.9, 0.7],                              # "approved" - an action
    [0.1, 0.0, 0.1, 0.0],                              # "the"      - the same glue word again
    [0.8, 0.9, 0.2, 0.3],                              # "loan"     - a financial product, near "bank"
])

print(f"   {'WORD':<12}{'ITS EMBEDDING'}")             # column titles
print("   " + "-" * 40)                                # a divider line
for word, vector in zip(words, embeddings):            # walk through the sentence
    print(f"   {word:<12}{vector}")                    # print each word with its numbers

print("\n   Note 'bank' and 'loan' have similar numbers — they are related.")   # a deliberate design
print("   Note both copies of 'the' are identical here (we left positional")     # simplification note
print("   encoding out of this file so the attention maths stays readable).")    # why we did that


# ------------------------------------------------------------------------------
#  PART 2 — Making Query, Key and Value
# ------------------------------------------------------------------------------
print("\n2) MAKING Q, K AND V")                        # heading

d_k = 4                                                # the size of the query and key vectors

W_query = np.random.randn(d_model, d_k) * 0.5          # learned weights that produce queries
W_key = np.random.randn(d_model, d_k) * 0.5            # learned weights that produce keys
W_value = np.random.randn(d_model, d_k) * 0.5          # learned weights that produce values

Q = embeddings @ W_query                               # every word asks its question
K = embeddings @ W_key                                 # every word advertises what it offers
V = embeddings @ W_value                               # every word carries its content

print("   Three sets of weights turn each embedding into three different views:")   # explain the step
print(f"      W_query : {W_query.shape[0]}x{W_query.shape[1]} numbers, LEARNED during training")   # the shapes
print(f"      W_key   : {W_key.shape[0]}x{W_key.shape[1]} numbers, LEARNED during training")       # same
print(f"      W_value : {W_value.shape[0]}x{W_value.shape[1]} numbers, LEARNED during training")   # same

print(f"\n   {'WORD':<12}{'QUERY (what I seek)'}")     # column titles
print("   " + "-" * 40)                                # a divider line
for word, q in zip(words, Q):                          # show each word's query
    print(f"   {word:<12}{q}")                         # print it

print("\n   >> In a real model these three weight matrices are exactly what")   # what actually gets learned
print("      training adjusts. They start random, as they are here.")            # tie back to file 01


# ------------------------------------------------------------------------------
#  PART 3 — Scoring: how relevant is every word to every other word?
# ------------------------------------------------------------------------------
print("\n3) SCORING (step 2 of 5)")                    # heading

scores = Q @ K.T                                       # every query compared against every key

print("   Every word's QUERY is compared against every word's KEY.")   # what we just did
print("   A high number means 'this word is relevant to me'.\n")        # how to read it

print(f"   {'':<12}" + "".join(f"{w:>10}" for w in words))   # column headings: the keys
for i, word in enumerate(words):                       # one row per query word
    row = "".join(f"{scores[i][j]:>10.2f}" for j in range(n_words))   # its scores against every key
    print(f"   {word:<12}{row}")                       # print the row

print("\n   Read a ROW as: 'when processing this word, how much does each")   # how to read the grid
print("   other word matter to me?'")                                          # stated plainly


# ------------------------------------------------------------------------------
#  PART 4 — Scaling, and why it is not optional
# ------------------------------------------------------------------------------
print("\n4) SCALING (step 3 of 5)")                    # heading

scaled = scores / np.sqrt(d_k)                         # divide by the square root of the key size

print(f"   We divide every score by sqrt(d_k) = sqrt({d_k}) = {np.sqrt(d_k):.2f}")   # the operation
print(f"   biggest score before scaling: {scores.max():.2f}")     # before
print(f"   biggest score after scaling : {scaled.max():.2f}\n")   # after

print("   WHY BOTHER? Because of what softmax does to large numbers.")   # motivate it


def softmax(x):                                        # turns a row of scores into percentages
    shifted = x - np.max(x, axis=-1, keepdims=True)    # subtract the max for numerical safety
    exponentiated = np.exp(shifted)                    # exponentiate, making big scores dominate
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)   # divide so the row sums to 1


demo_small = np.array([1.0, 2.0, 3.0])                 # modest scores
demo_large = demo_small * 20                           # what happens without scaling in a big model
print(f"      modest scores {demo_small}  -> {softmax(demo_small)}")   # a healthy spread
print(f"      large scores  {demo_large} -> {softmax(demo_large)}")    # collapsed to one winner
print("\n   >> With large scores, softmax gives one word 100% and the rest 0%.")   # the failure mode
print("      The model stops blending information and can barely learn, because")   # why it is harmful
print("      the corrections that flow back become almost zero.")                   # the training damage
print("   >> Bigger models use bigger d_k, so without scaling this WOULD happen.")  # why it scales with size
print("      That is the entire reason for the divide. It is not decoration.")      # the point


# ------------------------------------------------------------------------------
#  PART 5 — Attention weights: the percentages
# ------------------------------------------------------------------------------
print("\n5) ATTENTION WEIGHTS (step 4 of 5)")          # heading

weights = softmax(scaled)                              # turn each row of scores into percentages

print("   Each ROW now adds up to 100% — an attention budget being spent.\n")   # how to read it

print(f"   {'':<12}" + "".join(f"{w:>10}" for w in words) + f"{'SUM':>8}")   # column headings
for i, word in enumerate(words):                       # one row per word
    row = "".join(f"{weights[i][j]:>9.0%} " for j in range(n_words))   # its attention percentages
    print(f"   {word:<12}{row}{weights[i].sum():>7.2f}")   # print the row and confirm it sums to 1

print("\n   READING THE MAP")                          # how to interpret it
for i, word in enumerate(words):                       # for each word
    focus = int(np.argmax(weights[i]))                 # which word it attends to most
    print(f"      when processing '{word}', it looks mostly at "   # report the strongest link
          f"'{words[focus]}' ({weights[i][focus]:.0%})")           # and how strongly

print("\n   >> These weights are UNTRAINED — the three weight matrices are still")   # important caveat
print("      random, so the pattern here is arbitrary. In a trained model this")      # what changes
print("      map becomes meaningful: 'it' would point at the noun it refers to,")     # what it becomes
print("      and 'approved' would point at who approved and what was approved.")      # concrete examples


# ------------------------------------------------------------------------------
#  PART 6 — The output: a blend of what matters
# ------------------------------------------------------------------------------
print("\n6) THE OUTPUT (step 5 of 5)")                 # heading

with observe("self attention forward pass", words=words) as step:   # record the mechanism
    output = weights @ V                               # each word becomes a weighted blend of the values
    step.result(shape=list(output.shape))              # record the resulting shape

print("   Each word's new representation is a blend of the VALUES of the words")   # what happened
print("   it paid attention to, mixed in exactly those percentages.\n")            # how it was mixed

print(f"   {'WORD':<12}{'BEFORE (its own embedding)':<32}{'AFTER ATTENTION'}")   # column titles
print("   " + "-" * 72)                                # a divider line
for word, before, after in zip(words, embeddings, output):   # compare each word before and after
    print(f"   {word:<12}{str(before):<32}{after}")    # print both

print("\n   >> THIS IS THE PAYOFF. Every word's numbers have been updated using")   # the key result
print("      the words around it. 'bank' now carries a trace of 'loan'; the two")    # a concrete example
print("      copies of 'the' can end up different because their neighbours differ.")  # context-sensitivity
print("   >> This is CONTEXT. The same word gets different numbers in different")     # the big idea
print("      sentences — which is exactly what Day 1's static embeddings could")      # contrast with Day 1
print("      never do. In file 08 of Day 1, 'bank' had ONE fixed vector forever.")    # the limitation removed


# ------------------------------------------------------------------------------
#  PART 6b — WHAT A TRAINED ATTENTION MAP LOOKS LIKE
# ------------------------------------------------------------------------------
#  The map above was flat because our weights are random. So let us answer the
#  question this file opened with:
#
#     "The bank approved the loan because IT had a strong credit history."
#
#  Below, instead of random weights, we hand-build embeddings of the kind a
#  TRAINED model would have learned — where the pronoun "it" has been pulled
#  close to the thing it refers to. The attention maths is unchanged; only the
#  numbers going in are now meaningful rather than random.
# ------------------------------------------------------------------------------
print("\n6b) WHAT IT LOOKS LIKE ONCE TRAINED")         # heading

sentence = ["bank", "approved", "loan", "because", "it", "had", "credit", "history"]   # the full clause

#  Six made-up meaning dimensions. Read column 3 and 5: "loan" and "it" share a
#  signature, which is what a model learns when it works out they co-refer.
trained_embeddings = np.array([
    [0.90, 0.20, 0.10, 0.80, 0.10, 0.00],              # bank      - an institution
    [0.10, 0.90, 0.10, 0.10, 0.20, 0.00],              # approved  - an action
    [0.20, 0.10, 0.95, 0.20, 0.90, 0.10],              # loan      - the product being discussed
    [0.00, 0.10, 0.10, 0.10, 0.00, 0.90],              # because   - a connective
    [0.15, 0.10, 0.90, 0.15, 0.95, 0.10],              # it        - pulled close to "loan"
    [0.10, 0.80, 0.10, 0.10, 0.10, 0.10],              # had       - an action
    [0.30, 0.10, 0.40, 0.60, 0.20, 0.00],              # credit
    [0.30, 0.10, 0.30, 0.50, 0.20, 0.00],              # history
])

SHARPNESS = 6.0                                        # trained models produce far more confident scores
trained_scores = (trained_embeddings @ trained_embeddings.T) * SHARPNESS / np.sqrt(trained_embeddings.shape[1])
trained_weights = softmax(trained_scores)              # the same softmax as before

it_index = sentence.index("it")                        # the position of the pronoun
it_attention = trained_weights[it_index]               # the row showing what "it" looks at

print("   the sentence: 'the bank approved the loan because IT had a strong")   # remind them of the sentence
print("   credit history' — so what does 'it' point at?\n")                      # the question

print(f"   {'WORD':<12}{'ATTENTION FROM \'it\''}")     # column titles
print("   " + "-" * 46)                                # a divider line
for word, weight in zip(sentence, it_attention):       # walk through every word
    marker = "  <- itself" if word == "it" else ""     # flag the self-attention entry
    bar = "#" * int(weight * 60)                       # a bar so the winner is obvious
    print(f"   {word:<12}{weight:>5.0%}  {bar}{marker}")   # print the row

others = [(w, s) for w, s in zip(sentence, it_attention) if w != "it"]   # everything except itself
others.sort(key=lambda pair: -pair[1])                 # strongest first
winner, winner_score = others[0]                       # the word it refers to
runner_up, runner_score = others[1]                    # the next best

print(f"\n   Every token attends to itself somewhat — that is normal and expected.")   # explain the self entry
print(f"   Ignoring itself, 'it' points at '{winner}' with {winner_score:.0%},")        # the answer
print(f"   against just {runner_score:.0%} for the next word ('{runner_up}').")         # the margin
print(f"   That is a {winner_score / runner_score:.0f}x margin. The model resolved the pronoun.")   # how decisive

print("\n   >> THIS is what attention buys you. Not a vague notion of 'focus' —")   # the real significance
print("      a concrete, inspectable decision about which words belong together.")   # what it produces
print("   >> And you can READ it. When a model gets something wrong, attention")     # the practical value
print("      maps are one of the few windows into why. That matters on Day 10,")     # forward link
print("      where we debug agents that misbehave.")                                  # where it returns


# ------------------------------------------------------------------------------
#  PART 7 — Why "SELF"-attention, and the whole thing in one line
# ------------------------------------------------------------------------------
print("\n7) WHY 'SELF', AND THE WHOLE MECHANISM IN ONE LINE")   # heading

print("   It is SELF-attention because Q, K and V all come from the SAME")   # explain the name
print("   sentence — the sentence is examining itself. When Q comes from one")   # the contrast
print("   sentence and K, V from another (say, English attending to French),")    # cross-attention
print("   it is called CROSS-attention. Same maths, different sources.\n")        # same mechanism


def self_attention(x, Wq, Wk, Wv):                     # the entire mechanism, complete
    q, k, v = x @ Wq, x @ Wk, x @ Wv                   # step 1: three views of the input
    s = (q @ k.T) / np.sqrt(k.shape[-1])               # steps 2 and 3: score, then scale
    a = softmax(s)                                     # step 4: turn scores into percentages
    return a @ v                                       # step 5: blend the values


check = self_attention(embeddings, W_query, W_key, W_value)   # run the compact version
print("   the complete mechanism is five lines of arithmetic:")   # emphasise the simplicity
print("      q, k, v = x @ Wq, x @ Wk, x @ Wv")        # step 1
print("      s = (q @ k.T) / sqrt(d_k)")               # steps 2-3
print("      a = softmax(s)")                          # step 4
print("      out = a @ v")                             # step 5
print(f"\n   does it match what we built step by step? {np.allclose(check, output)}")   # prove it is the same

print("\n   >> That is it. That is the mechanism behind ChatGPT, Claude and")   # the scale reveal
print("      Gemini. A trained model does this with bigger matrices, many heads")   # what differs
print("      (file 08) and dozens of stacked layers — but the arithmetic on this")   # what stays the same
print("      page is complete and correct.")                                         # reassurance


# ==============================================================================
#  KEY TAKEAWAY
#     Self-attention lets every word look at every other word and take a weighted
#     blend of what it finds. Five steps: make Q/K/V, score, scale, softmax, blend.
#     Q, K, V are three learned views of the same word — query, key and value,
#     exactly like searching a library.
#     Scaling by sqrt(d_k) is essential: without it softmax collapses onto one
#     word and the model cannot learn.
#     THE RESULT IS CONTEXT. A word's numbers now depend on its neighbours, so
#     "bank" in a loan sentence differs from "bank" by a river. Day 1's embeddings
#     could never do this — one word, one fixed vector, forever.
#     NEXT: file 08 runs several attentions in parallel (multi-head), so the model
#     can track grammar, meaning and reference all at the same time.
# ==============================================================================

# -> Q, K and V are produced from the embeddings by three learned weight matrices
# -> the score grid shows every word's relevance to every other word
# -> a 20x larger score makes softmax collapse to 100%/0%, which is why we scale
# -> each attention row sums to exactly 1.00, an attention budget
# -> after attention every word's numbers have changed to reflect its context
# -> the compact five-line version matches the step-by-step result exactly
