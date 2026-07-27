# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 08 — MULTI-HEAD ATTENTION
# ==============================================================================
#
#  THE PROBLEM WITH ONE ATTENTION
#     File 07 built self-attention: every word looks at every other word and takes
#     a weighted blend. It works. But notice the limitation — each word gets ONE
#     attention budget of 100% to spend.
#     Now read this sentence:
#         "The bank that approved the loan yesterday has increased its rates."
#     To understand "has", the model needs to track several different things at
#     once:
#         GRAMMAR   which noun is the subject of "has"?     -> "bank"
#         MEANING   what topic are we discussing?            -> rates, lending
#         TIME      when did this happen?                    -> "yesterday"
#         REFERENCE what does "its" point at?                -> "bank"
#     One attention head must choose. Spend 90% on grammar and you have 10% left
#     for everything else. These are genuinely different questions and they
#     compete for the same budget.
#
#  THE FIX: RUN SEVERAL ATTENTIONS AT ONCE
#     Multi-head attention runs several independent attention mechanisms side by
#     side. Each gets its OWN Q, K and V weights, so each can specialise. Then
#     their outputs are joined back together.
#     Think of a loan committee. Rather than one generalist reading the file, you
#     send it to four specialists — a credit analyst, a fraud officer, a legal
#     reviewer and a market analyst. Each reads the SAME document but notices
#     different things. Then they combine their findings.
#
#  THE ELEGANT PART: IT IS FREE
#     You might expect four heads to cost four times as much. They do not.
#     Instead of four heads each looking at all 64 numbers, you give each head 16
#     numbers — the dimension is SPLIT, not duplicated. Total work is unchanged.
#     You get four perspectives for the price of one.
#
#  ABOUT THIS FILE
#     We build four heads by hand, watch each develop a different attention
#     pattern on the same sentence, join them back together, and prove the
#     parameter count is identical to single-head attention.
# ==============================================================================

import numpy as np                                     # for working with grids of numbers
from observability import observe            # our one-line tracing helper (from Day 1)

np.random.seed(7)                                      # fixed randomness so your results match these notes
np.set_printoptions(precision=2, suppress=True)        # print numbers readably


def softmax(x):                                        # turns scores into percentages that sum to 1
    shifted = x - np.max(x, axis=-1, keepdims=True)    # subtract the max for numerical safety
    exponentiated = np.exp(shifted)                    # exponentiate so bigger scores dominate
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)   # normalise each row


# ------------------------------------------------------------------------------
#  PART 1 — The sentence, and the split
# ------------------------------------------------------------------------------
print("\n1) SPLITTING THE DIMENSIONS ACROSS HEADS")    # heading

words = ["the", "bank", "approved", "the", "loan", "yesterday"]   # our test sentence
n_words = len(words)                                   # how many tokens
d_model = 8                                            # total numbers describing each word
n_heads = 4                                            # how many specialists we want
d_head = d_model // n_heads                            # numbers each specialist gets

print(f"   sentence          : {' '.join(words)}")     # show the sentence
print(f"   numbers per word  : {d_model}")             # the model dimension
print(f"   number of heads   : {n_heads}")             # how many specialists
print(f"   numbers per head  : {d_model} / {n_heads} = {d_head}")   # the split

print("\n   >> The dimensions are DIVIDED between heads, not copied.")   # the crucial design detail
print("      Four heads with 2 numbers each, not four heads with 8 each.")   # made concrete
print("      That is why multi-head attention costs the same as single-head.")   # the payoff

embeddings = np.random.randn(n_words, d_model) * 0.6   # the words as numbers (random stands in for trained)


# ------------------------------------------------------------------------------
#  PART 2 — Each head gets its own weights
# ------------------------------------------------------------------------------
print("\n2) GIVING EACH HEAD ITS OWN VIEW")            # heading

heads = []                                             # will hold each head's three weight matrices
for h in range(n_heads):                               # build one set of weights per head
    heads.append({                                     # each head is a small dictionary
        "W_query": np.random.randn(d_model, d_head) * 0.8,   # its own query weights
        "W_key": np.random.randn(d_model, d_head) * 0.8,     # its own key weights
        "W_value": np.random.randn(d_model, d_head) * 0.8,   # its own value weights
    })

print(f"   built {n_heads} heads, each with its own W_query, W_key and W_value")   # what we made
print(f"   each matrix is {d_model} x {d_head}")       # the shape of each
print("\n   Because the weights differ, each head will learn to notice something")   # why they specialise
print("   different. Nobody assigns the roles — they emerge from training.")         # an important point


# ------------------------------------------------------------------------------
#  PART 3 — Running all four heads
# ------------------------------------------------------------------------------
print("\n3) EACH HEAD ATTENDS DIFFERENTLY")            # heading


def attention(x, W_query, W_key, W_value):             # the exact mechanism from file 07
    Q = x @ W_query                                    # what each word is looking for
    K = x @ W_key                                      # what each word advertises
    V = x @ W_value                                    # what each word carries
    scores = (Q @ K.T) / np.sqrt(W_key.shape[-1])      # score, then scale
    weights = softmax(scores)                          # turn scores into percentages
    return weights @ V, weights                        # the blended output, and the map


head_outputs = []                                      # each head's output
head_maps = []                                         # each head's attention map
for h, head in enumerate(heads):                       # run every head on the SAME sentence
    output, weights = attention(embeddings, head["W_query"], head["W_key"], head["W_value"])
    head_outputs.append(output)                        # keep its output
    head_maps.append(weights)                          # keep its attention map

target = 2                                             # let us examine the word "approved"
print(f"   comparing what each head looks at when processing '{words[target]}':\n")   # the comparison

print(f"   {'':<10}" + "".join(f"{w:>11}" for w in words))   # column headings: the words
print("   " + "-" * 76)                                # a divider line
for h in range(n_heads):                               # one row per head
    row = "".join(f"{head_maps[h][target][j]:>10.0%} " for j in range(n_words))   # its attention percentages
    print(f"   head {h}   {row}")                      # print the row

print("\n   Each row spends its own 100% budget differently. Same word, same")   # what to notice
print("   sentence, four different opinions about what is relevant.\n")           # the whole point

for h in range(n_heads):                               # summarise each head's strongest link
    focus = int(np.argmax(head_maps[h][target]))       # which word it attends to most
    strength = head_maps[h][target][focus]             # how strongly
    print(f"      head {h} focuses on '{words[focus]}' ({strength:.0%})")   # report it

print("\n   >> These heads are UNTRAINED, so the specialisations are arbitrary.")   # honest caveat
print("      In a trained model researchers have found genuinely interpretable")     # what happens for real
print("      heads: one tracking subject-verb agreement, one following pronouns,")   # documented examples
print("      one attending to the previous token, one spotting sentence boundaries.")   # more examples


# ------------------------------------------------------------------------------
#  PART 4 — Joining the heads back together
# ------------------------------------------------------------------------------
print("\n4) COMBINING THE HEADS")                      # heading

with observe("multi head attention", heads=n_heads, d_model=d_model) as step:   # record it
    concatenated = np.concatenate(head_outputs, axis=-1)   # glue the four outputs side by side
    step.result(combined_shape=list(concatenated.shape))   # record the joined shape

print(f"   each head produced : {n_words} words x {d_head} numbers")   # one head's output shape
print(f"   glued together     : {n_words} words x {concatenated.shape[1]} numbers")   # after concatenation
print(f"   back to the original width of {d_model} — nothing lost, nothing added")   # the tidy result

W_output = np.random.randn(d_model, d_model) * 0.5     # a final learned mixing matrix
final = concatenated @ W_output                        # let the heads' findings interact

print("\n   One more learned matrix (W_output) mixes the four heads' findings")   # what the last step does
print("   together, so the model can combine what the specialists each noticed.")   # why it is needed
print(f"   final shape: {final.shape[0]} words x {final.shape[1]} numbers")         # the output shape
print("\n   >> Back to the committee analogy: the four specialists have reported,")   # the analogy again
print("      and W_output is the chairperson writing the combined recommendation.")   # made concrete


# ------------------------------------------------------------------------------
#  PART 5 — PROOF that four heads cost the same as one
# ------------------------------------------------------------------------------
print("\n5) THE COST — FOUR PERSPECTIVES, ONE PRICE")   # heading

single_head_params = 3 * d_model * d_model             # one head using the full width, for Q, K and V
multi_head_params = n_heads * 3 * d_model * d_head     # four heads, each using a slice

print(f"   {'DESIGN':<34}{'PARAMETERS'}")              # column titles
print("   " + "-" * 50)                                # a divider line
print(f"   {'1 head using all ' + str(d_model) + ' numbers':<34}{single_head_params:,}")   # single head
print(f"   {str(n_heads) + ' heads using ' + str(d_head) + ' numbers each':<34}{multi_head_params:,}")   # multi head
print(f"\n   identical? {single_head_params == multi_head_params}")   # the proof

print("\n   >> Four independent perspectives for exactly the same parameter cost.")   # the elegance
print("      This is one of the neatest ideas in the 2017 paper: you are not")        # why it is clever
print("      buying more capacity, you are USING the capacity you already had")       # what actually changes
print("      more intelligently, by splitting it into specialists.")                  # stated plainly


# ------------------------------------------------------------------------------
#  PART 6 — How many heads do real models use?
# ------------------------------------------------------------------------------
print("\n6) HEADS IN REAL MODELS")                     # heading

real_models = [                                        # published configurations
    ("BERT base", 768, 12, 12),
    ("BERT large", 1024, 16, 24),
    ("GPT-2 small", 768, 12, 12),
    ("GPT-3", 12288, 96, 96),
]

print(f"   {'MODEL':<14}{'WIDTH':<9}{'HEADS':<8}{'LAYERS':<9}{'NUMBERS PER HEAD'}")   # column titles
print("   " + "-" * 58)                                # a divider line
for name, width, n_head, layers in real_models:        # go through each model
    per_head = width // n_head                         # the split each head receives
    print(f"   {name:<14}{width:<9,}{n_head:<8}{layers:<9}{per_head}")   # print the row

print("\n   >> Notice the numbers-per-head column stays around 64 to 128 even as")   # a real pattern
print("      models grow enormously. Bigger models add MORE heads and MORE")          # how they scale
print("      layers rather than making each head wider.")                             # the design choice
print("   >> GPT-3 runs 96 heads in each of 96 layers: 9,216 attention patterns")     # the scale
print("      computed for every single token you send it.")                           # made vivid


# ==============================================================================
#  KEY TAKEAWAY
#     One attention head has one 100% budget, so it must trade off grammar
#     against meaning against reference. Multi-head attention runs several
#     independent heads so each can specialise, then combines their findings.
#     The dimensions are SPLIT between heads rather than duplicated, so N heads
#     cost exactly the same as one — we proved the parameter counts are identical.
#     A final learned matrix mixes the heads' outputs back together.
#     Real models use 12 to 96 heads, each working with roughly 64 to 128 numbers.
#     YOU HAVE NOW BUILT THE COMPLETE ATTENTION MECHANISM. Files 06 to 08 together
#     contain everything that makes a transformer work. What follows is how those
#     blocks get arranged (file 09) and how the text is prepared (file 10).
# ==============================================================================

# -> 8 numbers per word split into 4 heads of 2 numbers each
# -> the four heads produce four different attention patterns on the same word
# -> concatenating them returns to the original width of 8
# -> 4 heads and 1 head have exactly the same parameter count
# -> real models keep 64-128 numbers per head and add heads as they grow
