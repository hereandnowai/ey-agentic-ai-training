# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 06 — THE TRANSFORMER ARCHITECTURE
# ==============================================================================
#
#  THE PAPER THAT CHANGED EVERYTHING
#     "Attention Is All You Need", Vaswani et al., Google, 2017.
#     Eight authors, twelve pages. Every model you have heard of — GPT, Claude,
#     Gemini, Llama, BERT — is a descendant of that paper. If you read one AI
#     paper in your career, read this one.
#     The title is a boast and a summary at the same time: the previous
#     generation used recurrence WITH a bit of attention bolted on. The paper's
#     claim was that you can throw the recurrence away entirely.
#
#  THE TWO PROBLEMS IT HAD TO SOLVE
#     From files 03 and 04, recurrence has two flaws:
#       1. it FORGETS across long distances (we measured this)
#       2. it CANNOT be parallelised — step 100 waits for step 99
#     Flaw 2 is the killer. It means training time scales with text length, so
#     internet-scale training is impossible no matter how much hardware you buy.
#
#  THE IDEA, IN ONE SENTENCE
#     Stop passing information along a chain. Instead let EVERY position look
#     DIRECTLY at every other position, all at the same time.
#
#     RNN  :  word1 -> word2 -> word3 -> word4      (a relay race, 4 steps)
#     TRANSFORMER:  every word sees every other word (one step, all at once)
#
#     Distance stops mattering — word 1 and word 500 are one hop apart, exactly
#     like word 1 and word 2. And because nothing waits for anything else, the
#     whole calculation is one big matrix multiplication, which is precisely what
#     GPUs are built to do.
#
#  THE PRICE
#     Nothing is free. Comparing every word with every other word means n x n
#     comparisons. Double the text, quadruple the work. That is why models have
#     a context limit, and why long contexts are expensive. We measure it below.
#
#  ABOUT THIS FILE
#     We walk the block diagram, measure the parallelism advantage, measure the
#     quadratic cost, then solve the problem the design creates — if everything
#     is seen at once, how does the model know word order? — with positional
#     encoding. File 07 then opens up attention itself.
# ==============================================================================

import numpy as np                                     # for working with grids of numbers
from observability import observe            # our one-line tracing helper (from Day 1)

np.random.seed(42)                                     # fixed randomness so your results match these notes


# ------------------------------------------------------------------------------
#  PART 1 — The block diagram
# ------------------------------------------------------------------------------
print("\n1) WHAT IS INSIDE A TRANSFORMER")             # heading

print("""
   TEXT IN:  "the bank approved the loan"
        |
   [1] TOKENIZER          split into tokens          (Day 1 file 01; more in file 10)
        |
   [2] EMBEDDINGS         each token -> a list of numbers    (Day 1 file 08)
        |
   [3] + POSITIONAL       add "where in the sentence am I?"  (part 4 below)
        |
   =============== TRANSFORMER BLOCK (repeated N times) ===============
   |    [4] SELF-ATTENTION     every token looks at every other token     |
   |             |              -> this is file 07                        |
   |    [5] ADD & NORMALISE    keep the original, steady the numbers      |
   |             |                                                       |
   |    [6] FEED FORWARD       a small network on each position           |
   |             |                                                       |
   |    [7] ADD & NORMALISE                                              |
   ====================================================================
        |
   [8] OUTPUT LAYER       -> probabilities for the next token
        |
   TEXT OUT: "approved"
""")

print("   THE PART THAT SURPRISES PEOPLE")             # a genuinely useful observation
print("     Only step [4] moves information BETWEEN words. Everything else")   # what attention does
print("     works on each position independently. Attention is the entire")     # how little else there is
print("     mechanism by which words in a sentence communicate.")               # stated plainly
print("\n   'N times' means the block is stacked. GPT-3 stacked it 96 times.")   # what depth means
print("   Each layer builds on what the layer below worked out.")                # why stacking helps


# ------------------------------------------------------------------------------
#  PART 2 — Measuring the parallelism advantage
# ------------------------------------------------------------------------------
print("\n2) WHY THIS TRAINS AND AN RNN DOES NOT")      # heading

print("   An RNN must take one step per word, in order — nothing can be skipped.")   # the constraint
print("   A transformer does all positions in a single matrix operation.\n")          # the alternative

print(f"   {'SENTENCE LENGTH':<20}{'RNN SEQUENTIAL STEPS':<24}{'TRANSFORMER STEPS'}")   # column titles
print("   " + "-" * 62)                                # a divider line
with observe("compare rnn vs transformer steps") as _step:   # record the comparison
    for length in [10, 100, 1000, 10000]:                  # increasingly long text
        print(f"   {str(length) + ' words':<20}{length:<24,}{1:<}")   # RNN needs one step each; transformer needs one

print("\n   >> The right-hand column never grows. That is the whole ball game.")   # the key insight
print("   >> A GPU can do millions of multiplications simultaneously, but it")     # what hardware offers
print("      cannot make step 99 happen before step 98. The transformer removed")   # the mismatch removed
print("      the waiting, which is what made internet-scale training possible.")    # the consequence


# ------------------------------------------------------------------------------
#  PART 3 — The price: quadratic cost
# ------------------------------------------------------------------------------
print("\n3) THE PRICE OF LOOKING AT EVERYTHING")       # heading

print("   If every token compares itself with every token, that is n x n work.\n")   # the arithmetic

print(f"   {'TOKENS':<12}{'COMPARISONS':<18}{'vs 1,000 TOKENS'}")   # column titles
print("   " + "-" * 48)                                # a divider line
baseline = 1000 * 1000                                 # our reference point
for n in [100, 1_000, 10_000, 100_000]:                # increasing context sizes
    comparisons = n * n                                # the attention cost
    ratio = comparisons / baseline                     # relative to the 1,000-token case
    print(f"   {n:<12,}{comparisons:<18,}{ratio:>8,.0f}x")   # print the row

print("\n   >> Ten times the text costs ONE HUNDRED times the attention work.")   # the quadratic sting
print("   >> This is why models advertise a context limit, why long documents")   # practical consequences
print("      cost more, and why 'just paste the whole policy manual in' is not")   # a common misconception
print("      a strategy. It is also precisely why RAG exists — instead of")        # the link to RAG
print("      enlarging the context, you retrieve only the parts that matter.")     # what RAG does
print("   >> That argument is the foundation of Days 5, 6 and 7.")                 # where we use this


# ------------------------------------------------------------------------------
#  PART 4 — The problem the design creates: where did word order go?
# ------------------------------------------------------------------------------
#  We removed the sequential chain, which is what carried order. So a plain
#  attention layer sees a BAG of words — the exact flaw we spent Day 1
#  complaining about. The fix is to write the position into the numbers.
# ------------------------------------------------------------------------------
print("\n4) PUTTING WORD ORDER BACK: POSITIONAL ENCODING")   # heading

print("   Attention alone is order-blind. 'bank rejected customer' and")   # restate the problem
print("   'customer rejected bank' would look identical to it.")           # the Day 1 example again
print("   The fix: add a distinctive pattern of numbers to each position,")   # the solution
print("   so a token's embedding quietly carries WHERE it sits.\n")           # what that achieves


def positional_encoding(position, dimensions):         # the pattern from the 2017 paper
    encoding = np.zeros(dimensions)                    # start with all zeros
    for i in range(0, dimensions, 2):                  # fill pairs of slots
        angle = position / (10000 ** (i / dimensions))   # a frequency that differs per slot
        encoding[i] = np.sin(angle)                    # even slots use sine
        if i + 1 < dimensions:                         # if there is an odd slot to fill
            encoding[i + 1] = np.cos(angle)            # odd slots use cosine
    return encoding                                    # hand back the position's signature


words = ["the", "bank", "approved", "the", "loan"]     # note "the" appears twice
DIMS = 8                                               # a small embedding size so it prints readably

print(f"   {'POSITION':<11}{'WORD':<11}{'ITS POSITION SIGNATURE (first 6 numbers)'}")   # column titles
print("   " + "-" * 66)                                # a divider line
for pos, word in enumerate(words):                     # walk through the sentence
    enc = positional_encoding(pos, DIMS)               # compute this position's signature
    shown = "  ".join(f"{v:+.2f}" for v in enc[:6])    # show the first six numbers
    print(f"   {pos:<11}{word:<11}{shown}")            # print the row

print("\n   LOOK AT THE TWO COPIES OF 'the' (positions 0 and 3).")   # the crucial observation
first_the = positional_encoding(0, DIMS)               # the signature of the first "the"
second_the = positional_encoding(3, DIMS)              # the signature of the second "the"
difference = np.abs(first_the - second_the).sum()      # how different the two signatures are
print(f"   Same word, but their signatures differ by {difference:.2f} in total.")   # they are distinguishable
print("   Once added to the embedding, the model can tell the two apart —")          # what this buys
print("   it knows one is the subject's article and one belongs to the object.")     # why that matters

print("\n   >> Why sine and cosine? Because the pattern never repeats within a")   # the design rationale
print("      practical length, it extends to sentences longer than any seen in")    # a real advantage
print("      training, and the DIFFERENCE between two positions is consistent,")    # relative positions
print("      which lets the model reason about 'three words earlier'.")             # the useful property


# ------------------------------------------------------------------------------
#  PART 5 — Why this became the whole industry
# ------------------------------------------------------------------------------
print("\n5) WHY THE TRANSFORMER WON")                  # heading

comparison = [                                         # the honest scorecard against recurrence
    ("handles long distances", "poor - we measured it", "excellent - one hop"),
    ("can be parallelised", "no - fatal for scale", "yes - the whole point"),
    ("cost as text grows", "linear, but slow", "quadratic, but parallel"),
    ("knows word order", "built in", "added via positional encoding"),
]

print(f"   {'PROPERTY':<26}{'RNN / LSTM':<26}{'TRANSFORMER'}")   # column titles
print("   " + "-" * 74)                                # a divider line
for prop, rnn, transformer in comparison:              # go through each property
    print(f"   {prop:<26}{rnn:<26}{transformer}")      # print the row

print("\n   >> Note the transformer is WORSE on raw cost — quadratic beats linear")   # be honest
print("      only because the work can be done all at once. It traded a cheap")        # the real trade
print("      sequential algorithm for an expensive parallel one, and won because")     # why it won
print("      hardware rewards parallelism far more than it rewards fewer operations.") # the deep lesson


# ==============================================================================
#  KEY TAKEAWAY
#     The transformer replaced the sequential chain with "every position looks at
#     every other position, at once". That fixed both RNN flaws: long distances
#     become one hop, and the whole computation parallelises onto a GPU.
#     The cost is quadratic in length, which is why context windows are limited,
#     long prompts are expensive, and RAG is worth building (Days 5 to 7).
#     Removing the chain lost word order, so positional encoding writes each
#     token's position into its numbers using sine and cosine patterns.
#     Only ONE part of the block moves information between words: self-attention.
#     That is the next file, and it is the most important idea in the course.
# ==============================================================================

# -> the block diagram shows attention as the only step that mixes positions
# -> RNN steps grow with sentence length; transformer steps stay at 1
# -> 10x the tokens costs 100x the attention work, which is why RAG exists
# -> the two copies of "the" get measurably different position signatures
