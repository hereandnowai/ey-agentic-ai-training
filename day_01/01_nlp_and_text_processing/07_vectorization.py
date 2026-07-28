# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 07 — VECTORIZATION
# ============================================================================
#
#  WHAT IS IT?
#     Turning text into numbers, because every piece of mathematics a computer
#     can do needs numbers. A "vector" is just a list of numbers.
#
#  WHY DOES A BANK CARE?
#     Once complaints are rows of numbers you can compare them, sort them,
#     cluster them and feed them to a model. Until then you can only read
#     them one at a time, by hand.
#
#  THE TWO METHODS HERE
#     ONE-HOT      one column per word; a word is a 1 in its own column.
#     BAG OF WORDS one column per word; a document counts each word.
#     Both are simple, both work, and both throw something away. You will see
#     exactly what.
#
#  ABOUT THIS FILE
#     One-hot by hand so nothing is mysterious, bag of words on real
#     complaints, comparing documents with those numbers, and finally the
#     weakness that costs us word order.
# ============================================================================

import numpy as np                        # for working with grids of numbers
from scipy.sparse import csr_matrix       # the sparse type sklearn returns
from sklearn.feature_extraction.text import CountVectorizer   # the counter


# ----------------------------------------------------------------------------
#  PART 1 — One-hot encoding, built by hand
# ----------------------------------------------------------------------------
VOCAB = ["loan", "card", "fraud", "refund", "branch"]   # our five columns

print("\n1) ONE-HOT ENCODING")
print("   vocabulary:", VOCAB)
for word in VOCAB:
    print(f"   {word:<9}{[1 if v == word else 0 for v in VOCAB]}")

#  Each list is 5 long because the vocabulary has 5 words, and each has
#  exactly one "1" — hence ONE-hot.
#  THE PROBLEM: "loan" and "card" are exactly as far apart as "loan" and
#  "fraud". The numbers carry no meaning at all, only identity.


# ----------------------------------------------------------------------------
#  PART 2 — Bag of words on real complaints
# ----------------------------------------------------------------------------
COMPLAINTS = ["my loan payment failed again",
              "the loan payment was not processed",
              "my card was blocked by the bank",
              "fraud on my card please block it"]

counter = CountVectorizer()               # create the counting tool
matrix = counter.fit_transform(COMPLAINTS)   # learn the vocabulary and count
vocab = counter.get_feature_names_out()   # which words became the columns
counts = csr_matrix(matrix).toarray()     # as a plain grid, so we can print it

print("\n2) BAG OF WORDS")
for i, c in enumerate(COMPLAINTS):
    print(f"   complaint {i}: {c}")
print(f"\n   {len(vocab)} columns:", list(vocab)[:8], "...")
print("   " + " ".join(f"{w[:5]:>6}" for w in vocab[:9]))
for i, row in enumerate(counts):
    print(f"   {i}" + " ".join(f"{n:>6}" for n in row[:9]))

#  Every complaint is now a row of the same length, so maths is possible.
#  Most numbers are 0 — that is what "sparse" means, and it is why sklearn
#  hands back a special sparse type rather than a normal grid.


# ----------------------------------------------------------------------------
#  PART 3 — Comparing documents with those numbers
# ----------------------------------------------------------------------------
def cosine(v1, v2):
    #  1.00 means identical direction, 0.00 means nothing in common
    size = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / size) if size else 0.0


print("\n3) COMPARING THEM")
for a, b in [(0, 1), (2, 3), (0, 2)]:
    print(f"   complaint {a} vs {b} = {cosine(counts[a], counts[b]):.2f}")

#  0 and 1 are both about loans, so they score higher. 0 and 2 are different
#  topics, so they score lower. This is exactly how a search engine ranks
#  documents against your query.


# ----------------------------------------------------------------------------
#  PART 4 — THE WEAKNESS: word order is thrown away
# ----------------------------------------------------------------------------
OPPOSITES = ["the bank rejected the customer",
             "the customer rejected the bank"]

order = csr_matrix(CountVectorizer().fit_transform(OPPOSITES)).toarray()

print("\n4) THE 'BAG' WEAKNESS")
print("   A:", OPPOSITES[0], "->", order[0])
print("   B:", OPPOSITES[1], "->", order[1])
print(f"   cosine similarity = {cosine(order[0], order[1]):.2f}")

#  The rows are IDENTICAL, and the score is 1.00 — which is what you get for
#  comparing a document with itself. The numbers claim these are the same
#  sentence. They are opposites.
#
#  The name is honest: it is a BAG of words. You tip them all in and shake.
#  Order is gone, and with it the difference file 05 could see clearly.
#  Note what has happened: we climbed a rung and broke something we had on
#  the rung below. In production you often keep both.


# ============================================================================
#  KEY TAKEAWAY
#     Vectorization is the bridge from text to mathematics, and everything
#     from here on stands on it. But counting alone has two flaws:
#       - word order is lost (this file)
#       - common words like "the" dominate the counts (fixed in file 10)
#     Both are why embeddings eventually won.
# ============================================================================

# -> one-hot gives every word its own column but no sense of relatedness
# -> bag of words turns four complaints into four equal-length rows
# -> cosine similarity correctly ranks the two loan complaints as closest
# -> two opposite sentences produce IDENTICAL rows and score 1.00
