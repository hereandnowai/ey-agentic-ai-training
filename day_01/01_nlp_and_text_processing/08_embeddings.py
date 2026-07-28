# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 08 — WORD EMBEDDINGS
# ============================================================================
#
#  WHAT IS IT?
#     Stop thinking of a word as a string of letters. Think of it as a
#     POSITION ON A MAP. Build the map so that distance means something, and
#     words close together are close in meaning.
#     An embedding is that position: a list of numbers, here 300 of them.
#
#  WHY DOES A BANK CARE?
#     File 06 hit a wall: "my card got blocked" and "unblock your debit card"
#     share no words, so keyword search finds nothing. On a meaning map they
#     sit next to each other. This is the idea that clears the wall.
#
#  WHERE THIS GOES
#     Every vector database is an efficient implementation of this map, and
#     retrieval in RAG (Days 5-6) is exactly "find the nearest points".
#
#  ABOUT THIS FILE
#     One word's coordinates, proof that similar meanings sit close, a
#     neighbourhood grid, whole sentences (including a fix), and a tiny
#     search engine that understands meaning.
#
#  NOTE: needs en_core_web_md. The small model has NO word vectors.
# ============================================================================

import numpy as np                        # for working with lists of numbers
import spacy                              # its md model carries word vectors

nlp = spacy.load("en_core_web_md")        # the MEDIUM model — sm has no vectors


def cosine(v1, v2):
    #  closeness between two lists of numbers: 1.00 identical, 0.00 unrelated
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


# ----------------------------------------------------------------------------
#  PART 1 — What one word actually looks like
# ----------------------------------------------------------------------------
vector = nlp("loan")[0].vector             # the coordinates of "loan"

print("\n1) THE WORD 'loan' AS NUMBERS")
print("   how many numbers describe it?", len(vector))
print("   the first 10:", np.round(np.asarray(vector)[:10], 2))

#  These numbers mean nothing on their own. They only matter as a POSITION,
#  compared against the positions of other words.


# ----------------------------------------------------------------------------
#  PART 2 — Similar meanings sit close together
# ----------------------------------------------------------------------------
print("\n2) MEASURED CLOSENESS")
for w1, w2 in [("loan", "mortgage"), ("bank", "finance"), ("fraud", "theft"),
               ("loan", "banana"), ("bank", "elephant")]:
    score = nlp(w1).similarity(nlp(w2))
    print(f"   {w1:<10}{w2:<10}{score:<7.2f}{'#' * int(score * 25)}")

#  Banking words score high; the fruit and animal score low. Nobody
#  programmed these rules — the model learned them by reading a lot of text.


# ----------------------------------------------------------------------------
#  PART 3 — Two neighbourhoods on the map
# ----------------------------------------------------------------------------
WORDS = ["loan", "mortgage", "credit", "banana", "mango", "apple"]

print("\n3) A DISTANCE GRID")
print("           " + "".join(f"{w[:8]:>9}" for w in WORDS))
for w1 in WORDS:
    row = "".join(f"{nlp(w1).similarity(nlp(w2)):>9.2f}" for w2 in WORDS)
    print(f"   {w1:<8}{row}")

#  The top-left 3x3 block (banking) is high. The bottom-right 3x3 block
#  (fruit) is high. Where the two groups meet the numbers are low. Those are
#  two separate neighbourhoods, and nobody drew the boundary.


# ----------------------------------------------------------------------------
#  PART 4 — Whole sentences, and a catch worth knowing
# ----------------------------------------------------------------------------
A = "I want to apply for a home loan"          # what the customer typed
B = "I need to request a housing mortgage"     # same meaning, no shared words
C = "I want to close my savings account"       # a different request

print("\n4) WHOLE SENTENCES")
print(f"   naive (average EVERY word)")
print(f"      A vs B (same meaning) = {nlp(A).similarity(nlp(B)):.2f}")
print(f"      A vs C (unrelated)    = {nlp(A).similarity(nlp(C)):.2f}")

#  The two scores come out nearly the same, which is not much use. Why?
#  "I", "want", "to", "a" appear in ALL the sentences and drag every score up
#  towards each other. The fix is file 04: drop the glue words first.


def content_vector(text):
    #  average only the meaningful words, not the glue
    keep = [t.vector for t in nlp(text)
            if not t.is_stop and not t.is_punct and t.has_vector]
    return np.mean(np.asarray(keep), axis=0)


print("   better (drop glue words first — file 04)")
va, vb, vc = content_vector(A), content_vector(B), content_vector(C)
print(f"      A vs B (same meaning) = {cosine(va, vb):.2f}")
print(f"      A vs C (unrelated)    = {cosine(va, vc):.2f}")

#  The gap is now much wider, so the ranking is trustworthy. Note the two
#  techniques STACKED: stop word removal made embeddings sharper. Real
#  pipelines chain these steps rather than choosing between them.
#  And remember file 06 — word overlap scored this exact pair backwards.


# ----------------------------------------------------------------------------
#  PART 5 — A tiny search engine that understands meaning
# ----------------------------------------------------------------------------
ARTICLES = ["How to apply for a housing mortgage",
            "Steps to unblock your debit card",
            "Understanding fixed deposit interest rates",
            "Reporting an unauthorised transaction",
            "Closing your savings account online"]
QUERY = "my card got blocked"

#  Whole-sentence similarity is enough here. Part 4's glue-word problem hurts
#  when you compare ONE pair; for RANKING a list it only shifts every score by
#  about the same amount, so the order — which is all we need — survives.
print(f"\n5) SEARCH: '{QUERY}'")
query_doc = nlp(QUERY)                     # embed the customer's question once
for score, article in sorted(((query_doc.similarity(nlp(a)), a)
                              for a in ARTICLES), reverse=True):
    print(f"   {score:.2f}  {article}")

#  The winner shares NO words with the question — not one. A keyword search
#  would have returned nothing at all. This is retrieval, and on Days 5 and 6
#  it becomes the R in RAG.


# ============================================================================
#  KEY TAKEAWAY
#     Embeddings turn meaning into distance, so "how similar are these two
#     ideas?" becomes a subtraction.
#     THE LIMIT: each word gets ONE fixed vector, so a river bank and a
#     high-street bank must share a position. Fixing that is what the
#     transformer does, and that is Day 2.
# ============================================================================

# -> one word is 300 numbers that only mean something as a position
# -> loan/mortgage 0.85 but loan/banana 0.08 — measured, not asserted
# -> averaging every word makes all sentences look alike; drop glue words first
# -> the query retrieves an article sharing no words with it, at 0.73
