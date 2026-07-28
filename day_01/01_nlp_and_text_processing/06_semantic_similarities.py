# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 06 — SEMANTIC SIMILARITY
# ============================================================================
#
#  WHAT IS IT?
#     Measuring whether two pieces of text MEAN the same thing, even when they
#     share no words at all.
#
#  WHY DOES A BANK CARE?
#     A customer types "I want to apply for a home loan". Your help centre
#     article is titled "I need to request a housing mortgage". Same meaning,
#     no shared words. If your search matches on spelling, the customer gets
#     nothing and phones the call centre instead.
#
#  THE LADDER THIS FILE CLIMBS
#     1. exact match  — are the strings identical?
#     2. word overlap — how many words do they share?
#     3. WordNet      — a dictionary that knows mortgage is a kind of loan
#     Levels 1 and 2 FAIL on the example above, and you will watch them fail.
#     That failure is the reason embeddings (file 08) exist.
#
#  ABOUT THIS FILE
#     Three sentences, three methods, and the moment the naive method ranks an
#     unrelated sentence above a perfect match.
# ============================================================================

import nltk                              # the classic toolkit for text
from nltk.corpus import stopwords, wordnet   # glue words, and a dictionary
from nltk.tokenize import word_tokenize  # the word cutter from file 01

for data in ["punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(data, quiet=True)      # the data these tools need

STOPS = set(stopwords.words("english"))  # the glue words from file 04

A = "I want to apply for a home loan"          # what the customer typed
B = "I need to request a housing mortgage"     # our article — same meaning
C = "I want to close my savings account"       # unrelated, for contrast


def meanings(word):
    #  wordnet.synsets can legitimately contain None, so we drop those rather
    #  than let a later .definition() call blow up on one bad entry.
    return [s for s in wordnet.synsets(word) if s is not None]


def content_words(text):
    #  the meaningful words only: letters, and not glue
    return {w.lower() for w in word_tokenize(text)
            if w.isalpha() and w.lower() not in STOPS}


# ----------------------------------------------------------------------------
#  LEVEL 1 — Exact match
# ----------------------------------------------------------------------------
print("\n1) EXACT MATCH")
print("   A:", A)
print("   B:", B)
print("   identical?", A == B)

#  Useless. Two people never phrase a request the same way.


# ----------------------------------------------------------------------------
#  LEVEL 2 — Word overlap, and where it breaks
# ----------------------------------------------------------------------------
def overlap(t1, t2):
    w1, w2 = content_words(t1), content_words(t2)      # meaningful words only
    return len(w1 & w2) / len(w1 | w2), w1 & w2        # shared over total


print("\n2) WORD OVERLAP")
for label, other in [("B (same meaning)", B), ("C (unrelated)  ", C)]:
    score, shared = overlap(A, other)
    print(f"   A vs {label}: {score:.2f}   shared: {shared or '{}'}")

#  BROKEN, and read the numbers carefully before moving on. The pair that
#  MEANS the same shares no words at all and scores 0.00. The unrelated
#  sentence scores higher, purely because both happen to contain "want".
#  The ranking is not merely inaccurate — it is exactly backwards, and it is
#  backwards because of the least meaningful word in the sentence.
#  This is the wall the rest of the day climbs.


# ----------------------------------------------------------------------------
#  LEVEL 3 — WordNet: a dictionary that knows how words relate
# ----------------------------------------------------------------------------
#  WordNet groups words into "synsets" — sets sharing a meaning — and links
#  them into a family tree: a mortgage is a kind of loan, which is a kind of
#  debt. Because we can walk that tree, we can measure closeness of meaning.
print("\n3) WORDNET — what it knows about 'loan'")
for syn in meanings("loan")[:2]:
    print(f"   {syn.definition()}")
    print(f"      group: {syn.lemma_names()}")

print("\n   how close are these pairs?")
for w1, w2 in [("loan", "mortgage"), ("bank", "finance"), ("loan", "banana")]:
    s1, s2 = meanings(w1), meanings(w2)
    best = max((a.wup_similarity(b) or 0) for a in s1 for b in s2)
    print(f"   {w1:<9} vs {w2:<9} = {best:.2f}  {'#' * int(best * 30)}")

#  "loan" vs "mortgage" scores high because WordNet knows one is a kind of the
#  other. "loan" vs "banana" scores low. This is the first method that
#  understands MEANING rather than spelling.


# ----------------------------------------------------------------------------
#  PART 4 — Scoring whole sentences with WordNet
# ----------------------------------------------------------------------------
def sentence_score(t1, t2):
    #  for each meaningful word in t1, find its closest match in t2, then
    #  average those best scores
    total = count = 0
    for w1 in content_words(t1):
        s1 = meanings(w1)
        if not s1:                       # WordNet has never heard of this word
            continue
        best = 0
        for w2 in content_words(t2):
            s2 = meanings(w2)
            if s2:
                best = max(best, max((a.wup_similarity(b) or 0)
                                     for a in s1 for b in s2))
        total, count = total + best, count + 1
    return total / count if count else 0


print("\n4) WHOLE SENTENCES, WITH WORDNET")
print(f"   A vs B (same meaning) = {sentence_score(A, B):.2f}")
print(f"   A vs C (unrelated)    = {sentence_score(A, C):.2f}")

#  Finally the same-meaning pair scores higher. Meaning beat spelling.


# ============================================================================
#  KEY TAKEAWAY
#     Matching by SPELLING fails, because people say the same thing in
#     different words. The ladder we climbed:
#       exact match  -> useless
#       word overlap -> ranks an unrelated sentence ABOVE a perfect match
#       WordNet      -> understands synonyms, but is slow, English-only, and
#                       scores word by word rather than whole ideas
#     THE MODERN ANSWER turns text into lists of numbers where closeness means
#     similar meaning. Those are EMBEDDINGS — file 08, which files 07 to 10
#     build up to.
# ============================================================================

# -> exact match says False even though the meaning is identical
# -> word overlap scores the same-meaning pair 0.00 and the unrelated one 0.14
# -> WordNet finally ranks them correctly, because it knows mortgage IS a loan
# -> but WordNet needs a hand-built dictionary, which is why embeddings won
