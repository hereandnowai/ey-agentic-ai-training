# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 10 — TF-IDF
# ============================================================================
#
#  THE PROBLEM WITH COUNTING
#     File 07 turned documents into word counts. But if you just count, the
#     winner is always "the" — your most important feature is a word that
#     means nothing.
#
#  THE FIX, IN ONE SENTENCE
#     Weight every word by how RARE it is across all your documents.
#     TF  (term frequency)          how often the word appears in THIS document
#     IDF (inverse document freq.)  how rare it is across ALL documents
#     Multiply them. Common words are crushed; rare words are lifted.
#
#  WHY DOES A BANK CARE?
#     "Fraud" appearing once tells you far more than "the" appearing nine
#     times. And nobody has to write the list of important words — the maths
#     works it out from your own documents. Point it at insurance claims and
#     it discovers the important words in insurance claims, unchanged.
#
#  ABOUT THIS FILE
#     Plain counting disappointing us, the rarity score, the two methods side
#     by side, and the standard combination with stop word removal.
# ============================================================================

from scipy.sparse import csr_matrix       # the sparse type sklearn returns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer   # two counting tools: one plain, one that also weighs by rarity

DOCS = [   # five short customer complaints, written across the lines below
    "the loan payment failed and the loan was not processed",
    "the loan application is stuck and the loan officer is unavailable",
    "the card was blocked by the bank without any warning",
    "there was a fraud on the card and the money was stolen",
    "the branch staff were helpful and the service was excellent",
]

print("\n0) FIVE COMPLAINTS")   # a heading for the data we are about to use
for i, d in enumerate(DOCS):   # number the complaints so we can refer to them later
    print(f"   doc {i}: {d}")   # print each complaint with its number


# ----------------------------------------------------------------------------
#  PART 1 — Plain counting, and why it disappoints
# ----------------------------------------------------------------------------
counter = CountVectorizer()   # create the plain word-counting tool
count_matrix = counter.fit_transform(DOCS)   # learn the vocabulary and count every word in one go
count_vocab = counter.get_feature_names_out()   # ask which words ended up as the columns
totals = csr_matrix(count_matrix).toarray().sum(axis=0)   # add up each word's count across all five complaints

print("\n1) PLAIN COUNTING (file 07)")   # a heading for the plain-counting part
for word, total in sorted(zip(count_vocab, totals), key=lambda x: -x[1])[:5]:   # sort the words by total count, biggest first, and keep the top five
    print(f"   {word:<12} appears {total} times")   # print each word and how many times it appeared in total

#  The winner is "the". Useless — it tells us nothing about any document.


# ----------------------------------------------------------------------------
#  PART 2 — The IDF score: how rare is each word?
# ----------------------------------------------------------------------------
tfidf = TfidfVectorizer()   # create the rarity-aware counting tool
tfidf_matrix = tfidf.fit_transform(DOCS)   # work out both halves of the score and combine them
vocab = tfidf.get_feature_names_out()   # ask which words ended up as the columns this time
idf = dict(zip(vocab, tfidf.idf_))        # word -> its rarity score

print("\n2) RARITY (IDF)")   # a heading for the rarity scores
print(f"   {'WORD':<12}{'IN DOCS':<10}{'IDF':<7}")   # column headings for the table below
for word in ["the", "was", "loan", "card", "fraud", "stolen"]:   # six words worth watching, from very common to very rare
    in_docs = sum(1 for d in DOCS if word in d.split())   # count how many of the five documents contain this word
    print(f"   {word:<12}{in_docs} of 5{'':<4}{idf[word]:<7.2f}"   # print the word, how widely it appears, its rarity score, and a bar
          f"{'#' * int(idf[word] * 8)}")

#  Read it top to bottom: the more documents a word appears in, the LOWER its
#  score. That is the "inverse" in IDF.
#  "the" is in all 5 and scores the lowest possible 1.00. "fraud" and "stolen"
#  are in 1 document each and score highest. Rare equals informative — with no
#  rules written by anyone.


# ----------------------------------------------------------------------------
#  PART 3 — The same document, scored both ways
# ----------------------------------------------------------------------------
i = 3                                     # the fraud complaint
counts = csr_matrix(count_matrix).toarray()[i]   # pull out this one document's plain word counts
scores = csr_matrix(tfidf_matrix).toarray()[i]   # pull out the same document's rarity-weighted scores

print(f"\n3) DOCUMENT {i}: {DOCS[i]}")   # a heading naming the document we are examining
print(f"   {'BY COUNTING':<26}BY TF-IDF")   # column headings for the two rankings side by side
top_count = sorted(zip(count_vocab, counts), key=lambda x: -x[1])[:5]   # this document's top five words by plain counting
top_tfidf = sorted(zip(vocab, scores), key=lambda x: -x[1])[:5]   # the same document's top five words by the weighted score
for (w1, c1), (w2, s2) in zip(top_count, top_tfidf):   # walk the two top-five lists together, one pair at a time
    print(f"   {w1:<12}{c1:<14}{w2:<12}{s2:.2f}")   # print the counting winner and the weighted winner next to each other

#  Counting says this document is about "the" and "was". TF-IDF lifts "fraud",
#  "money" and "stolen" into the top five.
#  BE HONEST ABOUT THE LIMIT: "was" still sneaks in, because it happens to
#  appear twice here. TF-IDF weakens glue words; it does not delete them.


# ----------------------------------------------------------------------------
#  PART 4 — The standard combination: TF-IDF plus stop word removal
# ----------------------------------------------------------------------------
clean = TfidfVectorizer(stop_words="english")   # tell it to drop glue words
clean_matrix = clean.fit_transform(DOCS)   # score the documents again, this time ignoring glue words
clean_vocab = clean.get_feature_names_out()   # ask which words survived
messy_rows = csr_matrix(tfidf_matrix).toarray()   # the original scores, glue words included, as a plain grid
clean_rows = csr_matrix(clean_matrix).toarray()   # the new scores, glue words excluded, as a plain grid

print("\n4) KEYWORDS PER DOCUMENT, FOUND AUTOMATICALLY")   # a heading for the keyword summaries
print(f"   vocabulary: {len(vocab)} words -> {len(clean_vocab)} without glue")   # show how much smaller the vocabulary got once glue words went
print(f"\n   {'DOC':<5}{'WITH GLUE WORDS':<30}WITHOUT THEM")   # column headings for the before-and-after table
for i in range(len(DOCS)):   # go through the five documents one at a time
    before = ", ".join(w for w, _ in   # this document's top three words when glue words are included
                       sorted(zip(vocab, messy_rows[i]), key=lambda x: -x[1])[:3])
    after = ", ".join(w for w, _ in   # this document's top three words once glue words are gone
                      sorted(zip(clean_vocab, clean_rows[i]), key=lambda x: -x[1])[:3])
    print(f"   {i:<5}{before:<30}{after}")   # print the document number and both keyword lists side by side

#  The right-hand column is a usable summary of each complaint, produced with
#  no rules and no labels. Two techniques stacked again: file 04 plus this one.


# ============================================================================
#  KEY TAKEAWAY
#     TF-IDF = how often a word appears here, weighted by how rare it is
#     everywhere. It finds the important words in YOUR documents without you
#     writing a list.
#     THE LIMIT: it is still counting, so it still matches SPELLING. "car loan"
#     and "vehicle finance" score zero against each other. The wall from file
#     06 is still standing — embeddings are what clear it.
#     WHERE IT RETURNS: Day 6, as the keyword half of hybrid search. Pure
#     vector search alone is measurably worse.
# ============================================================================

# -> plain counting says the most important word is "the"
# -> "the" is in 5 of 5 docs and scores 1.00; "fraud" is in 1 and scores 2.10
# -> TF-IDF lifts fraud/money/stolen, but "was" still sneaks in — it weakens
#    glue words rather than removing them
# -> adding stop_words="english" gives a clean keyword summary per document
