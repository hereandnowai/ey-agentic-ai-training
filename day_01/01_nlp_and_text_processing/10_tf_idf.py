# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 10 — TF-IDF
# ==============================================================================
#
#  THE PROBLEM WE ARE FIXING
#     In file 07 we counted words. But plain counting has a stupid flaw:
#     the word "the" appears in EVERY document, so it always gets the biggest
#     count — while telling you absolutely nothing about what a document is about.
#     Meanwhile "fraud" might appear just twice, in only one document, and that
#     is the single most informative word in the whole collection.
#     Counting rewards the useless words and ignores the useful ones.
#
#  THE IDEA BEHIND TF-IDF
#     A word is important to a document if it appears OFTEN IN THAT DOCUMENT but
#     RARELY IN THE OTHERS. That is the entire idea, and TF-IDF is just those two
#     halves multiplied together:
#
#       TF  (Term Frequency)          "how often does this word appear HERE?"
#                                     appears a lot in this document -> score up
#
#       IDF (Inverse Document Frequency)  "how rare is this word ACROSS ALL documents?"
#                                     appears in every document -> score crushed
#                                     appears in only one        -> score boosted
#
#       TF-IDF = TF x IDF
#
#     So "the" gets a high TF but a near-zero IDF, and the multiplication kills it.
#     "fraud" gets a modest TF and a high IDF, and the multiplication lifts it.
#     The maths automatically finds the words that make a document distinctive.
#
#  WHY "INVERSE"?
#     Because we flip the document count upside down: the MORE documents a word
#     appears in, the LOWER its score. Rare equals valuable.
#
#  ABOUT THIS FILE
#     We take five customer complaints, score them with plain counting and then
#     with TF-IDF, and put the two side by side so the difference is obvious. We
#     look inside the IDF numbers to see which words got crushed, pull out the
#     top keywords of each complaint, and finish with a small search engine.
# ==============================================================================

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer   # the counting tool and the TF-IDF tool
from sklearn.metrics.pairwise import cosine_similarity   # measures how similar two rows of numbers are
import numpy as np                                   # a library for working with grids of numbers
from observability import observe            # our one-line tracing helper (introduced in topic 2)

documents = [                                        # five short customer complaints
    "the loan payment failed and the loan was not processed",
    "the loan application is stuck and the loan officer is unavailable",
    "the card was blocked by the bank without any warning",
    "there was a fraud on the card and the money was stolen",
    "the branch staff were helpful and the service was excellent",
]

print("\n0) OUR FIVE DOCUMENTS")                     # heading
for i, d in enumerate(documents):                    # go through the complaints
    print(f"   doc {i}: {d}")                        # print each with its number


# ------------------------------------------------------------------------------
#  PART 1 — Plain counting, and why it disappoints
# ------------------------------------------------------------------------------
print("\n1) PLAIN COUNTING (from file 07)")          # heading

counter = CountVectorizer()                          # the simple word-counting tool
count_matrix = counter.fit_transform(documents)      # learn the vocabulary and count the words
count_vocab = counter.get_feature_names_out()        # the words that became columns
count_totals = np.asarray(count_matrix.todense()).sum(axis=0)   # add up each word's count across all five documents

ranked = sorted(zip(count_vocab, count_totals), key=lambda x: -x[1])   # sort words by total count, biggest first
print("   the most frequent words across all documents:")   # heading
for word, total in ranked[:6]:                       # show the top 6
    print(f"      {word:<14} appears {total} times")  # print the word and its count
print("   >> The winner is 'the'. Useless. It tells us nothing about any document.")   # the problem in one line


# ------------------------------------------------------------------------------
#  PART 2 — The IDF part: how rare is each word?
# ------------------------------------------------------------------------------
print("\n2) THE IDF SCORE — rarity is what makes a word valuable")   # heading

with observe("tf-idf scoring", documents=len(documents)) as step:   # record this step
    tfidf = TfidfVectorizer()                        # the TF-IDF tool
    tfidf_matrix = tfidf.fit_transform(documents)    # work out TF and IDF, and combine them
    step.result(vocabulary_size=len(tfidf.get_feature_names_out()))   # record the vocabulary size
vocab = tfidf.get_feature_names_out()                # the words that became columns
idf_scores = tfidf.idf_                              # the rarity score worked out for each word

idf_lookup = dict(zip(vocab, idf_scores))            # a handy word -> rarity-score dictionary

watch_list = ["the", "was", "and", "loan", "card", "fraud", "stolen", "excellent"]   # words worth watching, common first

print(f"   {'WORD':<14}{'IN HOW MANY DOCS':<19}{'IDF (RARITY)':<15}")   # column titles
print("   " + "-" * 52)                              # a divider line
for word in watch_list:                              # walk through our chosen words
    docs_with_word = sum(1 for d in documents if word in d.split())   # count how many documents contain it
    score = idf_lookup[word]                         # look up its rarity score
    bar = "#" * int(score * 8)                       # a bar so the score is easy to feel
    print(f"   {word:<14}{docs_with_word} of 5{'':<12}{score:<7.2f}{bar}")   # print the word, spread and score

print("\n   >> Read it top to bottom: the more documents a word appears in,")   # the pattern to notice
print("      the LOWER its rarity score. That is the 'inverse' in IDF.")        # explaining the name
print("   >> 'the' is in all 5 documents and scores the lowest possible 1.00.")  # the glue word
print("   >> 'fraud', 'stolen' and 'excellent' are each in 1 document only,")    # the rare words
print("      so they score the highest. Rare equals informative.")               # why that matters


# ------------------------------------------------------------------------------
#  PART 3 — Counting vs TF-IDF, side by side
# ------------------------------------------------------------------------------
print("\n3) THE SAME DOCUMENT, SCORED BOTH WAYS")    # heading

doc_index = 3                                        # let us examine document 3, the fraud complaint
print(f"   document {doc_index}: {documents[doc_index]}")   # remind ourselves what it says

count_row = np.asarray(count_matrix.todense())[doc_index]        # this document's plain word counts
tfidf_row = np.asarray(tfidf_matrix.todense())[doc_index]        # this document's TF-IDF scores

count_top = sorted(zip(count_vocab, count_row), key=lambda x: -x[1])[:5]   # its top 5 words by plain count
tfidf_top = sorted(zip(vocab, tfidf_row), key=lambda x: -x[1])[:5]         # its top 5 words by TF-IDF

print(f"\n   {'BY PLAIN COUNTING':<28}{'BY TF-IDF'}")   # column titles
print("   " + "-" * 52)                              # a divider line
for (w1, c1), (w2, s2) in zip(count_top, tfidf_top):  # walk both top-5 lists together
    print(f"   {w1:<14} {c1:<13}{w2:<14} {s2:.2f}")  # print the two rankings next to each other

print("\n   >> Plain counting says this document is about 'the' and 'was'. Useless.")   # what plain counting concluded
print("   >> TF-IDF lifts 'fraud', 'money' and 'stolen' into the top five.")           # the clear improvement
print("   >> But notice 'was' still sneaks in at the top, because it happens")         # be honest about the limit
print("      to appear twice here. TF-IDF weakens glue words; it does not")            # what TF-IDF does and does not do
print("      delete them. Part 4 shows the standard fix.")                             # point at the remedy


# ------------------------------------------------------------------------------
#  PART 4 — The practical combination: TF-IDF *plus* stop word removal
# ------------------------------------------------------------------------------
#  TF-IDF pushed the glue words down but could not remove them entirely. The
#  standard fix is to combine it with the technique from file 04 — just add
#  stop_words="english" and the glue words never enter the vocabulary at all.
# ------------------------------------------------------------------------------
print("\n4) TOP KEYWORDS OF EACH DOCUMENT (found automatically)")   # heading

clean_tfidf = TfidfVectorizer(stop_words="english")  # the same tool, but told to ignore English glue words
clean_matrix = clean_tfidf.fit_transform(documents)  # score the documents again with the cleaner vocabulary
clean_vocab = clean_tfidf.get_feature_names_out()    # the words that survived

print("   vocabulary size before removing glue words:", len(vocab))       # how many columns we had
print("   vocabulary size after  removing glue words:", len(clean_vocab))  # how many we have now

print(f"\n   {'DOC':<6}{'KEYWORDS WITH GLUE WORDS':<34}{'KEYWORDS WITHOUT THEM'}")   # column titles
print("   " + "-" * 72)                              # a divider line
messy = np.asarray(tfidf_matrix.todense())           # the original scores, glue words included
clean = np.asarray(clean_matrix.todense())           # the new scores, glue words excluded
for i in range(len(documents)):                      # go through each document
    top_messy = sorted(zip(vocab, messy[i]), key=lambda x: -x[1])[:3]          # its top 3 words before
    top_clean = sorted(zip(clean_vocab, clean[i]), key=lambda x: -x[1])[:3]    # its top 3 words after
    before = ", ".join(w for w, s in top_messy)      # join the "before" keywords into text
    after = ", ".join(w for w, s in top_clean)       # join the "after" keywords into text
    print(f"   {i:<6}{before:<34}{after}")           # print both side by side

print("\n   >> The right-hand column is a genuinely useful summary of each complaint.")   # the result
print("   >> Nobody wrote rules for this. The maths found each document's topic.")        # the takeaway
print("   >> Notice again how techniques STACK: file 04 plus this file beat either alone.")   # the recurring lesson


# ------------------------------------------------------------------------------
#  PART 5 — A small search engine built on TF-IDF
# ------------------------------------------------------------------------------
print("\n5) SEARCHING WITH TF-IDF")                  # heading

query = "fraud on my card"                           # what a user types into the search box
query_vector = tfidf.transform([query])              # score the query using the SAME vocabulary and IDF values
scores = cosine_similarity(query_vector, tfidf_matrix)[0]   # compare the query against every document

print(f"   the search query: '{query}'")             # show the query
print("   results, best match first:")               # heading
for i in np.argsort(-scores):                        # go through document numbers from best score to worst
    bar = "#" * int(scores[i] * 40)                  # a bar so the score is easy to feel
    print(f"      {scores[i]:.2f}  doc {i}  {bar}")  # print the score, the document number and the bar

best = int(np.argmax(scores))                        # find the document with the highest score
print(f"\n   best match is doc {best}: {documents[best]}")   # show the winning document
print("   >> This is genuinely how search engines worked for decades,")   # its place in history
print("      and TF-IDF is still used inside modern search today.")       # and its place now


# ==============================================================================
#  KEY TAKEAWAY
#     TF-IDF scores a word by: how often it appears HERE, divided by how common
#     it is EVERYWHERE. Common words get crushed; distinctive words get lifted.
#     It needs no training, no model and no GPU — it is just arithmetic.
#     WHAT IT IS STILL GREAT FOR
#       keyword extraction, document ranking, and the "BM25" keyword half of the
#       HYBRID SEARCH we build on Day 6.
#     WHAT IT STILL CANNOT DO
#       It matches SPELLING, not meaning. Search "car loan" and a document saying
#       "vehicle finance" scores zero. Embeddings (files 08 and 09) solve that.
#     Modern systems use BOTH: TF-IDF for exact terms, embeddings for meaning.
#     That combination is exactly what "hybrid retrieval" means on Day 6.
# ==============================================================================

# -> plain counting ranks "the" as the most important word (useless)
# -> "the" gets the lowest idf score; "fraud" and "stolen" get the highest
# -> TF-IDF correctly summarises the fraud complaint as fraud/stolen/money
# -> searching "fraud on my card" returns the fraud document first
