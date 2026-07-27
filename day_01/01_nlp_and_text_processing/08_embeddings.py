# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 08 — EMBEDDINGS
# ==============================================================================
#
#  WHERE WE LEFT OFF
#     File 07 turned text into numbers, but those numbers were dumb. In one-hot
#     encoding, "loan" and "mortgage" were exactly as far apart as "loan" and
#     "banana". The numbers described SPELLING, never MEANING.
#
#  WHAT IS AN EMBEDDING?
#     An embedding is still just a list of numbers for a word — but this time the
#     numbers are arranged so that SIMILAR MEANINGS SIT CLOSE TOGETHER.
#     Picture a huge map. Every English word is a pin on that map. "loan",
#     "mortgage" and "credit" are pinned in the same neighbourhood. "banana" and
#     "mango" are pinned together far away in the fruit district. The embedding
#     of a word is simply its coordinates on that map.
#     Real maps here have 300 coordinates instead of 2, because meaning has far
#     more than two directions — but the idea is exactly that simple.
#
#  SPARSE vs DENSE (the jargon, explained)
#     One-hot vector : 20,000 numbers, 19,999 of them zero  -> called SPARSE
#     Embedding      : 300 numbers, all of them meaningful  -> called DENSE
#     Dense is shorter AND smarter. That is why the whole field moved to it.
#
#  WHY THIS MATTERS FOR THE REST OF THE COURSE
#     Embeddings are the single most important idea of Day 1. On Day 5 we store
#     them in a vector database. That is what makes RAG work — searching by
#     meaning rather than by keyword. Everything downstream rests on this file.
#
#  ABOUT THIS FILE
#     We use spaCy's medium model, which ships with real pre-trained embeddings.
#     We look at an actual embedding, prove that similar words sit close together,
#     draw a distance map of banking vs fruit words, embed whole sentences, and
#     build a tiny meaning-based search over customer complaints.
# ==============================================================================

import spacy                                         # the library that gives us ready-trained embeddings
import numpy as np                                   # a library for working with lists of numbers

nlp = spacy.load("en_core_web_md")                   # the MEDIUM model — it contains real word vectors
from observability import observe            # our one-line tracing helper (introduced in topic 2)
# NOTE: the small model (en_core_web_sm) has NO real vectors. You need "md" or "lg" here.


# ------------------------------------------------------------------------------
#  PART 1 — What does an embedding actually look like?
# ------------------------------------------------------------------------------
print("\n1) LOOKING AT A REAL EMBEDDING")            # heading

token = nlp("loan")[0]                               # turn the word "loan" into a spaCy token
vector = token.vector                                # pull out its embedding: its coordinates on the meaning map

print("   the word:", token.text)                    # show which word we are looking at
print("   how many numbers describe it?", len(vector))   # the number of coordinates (300)
print("   the first 10 of those numbers:")           # we will not print all 300
print("  ", np.round(vector[:10], 3))                # show 10, rounded to 3 decimal places so they fit
print("\n   These numbers mean nothing on their own.")   # important expectation-setting
print("   They only matter as a POSITION, compared against other words.")   # position is everything


# ------------------------------------------------------------------------------
#  PART 2 — Proof: similar meanings sit close together
# ------------------------------------------------------------------------------
print("\n2) SIMILAR MEANINGS SIT CLOSE TOGETHER")    # heading

pairs = [                                            # word pairs from very related to totally unrelated
    ("loan", "mortgage"),
    ("bank", "finance"),
    ("customer", "client"),
    ("fraud", "theft"),
    ("loan", "banana"),
    ("bank", "elephant"),
]

print(f"   {'WORD 1':<11}{'WORD 2':<11}{'CLOSENESS':<11}")   # column titles
print("   " + "-" * 52)                              # a divider line
for w1, w2 in pairs:                                 # go through each pair
    score = nlp(w1).similarity(nlp(w2))              # ask spaCy how close the two words are (0.0 to 1.0)
    bar = "#" * int(score * 25)                      # a simple bar so the number is easy to feel
    print(f"   {w1:<11}{w2:<11}{score:<11.2f}{bar}")  # print the pair, the score, and the bar

print("\n   The banking words score high. The fruit and animal words score low.")   # the pattern
print("   Nobody programmed these rules. The model learned them from reading text.")   # where it comes from


# ------------------------------------------------------------------------------
#  PART 3 — A distance map: two neighbourhoods on the meaning map
# ------------------------------------------------------------------------------
print("\n3) A DISTANCE MAP — words cluster into neighbourhoods")   # heading

words = ["loan", "mortgage", "credit", "banana", "mango", "apple"]   # 3 banking words and 3 fruit words

print("      " + "".join(f"{w[:8]:>10}" for w in words))   # the column headings, one per word
for w1 in words:                                     # each row is one word
    row = f"   {w1:<8}"                              # start the row with the word's name
    for w2 in words:                                 # compare it against every word including itself
        score = nlp(w1).similarity(nlp(w2))          # get the closeness score
        row += f"{score:>10.2f}"                     # add the score to the row, lined up
    print(row)                                       # print the finished row

print("\n   Read the grid: the top-left 3x3 block (banking) has high numbers.")   # first neighbourhood
print("   The bottom-right 3x3 block (fruit) also has high numbers.")             # second neighbourhood
print("   The corners where the two groups meet have LOW numbers.")               # the gap between them
print("   Those are two separate neighbourhoods on the meaning map.")             # the conclusion


# ------------------------------------------------------------------------------
#  PART 4 — Embedding a whole sentence, not just one word
# ------------------------------------------------------------------------------
print("\n4) EMBEDDING WHOLE SENTENCES")              # heading

sent_a = "I want to apply for a home loan"           # what the customer typed
sent_b = "I need to request a housing mortgage"      # same meaning, completely different words
sent_c = "I want to close my savings account"        # a different request

print("   A:", sent_a)                               # show sentence A
print("   B:", sent_b)                               # show sentence B
print("   C:", sent_c)                               # show sentence C

#  To embed a SENTENCE, spaCy simply averages the embeddings of its words.
#  That works, but it has a catch we can see and then fix.

print("\n   4a) the simple way — average EVERY word")   # sub-heading
print(f"      A vs B (same meaning)      = {nlp(sent_a).similarity(nlp(sent_b)):.2f}")   # high, as hoped
print(f"      A vs C (different meaning) = {nlp(sent_a).similarity(nlp(sent_c)):.2f}")   # almost as high — too close!
print("      >> The two scores are nearly the same. That is not much use.")   # name the problem
print("      >> Why? Words like 'I', 'want', 'to', 'a' are in ALL the sentences")   # the cause
print("         and they drag every score up towards each other.")   # the effect


def content_embedding(text):                         # build a sentence embedding from meaningful words only
    doc = nlp(text)                                  # run the sentence through spaCy
    keep = [t for t in doc if not t.is_stop and not t.is_punct and t.has_vector]   # drop glue words and punctuation
    print(f"      meaningful words of '{text}': {[t.text for t in keep]}")   # show what survived
    return np.mean([t.vector for t in keep], axis=0)  # average the embeddings of just those words


def cosine(v1, v2):                                  # measure closeness between two lists of numbers
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))   # standard cosine similarity


print("\n   4b) the better way — drop the glue words first (remember file 04!)")   # sub-heading
vec_a = content_embedding(sent_a)                    # embed sentence A using content words only
vec_b = content_embedding(sent_b)                    # embed sentence B using content words only
vec_c = content_embedding(sent_c)                    # embed sentence C using content words only

print(f"\n      A vs B (same meaning)      = {cosine(vec_a, vec_b):.2f}")   # still high
print(f"      A vs C (different meaning) = {cosine(vec_a, vec_c):.2f}")     # now clearly lower
print("      >> The gap is now much wider, so the ranking is trustworthy.")   # the fix worked
print("\n   Remember file 06? Word overlap FAILED on this exact pair,")   # call back to the earlier failure
print("   scoring the UNRELATED sentence higher. Embeddings get it right.")   # the payoff
print("   And notice the two techniques stack: stop word removal made")   # tools combine
print("   embeddings sharper. Real pipelines chain these steps together.")   # the practical lesson


# ------------------------------------------------------------------------------
#  PART 5 — A tiny search engine that understands meaning
# ------------------------------------------------------------------------------
print("\n5) MEANING-BASED SEARCH (a preview of Day 5)")   # heading

knowledge_base = [                                   # pretend these are our help centre articles
    "How to apply for a housing mortgage",
    "Steps to unblock your debit card",
    "Understanding fixed deposit interest rates",
    "Reporting an unauthorised transaction",
    "Closing your savings account online",
]

query = "my card got blocked"                        # what the customer types; note: NO shared words with any article

print("   the customer asks:", f"'{query}'")         # show the query
print("   our help articles:")                       # heading for the list
for a in knowledge_base:                             # list every article
    print("      -", a)                              # print it

with observe("meaning based search", query=query, articles=len(knowledge_base)) as step:   # record this step
    query_doc = nlp(query)                           # embed the customer's question
    step.result(article_count=len(knowledge_base))   # record how many we searched
scored = []                                          # a place to keep each article and its score
for article in knowledge_base:                       # go through the articles one at a time
    score = query_doc.similarity(nlp(article))       # measure how close the article is in meaning
    scored.append((score, article))                  # remember the pair

scored.sort(reverse=True)                            # sort so the closest match comes first

print("\n   results, best match first:")             # heading
for score, article in scored:                        # walk the sorted results
    print(f"      {score:.2f}  {article}")           # print the score and the article

print(f"\n   The winner is: '{scored[0][1]}'")       # announce the top result
print("   It shares NO words with the question, yet it is the right answer.")   # the crucial observation
print("   A keyword search would have returned nothing at all.")                # what the old way would do


# ==============================================================================
#  KEY TAKEAWAY
#     An embedding is a list of numbers positioning a word (or sentence) on a map
#     of meaning. Close together = similar meaning.
#     Sparse one-hot vectors describe spelling; dense embeddings describe meaning.
#     This one idea powers semantic search, recommendations, clustering, and RAG.
#     WHERE THIS GOES NEXT
#       - file 09 : train our OWN embeddings with Word2Vec, to see how they form
#       - Day 5   : store embeddings in a vector database and search them at scale
#       - Day 6/7 : that search IS the "retrieval" in Retrieval Augmented Generation
# ==============================================================================

# -> the word "loan" is described by 300 numbers
# -> loan/mortgage scores high; loan/banana scores low
# -> banking words and fruit words form two visible neighbourhoods in the grid
# -> two sentences with NO shared words are correctly scored as similar
# -> "my card got blocked" correctly finds the debit card article
