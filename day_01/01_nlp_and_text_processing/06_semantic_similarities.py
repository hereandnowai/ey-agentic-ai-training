# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 06 — SEMANTIC SIMILARITIES
# ==============================================================================
#
#  WHAT IS SEMANTIC SIMILARITY?
#     "Semantic" just means "to do with meaning".
#     So semantic similarity asks a simple question: do these two pieces of text
#     MEAN the same thing — even if they do not use the same words?
#     A human instantly knows that "I want a home loan" and "I need a mortgage"
#     are the same request. There is not one shared meaningful word between them.
#     Teaching a computer to see that is the whole challenge of this file.
#
#  WHY DOES A BANK CARE?
#     A customer types "my card got blocked". Your help centre article is titled
#     "unblocking a debit card". No shared wording, same topic. If your search
#     only matches identical words, the customer finds nothing and calls the
#     contact centre instead. Every chatbot, search box and FAQ system depends
#     on getting this right.
#
#  ABOUT THIS FILE
#     We climb a ladder of three methods, from useless to good:
#       LEVEL 1  Exact match      — are the strings identical? (almost never)
#       LEVEL 2  Word overlap     — how many words do they share? (better, still blind)
#       LEVEL 3  Dictionary-based — use WordNet, which KNOWS synonyms (real meaning)
#     Each level fixes a problem the previous one could not solve. At the end we
#     point at the method that finally solves it properly: embeddings (file 08).
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.corpus import wordnet                      # WordNet: a big map of English words and their meanings
from nltk.tokenize import word_tokenize              # the word cutter from file 01
from nltk.corpus import stopwords                    # the glue-word list from file 04

nltk.download("wordnet", quiet=True)                 # download the WordNet meaning map
nltk.download("omw-1.4", quiet=True)                 # extra word data WordNet needs
nltk.download("punkt", quiet=True)                   # rules for finding word edges
nltk.download("punkt_tab", quiet=True)               # newer name for the same rules file
nltk.download("stopwords", quiet=True)               # the glue-word lists

stops = set(stopwords.words("english"))              # keep the glue words handy so we can ignore them


def meanings(word):                                  # every meaning-group WordNet knows for a word
    """
    Look a word up in WordNet and return only the meaning-groups that resolved.

    Why filter? WordNet is a data file plus an index into it. If an index entry
    points at an offset the data file does not confirm, NLTK returns None for
    that entry and warns, rather than failing. That is rare, but it means the
    list can legitimately contain None — so we drop those instead of letting a
    later `.definition()` call blow up on one bad entry.
    """
    return [syn for syn in wordnet.synsets(word) if syn is not None]

pair_a = "I want to apply for a home loan"           # what the customer typed
pair_b = "I need to request a housing mortgage"      # what our help article says — same meaning, different words
pair_c = "I want to close my savings account"        # a completely different request, for contrast


# ------------------------------------------------------------------------------
#  LEVEL 1 — EXACT MATCH: are the two texts identical?
# ------------------------------------------------------------------------------
print("\nLEVEL 1) EXACT MATCH")                      # heading
print("   text A:", pair_a)                          # show the first text
print("   text B:", pair_b)                          # show the second text
print("   are they identical?", pair_a == pair_b)    # compare them character by character
print("   >> Useless. Two people never phrase a request the same way.")   # why this level fails


# ------------------------------------------------------------------------------
#  LEVEL 2 — WORD OVERLAP: how many words do they share?
# ------------------------------------------------------------------------------
def overlap_score(text1, text2):                     # a small function that measures shared words
    words1 = {w.lower() for w in word_tokenize(text1) if w.isalpha() and w.lower() not in stops}   # meaningful words of text 1
    words2 = {w.lower() for w in word_tokenize(text2) if w.isalpha() and w.lower() not in stops}   # meaningful words of text 2
    shared = words1 & words2                         # the words that appear in BOTH sets
    total = words1 | words2                          # all the different words across both sets
    score = len(shared) / len(total) if total else 0  # shared divided by total, giving 0.0 to 1.0
    return score, shared                             # hand back the score and the actual shared words


print("\nLEVEL 2) WORD OVERLAP")                     # heading
score_ab, shared_ab = overlap_score(pair_a, pair_b)  # compare our two same-meaning sentences
score_ac, shared_ac = overlap_score(pair_a, pair_c)  # compare against the different-meaning sentence

print(f"   A vs B (same meaning)      : score {score_ab:.2f}, shared words {shared_ab or '{}'}")   # should be high, but is not
print(f"   A vs C (different meaning) : score {score_ac:.2f}, shared words {shared_ac or '{}'}")   # is actually higher!
print("   >> Broken. The two sentences that MEAN the same share no words,")   # explain the failure
print("      while the unrelated one scores higher just by saying 'want'.")   # the exact reason it fails


# ------------------------------------------------------------------------------
#  LEVEL 3 — WORDNET: a dictionary that knows which words are related
# ------------------------------------------------------------------------------
#  WordNet groups English words into "synsets" — sets of words sharing a meaning.
#  It also links those groups into a family tree: a "mortgage" is a kind of
#  "loan", which is a kind of "debt". Because we can walk that tree, we can
#  measure how CLOSE two words are in meaning.
# ------------------------------------------------------------------------------
print("\nLEVEL 3) WORDNET — a dictionary that understands relationships")   # heading

print("\n   3a) what does WordNet know about the word 'loan'?")   # sub-heading
for syn in meanings("loan")[:3]:                     # look at the first 3 meaning-groups for "loan"
    print(f"      meaning : {syn.definition()}")     # print the plain-English definition
    print(f"      words in this group: {syn.lemma_names()}")   # print the other words that share this meaning

print("\n   3b) how close in meaning are these word pairs?")   # sub-heading
word_pairs = [                                       # pairs we want to score, from very close to unrelated
    ("loan", "mortgage"),
    ("bank", "finance"),
    ("customer", "client"),
    ("loan", "banana"),
]

for w1, w2 in word_pairs:                            # go through each pair
    syn1 = meanings(w1)                              # find all meaning-groups for the first word
    syn2 = meanings(w2)                              # find all meaning-groups for the second word
    if syn1 and syn2:                                # only continue if WordNet knows both words
        best = max(                                  # try every combination and keep the closest match
            (s1.wup_similarity(s2) or 0)             # wup_similarity scores closeness from 0.0 to 1.0
            for s1 in syn1 for s2 in syn2            # compare every meaning of w1 against every meaning of w2
        )
        bar = "#" * int(best * 30)                   # draw a simple bar so the number is easy to feel
        print(f"      {w1:<10} vs {w2:<10} = {best:.2f}  {bar}")   # print the pair and its closeness score
# "loan" vs "mortgage" scores high because WordNet knows one is a kind of the other.
# "loan" vs "banana" scores low because they sit far apart in the tree.
# This is the first method that understands MEANING rather than spelling.


# ------------------------------------------------------------------------------
#  PART 4 — Using WordNet to compare whole sentences
# ------------------------------------------------------------------------------
def sentence_similarity(text1, text2):               # score two full sentences, not just two words
    words1 = [w.lower() for w in word_tokenize(text1) if w.isalpha() and w.lower() not in stops]   # meaningful words of text 1
    words2 = [w.lower() for w in word_tokenize(text2) if w.isalpha() and w.lower() not in stops]   # meaningful words of text 2

    total = 0                                        # running total of the best scores
    count = 0                                        # how many words we managed to score
    for w1 in words1:                                # take each meaningful word from the first sentence
        syn1 = meanings(w1)                          # look it up in WordNet
        if not syn1:                                 # if WordNet has never heard of it
            continue                                 # skip it
        best_for_this_word = 0                       # track the closest match found in the other sentence
        for w2 in words2:                            # compare it against every word in the second sentence
            syn2 = meanings(w2)                      # look that one up too
            if not syn2:                             # skip unknown words again
                continue                             # move on
            score = max((s1.wup_similarity(s2) or 0) for s1 in syn1 for s2 in syn2)   # closest meaning match
            best_for_this_word = max(best_for_this_word, score)   # keep the best score seen so far
        total += best_for_this_word                  # add this word's best score to the running total
        count += 1                                   # remember that we scored one more word
    return total / count if count else 0             # the average = how similar the sentences are overall


print("\n4) COMPARING WHOLE SENTENCES WITH WORDNET")   # heading
print(f"   A: {pair_a}")                             # remind ourselves of the three sentences
print(f"   B: {pair_b}")                             # the same-meaning one
print(f"   C: {pair_c}")                             # the different-meaning one
print(f"\n   A vs B (same meaning)      = {sentence_similarity(pair_a, pair_b):.2f}")   # should now score HIGH
print(f"   A vs C (different meaning) = {sentence_similarity(pair_a, pair_c):.2f}")     # should score lower
print("   >> Finally the same-meaning pair scores higher. Meaning beat spelling.")      # the win


# ==============================================================================
#  KEY TAKEAWAY
#     Matching text by SPELLING fails, because people say the same thing in
#     different words. Semantic similarity measures MEANING instead.
#     The ladder we climbed:
#       exact match  -> useless
#       word overlap -> blind to synonyms
#       WordNet      -> understands synonyms, but is slow and English-only,
#                       and it scores single words rather than whole ideas
#     THE MODERN ANSWER is to turn text into lists of numbers where closeness
#     equals similar meaning. Those number lists are called EMBEDDINGS, and they
#     are what file 08 is about. Files 07 to 10 build up to exactly that.
# ==============================================================================

# -> exact match says "False" even though the meaning is identical
# -> word overlap wrongly scores the UNRELATED sentence higher
# -> WordNet scores loan/mortgage high and loan/banana low
# -> WordNet finally ranks the same-meaning sentence pair above the different one
