# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 02 — STEMMING
# ==============================================================================
#
#  WHAT IS STEMMING?
#     Think of the words "invest", "investing", "invested", "investment" and
#     "investments". To a human these are obviously the same idea wearing
#     different clothes. To a computer they are five totally unrelated words.
#     Stemming is the quick fix: chop the endings off so they all collapse into
#     one common stub — here, "invest".
#     It is a bit like trimming the branches off a plant to get back to the stem.
#     That is literally where the name comes from.
#
#  WHY WOULD WE WANT THAT?
#     If a customer searches for "loan repayment", we also want to find documents
#     that say "loans repaid" and "repaying the loan". Collapsing all those forms
#     into one stub means the search matches. It also shrinks our vocabulary,
#     which makes later steps faster and less confused.
#
#  THE CATCH (important!)
#     Stemming is crude. It follows blind chopping rules and does NOT understand
#     meaning. So "business" becomes "busi" and "policy" becomes "polici" —
#     stubs that are not real English words at all. That is acceptable, because
#     the computer only needs them to MATCH each other consistently, not to be
#     readable. When you do need real words, use LEMMATIZATION (the next file).
#
#  ABOUT THIS FILE
#     We run a list of banking words through two different stemmers and print a
#     before/after table so the chopping is visible. Then we stem a whole
#     sentence, and finally we show the ugly side — cases where stemming
#     produces nonsense or wrongly merges two different words.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.stem import PorterStemmer, SnowballStemmer  # two ready-made "ending choppers"
from nltk.tokenize import word_tokenize              # the word cutter we learned about in file 01

nltk.download("punkt", quiet=True)                   # rules file that helps NLTK find word edges
nltk.download("punkt_tab", quiet=True)               # newer name for the same rules file

porter = PorterStemmer()                             # the original, most famous stemmer (from 1980)
snowball = SnowballStemmer("english")                # a newer, slightly gentler and smarter version
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — Watch the endings get chopped off
# ------------------------------------------------------------------------------
words = [                                            # a list of everyday banking words in different forms
    "invest", "investing", "invested", "investment", "investments",
    "banking", "banks", "banked",
    "payment", "paying", "paid",
    "approval", "approved", "approving",
]

print("\n1) STEMMING WORD BY WORD")                  # heading so the output is easy to read
print(f"{'ORIGINAL WORD':<15} {'PORTER STEM':<15} {'SNOWBALL STEM'}")   # column titles
print("-" * 45)                                      # a divider line made of 45 dashes
for w in words:                                      # go through each word one at a time
    print(f"{w:<15} {porter.stem(w):<15} {snowball.stem(w)}")   # print the word, then its two stemmed versions
# Look at the "invest" family: five different words all collapse to "invest".
# That is the whole point — five things the computer saw as unrelated are now one.


# ------------------------------------------------------------------------------
#  PART 2 — Stemming a whole sentence
# ------------------------------------------------------------------------------
sentence = "The bank approved several loans after reviewing the applicants earnings and existing repayments."   # a normal banking sentence

print("\n2) STEMMING A FULL SENTENCE")               # heading
tokens = word_tokenize(sentence)                     # first cut the sentence into words (always tokenize first!)
with observe("stem a sentence", sentence=sentence) as step:   # record this step
    stemmed = [porter.stem(t) for t in tokens]       # chop the ending off every single token
    step.result(before=tokens, after=stemmed)        # record the before and after
print("   before:", " ".join(tokens))                # glue the original tokens back together and show them
print("   after :", " ".join(stemmed))               # glue the stemmed tokens back together and show them
# Notice the result is not proper English any more. It does not need to be.


# ------------------------------------------------------------------------------
#  PART 3 — The ugly side: when stemming goes wrong
# ------------------------------------------------------------------------------
print("\n3) WHERE STEMMING LOOKS SILLY")             # heading
tricky = ["business", "policy", "policies", "analysis", "finally", "generous", "university", "universe"]   # words that stem badly
for w in tricky:                                     # walk through the tricky words
    print(f"   {w:<12} -> {porter.stem(w)}")         # show what the chopper turns each one into
# "business" -> "busi"      : not a real word
# "policy"   -> "polici"    : not a real word
# "universe" and "university" both -> "univers" : two DIFFERENT ideas wrongly merged!
# That last one is called "over-stemming", and it is the main risk of this method.


# ==============================================================================
#  KEY TAKEAWAY
#     Stemming = fast, blind chopping of word endings so related forms match.
#     Pros : very fast, no dictionary needed, shrinks the vocabulary.
#     Cons : produces non-words, and sometimes merges words that should stay apart.
#     Use it when speed matters more than readability (e.g. a search index).
#     When you need REAL words, use lemmatization — that is the next file.
# ==============================================================================

# -> the whole "invest" family collapses to the single stub "invest"
# -> a stemmed sentence is no longer readable English, and that is fine
# -> "universe" and "university" both become "univers" (an over-stemming mistake)
