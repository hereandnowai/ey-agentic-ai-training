# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 02 — STEMMING
# ============================================================================
#
#  WHAT IS IT?
#     "invest", "investing", "invested", "investment" are obviously one idea
#     to a human, and four unrelated words to a computer.
#     Stemming is the quick fix: chop the endings off so they collapse into
#     one stub — "invest". Like trimming a plant back to its stem, which is
#     exactly where the name comes from.
#
#  WHY WOULD A BANK WANT THAT?
#     A customer searching "loan repayment" should also find "loans repaid"
#     and "repaying the loan". Collapsing the forms makes the search match,
#     and shrinks the vocabulary so every later step is faster.
#
#  THE CATCH
#     Stemming is blind chopping. It does not understand meaning, so
#     "business" becomes "busi". That is acceptable — the computer only needs
#     stubs that MATCH consistently, not stubs you can read. When you do need
#     real words, use lemmatization (file 03).
#
#  ABOUT THIS FILE
#     A before/after table, then a whole sentence, then the ugly side: where
#     chopping produces nonsense and merges two words that should stay apart.
# ============================================================================

import nltk                              # the classic toolkit for text
from nltk.stem import PorterStemmer, SnowballStemmer   # two ending-choppers
from nltk.tokenize import word_tokenize  # the word cutter from file 01

nltk.download("punkt_tab", quiet=True)   # rules that help NLTK find word edges

porter = PorterStemmer()                 # the original stemmer, from 1980
snowball = SnowballStemmer("english")    # a newer, slightly gentler version


# ----------------------------------------------------------------------------
#  PART 1 — Watch the endings get chopped
# ----------------------------------------------------------------------------
WORDS = ["invest", "investing", "invested", "investment",   # a list of banking words, each written in several different forms
         "banking", "banks", "payment", "paying", "paid",
         "approval", "approved", "approving"]

print("\n1) WORD BY WORD")   # print a heading so the output is easy to follow
print(f"   {'ORIGINAL':<14} {'PORTER':<14} SNOWBALL")   # column headings, padded with spaces so the three columns line up
for w in WORDS:                          # stem each word with both tools
    print(f"   {w:<14} {porter.stem(w):<14} {snowball.stem(w)}")   # print the word, then what each of the two choppers turned it into

#  The whole "invest" family collapses to one stub. That is the entire point:
#  four things the computer saw as unrelated are now a single searchable term.


# ----------------------------------------------------------------------------
#  PART 2 — Stemming a whole sentence
# ----------------------------------------------------------------------------
TEXT = "The bank approved several loans after reviewing the applicants earnings."   # one ordinary banking sentence to chop up

print("\n2) A FULL SENTENCE")   # a heading for this second part
tokens = word_tokenize(TEXT)             # always tokenize first (file 01)
print("   before:", " ".join(tokens))   # show the sentence as it came in, glued back together with spaces
print("   after :", " ".join(porter.stem(t) for t in tokens))   # chop the ending off every word, then glue them back together and show it

#  The result is not English any more. It does not need to be — no human will
#  read it. It only has to be consistent.


# ----------------------------------------------------------------------------
#  PART 3 — The ugly side: where chopping goes wrong
# ----------------------------------------------------------------------------
print("\n3) WHERE STEMMING LOOKS SILLY")   # a heading for the part where chopping goes wrong
for w in ["business", "policy", "policies", "analysis", "universe", "university"]:   # six awkward words that chop badly
    print(f"   {w:<12} -> {porter.stem(w)}")   # show each awkward word next to the stub the chopper produced

#  "business" -> "busi" and "policy" -> "polici" are not real words, which is
#  ugly but harmless. The last two rows are the real problem: "universe" and
#  "university" BOTH become "univers", so two different ideas are silently
#  merged. That is called over-stemming, and it is the main risk here.
#  Imagine it happening to two of your product names.


# ============================================================================
#  KEY TAKEAWAY
#     Stemming = fast, blind chopping so related forms match.
#     Pros : very fast, no dictionary, shrinks the vocabulary.
#     Cons : produces non-words, and can merge words that should stay apart.
#     Use it when nobody reads the output (a search index). When you need real
#     words, use lemmatization — the next file.
# ============================================================================

# -> the whole "invest" family collapses to the single stub "invest"
# -> a stemmed sentence is no longer readable English, and that is fine
# -> "universe" and "university" both become "univers" — over-stemming
