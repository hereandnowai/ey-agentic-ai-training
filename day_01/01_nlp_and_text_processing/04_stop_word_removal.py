# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 04 — STOP WORD REMOVAL
# ============================================================================
#
#  WHAT IS IT?
#     Some words appear in almost every sentence and tell you nothing about
#     what it is ABOUT — "the", "is", "at", "and". They are the glue holding
#     the sentence together. Those are called stop words, and the standard
#     advice is to delete them.
#
#  WHY WOULD A BANK WANT THAT?
#     A search index gets smaller and faster, and the words that survive are
#     the ones that actually distinguish one complaint from another.
#
#  THE TRAP THIS FILE EXISTS TO SHOW
#     "not" is on the standard list. Delete it and a complaint turns into
#     praise, with no error and no warning. This is the single most damaging
#     mistake on Day 1, and you will see it happen below.
#
#  ABOUT THIS FILE
#     What is in the list, removal with NLTK and spaCy, the negation trap in
#     action, then a CUSTOM list — which is what real projects always need.
# ============================================================================

import nltk                              # the classic toolkit for text
import spacy                             # also knows about stop words
from nltk.corpus import stopwords        # NLTK's ready-made glue-word lists
from nltk.tokenize import word_tokenize  # the word cutter from file 01

nltk.download("stopwords", quiet=True)   # the stop word lists
nltk.download("punkt_tab", quiet=True)   # rules for finding word edges

nlp = spacy.load("en_core_web_sm")       # spaCy's small English model
STOPS = set(stopwords.words("english"))  # a set makes look-ups instant


# ----------------------------------------------------------------------------
#  PART 1 — What is actually in the list?
# ----------------------------------------------------------------------------
print("\n1) INSIDE THE STOP WORD LIST")   # a heading for this first part
print("   NLTK knows", len(STOPS), "stop words")   # count how many glue words the list holds
print("   a sample:", sorted(STOPS)[:12])   # show the first twelve of them, in alphabetical order
for w in ["the", "not", "loan"]:         # check three words of different kinds
    print(f"   is '{w}' a stop word? {w in STOPS}")   # ask whether each of our three test words is on the list

#  Note the middle answer. "not" is classed as glue, and that is the trap.


# ----------------------------------------------------------------------------
#  PART 2 — Removing them, with NLTK and with spaCy
# ----------------------------------------------------------------------------
TEXT = "The customer has applied for a home loan at our branch and is waiting."   # one ordinary banking sentence to strip

tokens = word_tokenize(TEXT)             # cut into words first
kept = [t for t in tokens if t.lower() not in STOPS and t.isalpha()]   # keep a word only if it is NOT glue and is made of letters

print("\n2) REMOVING STOP WORDS")   # a heading for this second part
print("   original:", " ".join(tokens))   # show the sentence as it came in, glued back together with spaces
print("   kept    :", kept)   # show only the words that survived
print(f"   size: {len(tokens)} -> {len(kept)} words "   # print how many words we started with and how many are left
      f"({100 - round(len(kept) / len(tokens) * 100)}% smaller)")

spacy_kept = [t.text for t in nlp(TEXT) if not t.is_stop and not t.is_punct]   # do the same job with spaCy, which has its own list of glue words
print("   spaCy keeps:", spacy_kept)   # show what spaCy chose to keep
print("   spaCy's list has", len(nlp.Defaults.stop_words), "words")   # count how many glue words spaCy knows, for comparison

#  The survivors alone still tell you the subject: customer, applied, home,
#  loan, branch, waiting. The two libraries disagree slightly on what counts
#  as glue, which is normal — neither list is official.


# ----------------------------------------------------------------------------
#  PART 3 — THE NEGATION TRAP
# ----------------------------------------------------------------------------
COMPLAINT = "I did not receive my refund and I am not happy with this service"   # an angry complaint, written the way a real customer would

trap = word_tokenize(COMPLAINT)   # cut the complaint into separate words
trap_kept = [t for t in trap if t.lower() not in STOPS and t.isalpha()]   # apply the standard glue-word removal to it

print("\n3) THE NEGATION TRAP")   # a heading for the part where this goes badly wrong
print("   customer said :", COMPLAINT)   # show what the customer actually wrote
print("   computer keeps:", " ".join(trap_kept))   # show what is left after removal — read it carefully

#  Read what survived: "receive refund happy service". Both "not"s were
#  deleted, so an angry complaint now reads as PRAISE. No error, no warning —
#  the pipeline is delighted with itself.
#  Never strip stop words before sentiment analysis without checking first.


# ----------------------------------------------------------------------------
#  PART 4 — A CUSTOM list, which is what real projects use
# ----------------------------------------------------------------------------
custom = set(STOPS) - {"not", "no", "never"}   # PUT BACK the negations
custom |= {"bank", "customer", "account"}      # ADD words that are everywhere

safe = [t for t in trap if t.lower() not in custom and t.isalpha()]   # strip the complaint again, this time using our own better list

print("\n4) WITH A CUSTOM LIST")   # a heading for the fixed version
print("   kept:", " ".join(safe))   # show the result, which now keeps the negative meaning

#  Two changes, opposite directions. We took the negations OUT of the list so
#  meaning survives. We added "bank", "customer", "account" because they
#  appear in every document we own and therefore carry no signal — they are
#  better candidates for removal than "not" ever was.


# ============================================================================
#  KEY TAKEAWAY
#     Every removal is a BET that you did not need that information.
#     Sometimes you lose the bet, and the failure is silent.
#     RULE OF THUMB
#       Search, keywords, topic clustering  -> remove them.
#       Sentiment, translation, LLM prompts -> keep them.
#     Always tailor the list to your own data instead of trusting the default.
# ============================================================================

# -> the sentence shrinks by about half but still says what it is about
# -> the complaint LOSES its negative meaning under the standard list
# -> a custom list fixes that, and drops domain words that carry no signal
