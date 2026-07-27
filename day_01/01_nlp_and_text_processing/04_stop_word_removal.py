# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 04 — STOP WORD REMOVAL
# ==============================================================================
#
#  WHAT ARE STOP WORDS?
#     Read this sentence but ONLY the important bits:
#         "the customer has applied for a home loan at our branch"
#     Your brain probably kept: customer, applied, home, loan, branch.
#     It quietly threw away: the, has, for, a, at, our.
#     Those thrown-away words are STOP WORDS — the glue words of English. They
#     appear in almost every sentence ever written, so they tell you almost
#     nothing about what a particular sentence is ABOUT.
#
#  WHY REMOVE THEM?
#     Imagine counting words across ten thousand customer complaints. The top of
#     your list would be "the", "a", "is", "of" — completely useless. Removing
#     stop words means the words that actually rise to the top are "refund",
#     "delay", "fraud", "charge". You get signal instead of noise, and your data
#     gets smaller and faster to work with at the same time.
#
#  THE WARNING (please read this one carefully)
#     Standard stop word lists contain "not", "no" and "never".
#     Remove them and "I did not receive my refund" becomes "receive refund" —
#     which means the OPPOSITE of what the customer said. For sentiment analysis
#     that is a disaster. So: stop word removal is a tool, not a ritual. Think
#     before you apply it.
#
#  ABOUT THIS FILE
#     We look at what is actually inside the stop word list, strip stop words
#     from a banking sentence with both NLTK and spaCy, measure how much smaller
#     the text got, show the negation trap in action, and finally build a
#     CUSTOM list — because real projects always need to adjust the defaults.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.corpus import stopwords                    # NLTK's ready-made lists of glue words
from nltk.tokenize import word_tokenize              # the word cutter from file 01
import spacy                                         # a modern library that also knows stop words

nltk.download("stopwords", quiet=True)               # download the stop word lists
nltk.download("punkt", quiet=True)                   # rules file for finding word edges
nltk.download("punkt_tab", quiet=True)               # newer name for the same rules file

nlp = spacy.load("en_core_web_sm")                   # spaCy's small English model

english_stops = set(stopwords.words("english"))      # grab the English list; a set makes look-ups instant
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — What is actually in the list?
# ------------------------------------------------------------------------------
print("\n1) LOOKING INSIDE THE STOP WORD LIST")      # heading
print("   how many stop words does NLTK know?", len(english_stops))   # the size of the list
print("   a sample of them:", sorted(english_stops)[:25])             # show the first 25 in alphabetical order
print("   is 'the' a stop word? ", "the" in english_stops)            # check a very common glue word
print("   is 'not' a stop word? ", "not" in english_stops)            # check the dangerous one from the warning
print("   is 'loan' a stop word?", "loan" in english_stops)           # a meaningful word is NOT in the list


# ------------------------------------------------------------------------------
#  PART 2 — Removing stop words with NLTK
# ------------------------------------------------------------------------------
sentence = "The customer has applied for a home loan at our branch and is waiting for the approval."   # a normal banking sentence

print("\n2) REMOVING STOP WORDS WITH NLTK")          # heading
tokens = word_tokenize(sentence)                     # cut the sentence into words first
with observe("remove stop words", sentence=sentence) as step:   # record this step
    kept = [t for t in tokens if t.lower() not in english_stops and t.isalpha()]   # keep only meaningful words
    step.result(before=len(tokens), after=len(kept), kept=kept)   # record how much shrank
removed = [t for t in tokens if t.lower() in english_stops]                    # collect the words we threw away, just to look at them

print("   original :", " ".join(tokens))             # the sentence as it came in
print("   kept     :", kept)                         # the meaningful words that survived
print("   thrown out:", removed)                     # the glue words we dropped
print(f"   size: {len(tokens)} words -> {len(kept)} words "   # show the before and after counts
      f"({100 - round(len(kept) / len(tokens) * 100)}% smaller)")   # and the percentage saved
# The surviving words alone still tell you what the sentence was about:
# customer, applied, home, loan, branch, waiting, approval.


# ------------------------------------------------------------------------------
#  PART 3 — Removing stop words with spaCy
# ------------------------------------------------------------------------------
print("\n3) REMOVING STOP WORDS WITH spaCy")         # heading
doc = nlp(sentence)                                  # run the sentence through spaCy
spacy_kept = [t.text for t in doc if not t.is_stop and not t.is_punct]   # keep tokens that are neither glue nor punctuation
print("   kept:", spacy_kept)                        # show what survived
print("   spaCy knows", len(nlp.Defaults.stop_words), "stop words")   # spaCy's list is a slightly different size
# The two libraries disagree slightly on what counts as glue. That is normal.


# ------------------------------------------------------------------------------
#  PART 4 — THE NEGATION TRAP (the mistake to avoid)
# ------------------------------------------------------------------------------
print("\n4) THE NEGATION TRAP — when removal changes the meaning")   # heading
complaint = "I did not receive my refund and I am not happy with this service"   # an angry customer complaint

trap_tokens = word_tokenize(complaint)               # cut the complaint into words
trap_kept = [t for t in trap_tokens if t.lower() not in english_stops and t.isalpha()]   # apply the standard removal

print("   what the customer said :", complaint)      # the original, clearly negative
print("   what the computer keeps:", " ".join(trap_kept))   # what is left after removal
print("   >> 'not' was deleted twice. The complaint now reads as POSITIVE.")   # spell out the damage
print("   >> Never strip stop words before sentiment analysis without checking.")   # the lesson


# ------------------------------------------------------------------------------
#  PART 5 — Building a CUSTOM stop word list (what real projects do)
# ------------------------------------------------------------------------------
print("\n5) A CUSTOM LIST FOR OUR OWN PROJECT")      # heading

custom_stops = set(english_stops)                    # start from a copy of the standard list
custom_stops.discard("not")                          # PUT BACK the negation words we must keep
custom_stops.discard("no")                           # same for "no"
custom_stops.discard("never")                        # same for "never"
custom_stops.update({"bank", "customer", "account"})  # ADD words that are everywhere in OUR data, so they carry no signal

print("   we removed 'not', 'no', 'never' from the list so meaning survives")   # explain the first change
print("   we added 'bank', 'customer', 'account' because every document has them")   # explain the second change

safe_kept = [t for t in trap_tokens if t.lower() not in custom_stops and t.isalpha()]   # re-run the complaint with our better list
print("   the complaint with our custom list:", " ".join(safe_kept))   # now the negatives survive
print("   >> the meaning is preserved this time")    # confirm the fix worked


# ==============================================================================
#  KEY TAKEAWAY
#     Stop words = the glue words that appear everywhere and mean little.
#     Removing them sharpens word counts, search and topic finding.
#     BUT it can destroy meaning — especially negation.
#     RULE OF THUMB
#       - Search, keyword extraction, topic clustering -> remove them.
#       - Sentiment analysis, translation, anything fed to an LLM -> keep them.
#     Always tailor the list to your own data instead of using the default blindly.
# ==============================================================================

# -> the sentence shrinks by roughly half but still says what it is about
# -> the complaint LOSES its negative meaning under the standard list
# -> a custom list fixes that, and also drops words specific to our domain
