# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 03 — LEMMATIZATION
# ==============================================================================
#
#  WHAT IS LEMMATIZATION?
#     A "lemma" is the word you would look up in a dictionary. If you look up
#     "better", the dictionary sends you to "good". If you look up "was", it
#     sends you to "be". That headword is the lemma.
#     Lemmatization is the job of turning any word form into its dictionary
#     headword — "paid" becomes "pay", "banks" becomes "bank", "was" becomes "be".
#
#  HOW IS IT DIFFERENT FROM STEMMING (the previous file)?
#     Stemming CHOPS. Lemmatization LOOKS UP.
#     Stemming turned "business" into "busi" — a stub that is not a real word.
#     Lemmatization keeps "business" as "business", because it consults an actual
#     dictionary of English instead of blindly cutting letters off the end.
#     The result is always a real word. The cost is that it is slower, and it
#     needs to know the word's job in the sentence to get the right answer.
#
#  WHY DOES THE WORD'S JOB MATTER?
#     Take the word "banking".
#       - As a NOUN it is the industry we work in     -> lemma is "banking"
#       - As a VERB it is what you do with a cheque   -> lemma is "bank"
#     Same spelling, two different dictionary headwords. So a lemmatizer must be
#     told (or must work out) whether the word is being used as a noun or a verb.
#
#  ABOUT THIS FILE
#     First we lemmatize with NLTK, where we must hand it the word's job by hand.
#     Then we watch the textbook example of this idea — the word "saw" — fail,
#     and work out exactly why. Then we lemmatize with spaCy, which works the job
#     out automatically from the sentence. Finally we put stemming and
#     lemmatization side by side in one table so the difference is impossible
#     to miss.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.stem import WordNetLemmatizer, PorterStemmer  # the dictionary look-up tool, and the chopper from file 02
import spacy                                         # a modern library that works out word jobs on its own

nltk.download("wordnet", quiet=True)                 # WordNet is the English dictionary NLTK looks words up in
nltk.download("omw-1.4", quiet=True)                 # extra word data that WordNet needs

lemmatizer = WordNetLemmatizer()                     # our dictionary look-up tool
stemmer = PorterStemmer()                            # the chopper from the previous file, for comparison
nlp = spacy.load("en_core_web_sm")                   # spaCy's small English model


# ------------------------------------------------------------------------------
#  PART 1 — NLTK: we must tell it the word's job
# ------------------------------------------------------------------------------
print("\n1) NLTK LEMMATIZER — the job of the word changes the answer")   # heading

print("   treating each word as a NOUN:")            # pos="n" means "treat this as a naming word"
for w in ["banks", "payments", "policies", "analyses", "earnings"]:   # plural banking nouns
    print(f"      {w:<12} -> {lemmatizer.lemmatize(w, pos='n')}")     # look up the singular dictionary form

print("   treating each word as a VERB:")            # pos="v" means "treat this as an action word"
for w in ["paid", "approving", "invested", "defaulted", "was"]:       # past/continuous banking verbs
    print(f"      {w:<12} -> {lemmatizer.lemmatize(w, pos='v')}")     # look up the base action form

print("   the SAME word, read two different ways:")  # the "banking" problem from the notes above
print(f"      banking as a noun -> {lemmatizer.lemmatize('banking', pos='n')}")   # the industry: stays "banking"
print(f"      banking as a verb -> {lemmatizer.lemmatize('banking', pos='v')}")   # the action: becomes "bank"
print(f"      saving  as a noun -> {lemmatizer.lemmatize('saving', pos='n')}")    # money set aside: stays "saving"
print(f"      saving  as a verb -> {lemmatizer.lemmatize('saving', pos='v')}")    # the action: becomes "save"
# This is why the word's job matters. Get the job wrong and you get the wrong lemma.


# ------------------------------------------------------------------------------
#  PART 1b — WHERE IT BREAKS: a word the lemmatizer gets wrong
# ------------------------------------------------------------------------------
#  The textbook example of this idea is the word "saw" — a cutting tool as a
#  noun, the past tense of "see" as a verb. It is a lovely example and NLTK
#  gets it WRONG. This is worth two minutes, because the reason is instructive.
# ------------------------------------------------------------------------------
print("\n1b) THE FAMOUS EXAMPLE THAT DOES NOT WORK")   # heading
print(f"      saw as a noun -> {lemmatizer.lemmatize('saw', pos='n')}")   # correct: the cutting tool
print(f"      saw as a verb -> {lemmatizer.lemmatize('saw', pos='v')}")   # WRONG: we expected "see"

from nltk.corpus import wordnet                      # the dictionary itself, so we can look inside
print(f"   what the dictionary actually offered: {wordnet._morphy('saw', 'v')}")   # both candidates it found

print("   >> The dictionary is not at fault. It found BOTH 'saw' and 'see'.")   # the lookup worked
print("   >> Two things then go wrong:")             # the explanation, in two steps
print("      1. 'to saw' — to cut with a saw — is itself a real English verb,")   # so "saw" is a legitimate verb lemma
print("         so 'saw' is a legitimate verb lemma and stays in the list.")      # it is not a mistake to include it
print("      2. NLTK returns the SHORTEST candidate. 'saw' and 'see' are both")   # min(lemmas, key=len)
print("         three letters, so the tie is broken by whichever came first —")   # a tie, resolved by list order
print("         and that is the word we started with.")                           # so nothing changes
print("   >> Lesson: a lemmatizer picks ONE answer from several. When the")       # the real takeaway
print("      dictionary is genuinely ambiguous, it can pick the wrong one,")      # and it does so silently
print("      silently. Check your own vocabulary rather than trusting the")       # what to do about it
print("      textbook example — this one is in the textbooks and it fails.")      # including this very example


# ------------------------------------------------------------------------------
#  PART 2 — spaCy: it works the job out by itself
# ------------------------------------------------------------------------------
sentence = "The bank was reviewing several applications and had already approved two housing loans."   # a normal banking sentence

print("\n2) spaCy LEMMATIZER — no need to tell it anything")   # heading
doc = nlp(sentence)                                  # run the sentence through spaCy
print(f"   {'TOKEN':<14} {'ITS JOB':<10} {'DICTIONARY FORM (LEMMA)'}")   # column titles
print("   " + "-" * 48)                              # a divider line
for token in doc:                                    # go through every token in the sentence
    if not token.is_punct:                           # skip punctuation marks, they have nothing to look up
        print(f"   {token.text:<14} {token.pos_:<10} {token.lemma_}")   # show the word, its job, and its lemma
# spaCy read the whole sentence, worked out that "was" and "reviewing" are verbs
# and that "applications" and "loans" are nouns, then picked the right lemma for each.


# ------------------------------------------------------------------------------
#  PART 3 — Head to head: stemming vs lemmatization
# ------------------------------------------------------------------------------
print("\n3) STEMMING vs LEMMATIZATION — side by side")   # heading
compare = ["business", "policies", "studies", "better", "was", "paid", "universities", "analysis"]   # words that show the gap clearly

print(f"   {'WORD':<15} {'STEM (chopped)':<18} {'LEMMA (looked up)'}")   # column titles
print("   " + "-" * 52)                              # a divider line
for w in compare:                                    # walk through the comparison words
    stem = stemmer.stem(w)                           # chop the ending off (the crude way)
    lemma = nlp(w)[0].lemma_                         # look the word up properly (the smart way)
    print(f"   {w:<15} {stem:<18} {lemma}")          # print all three next to each other
# Read down the middle column: "busi", "polici", "studi" — none are real words.
# Read down the right column: every single one is a real, readable English word.

#  ONE ROW TO LOOK AT TWICE — "better".
#  The header of this file said the dictionary sends "better" to "good". The
#  table above says "well". Both are right, for different readings:
#     "a better rate"      -> better is an ADJECTIVE -> good
#     "she did better"     -> better is an ADVERB    -> well
#  Given the bare word with no sentence around it, spaCy guesses adverb and
#  answers "well". Hand NLTK the adjective reading and it answers "good":
print(f"\n   'better' as an adjective -> {lemmatizer.lemmatize('better', pos='a')}")   # the "a better rate" reading
print(f"   'better' as an adverb    -> {lemmatizer.lemmatize('better', pos='r')}")     # the "she did better" reading
print("   >> Same word, no sentence, two defensible answers. This is the cost")   # the trade-off, restated
print("      of a tool that needs the word's job: no context, no certainty.")     # and why PART 2 matters


# ==============================================================================
#  KEY TAKEAWAY
#     Lemmatization = look the word up and return its dictionary headword.
#     Pros : always gives a real word; handles irregulars like was -> be.
#     Cons : slower than stemming, and needs to know the word's job — and when
#            the dictionary offers more than one answer it silently picks one,
#            which is how the famous "saw" example ends up wrong.
#     RULE OF THUMB
#       - Building a fast search index, nobody reads the output -> stemming.
#       - Output shown to a human, or fed to a model that needs real words
#         -> lemmatization. In modern projects this is almost always the choice.
# ==============================================================================

# -> "banking" gives "banking" as a noun but "bank" as a verb — the job decides
# -> "saw" as a verb gives "saw", NOT "see" — the textbook example fails, because
#    "to saw" is also a real verb and NLTK returns the shortest of a 3-3 tie
# -> spaCy works the job out automatically, so you do not have to
# -> stemming gives "busi"/"polici"; lemmatization gives "business"/"policy"
