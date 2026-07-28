# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 03 — LEMMATIZATION
# ============================================================================
#
#  WHAT IS IT?
#     A "lemma" is the word you would look up in a dictionary. Look up "was"
#     and the dictionary sends you to "be". That headword is the lemma.
#     Lemmatization turns any word form into its dictionary headword:
#     "paid" -> "pay", "banks" -> "bank", "was" -> "be".
#
#  HOW IS IT DIFFERENT FROM STEMMING?
#     Stemming CHOPS. Lemmatization LOOKS UP.
#     Stemming turned "business" into "busi" — not a word. Lemmatization keeps
#     "business", because it consults a real dictionary instead of cutting
#     letters off. The result is always a real word. The cost is that it is
#     slower, and it must know the word's job in the sentence.
#
#  WHY DOES THE WORD'S JOB MATTER?
#     Take "banking".
#       As a NOUN it is the industry we work in     -> lemma is "banking"
#       As a VERB it is what you do with a cheque   -> lemma is "bank"
#     Same spelling, two headwords. So a lemmatizer must be told, or must work
#     out, whether a word is a noun or a verb.
#
#  ABOUT THIS FILE
#     NLTK first, where we hand it the job by hand — including the textbook
#     example that FAILS. Then spaCy, which works the job out from the
#     sentence. Then stemming and lemmatization side by side.
# ============================================================================

import nltk                              # the classic toolkit for text
import spacy                             # works out word jobs on its own
from nltk.corpus import wordnet          # the dictionary NLTK looks words up in
from nltk.stem import PorterStemmer, WordNetLemmatizer   # chopper, and looker-up

nltk.download("wordnet", quiet=True)     # the English dictionary data
nltk.download("omw-1.4", quiet=True)     # extra word data WordNet needs

lemma = WordNetLemmatizer()              # our dictionary look-up tool
stemmer = PorterStemmer()                # the chopper from file 02
nlp = spacy.load("en_core_web_sm")       # spaCy's small English model


# ----------------------------------------------------------------------------
#  PART 1 — NLTK: we must tell it the word's job
# ----------------------------------------------------------------------------
print("\n1) NLTK — the job of the word changes the answer")   # a heading for this first part

print("   as NOUNS:", [lemma.lemmatize(w, "n")   # look up four plural words, telling the tool each one is a naming word
                       for w in ["banks", "payments", "policies", "analyses"]])
print("   as VERBS:", [lemma.lemmatize(w, "v")   # look up four action words, telling the tool each one is an action word
                       for w in ["paid", "approving", "invested", "was"]])

for w in ["banking", "saving"]:          # the same word, read two ways
    print(f"   {w:<8} noun -> {lemma.lemmatize(w, 'n'):<8}"   # print the same word looked up two ways, as a naming word and as an action
          f" verb -> {lemma.lemmatize(w, 'v')}")


# ----------------------------------------------------------------------------
#  PART 2 — WHERE IT BREAKS: the textbook example that fails
# ----------------------------------------------------------------------------
print("\n2) THE FAMOUS EXAMPLE THAT DOES NOT WORK")   # a heading for the part where the tool gets it wrong
print(f"   saw as a noun -> {lemma.lemmatize('saw', 'n')}")   # look up 'saw' as a naming word (the cutting tool) — this answer is right
print(f"   saw as a verb -> {lemma.lemmatize('saw', 'v')}   (we expected 'see')")   # look up 'saw' as an action word, where we expected 'see' but do not get it
print(f"   the dictionary offered: {wordnet._morphy('saw', 'v')}")   # peek inside the dictionary to see every answer it actually found

#  The textbook example of this idea is "saw" — a cutting tool as a noun, the
#  past tense of "see" as a verb. NLTK gets it WRONG, and the reason matters.
#
#  The dictionary is not at fault: it found BOTH "saw" and "see". Two things
#  then go wrong.
#    1. "to saw" — to cut with a saw — is itself a real English verb, so "saw"
#       is a legitimate lemma and stays in the list.
#    2. NLTK returns the SHORTEST candidate. Both are three letters, so the
#       tie is broken by list order — giving back the word we started with.
#
#  THE LESSON: a lemmatizer picks ONE answer out of several. When the
#  dictionary is genuinely ambiguous it can pick wrong, silently. Test your
#  own vocabulary; do not trust the textbook example. This one is in the
#  textbooks and it fails.


# ----------------------------------------------------------------------------
#  PART 3 — spaCy works the job out by itself
# ----------------------------------------------------------------------------
TEXT = "The bank was reviewing applications and had approved two housing loans."   # one ordinary banking sentence for spaCy to read

print("\n3) spaCy — no need to tell it anything")   # a heading for the spaCy part
print(f"   {'TOKEN':<14} {'JOB':<8} LEMMA")   # column headings for the table below
for t in nlp(TEXT):                      # spaCy reads the whole sentence first
    if not t.is_punct:                   # punctuation has nothing to look up
        print(f"   {t.text:<14} {t.pos_:<8} {t.lemma_}")   # print the word, the job spaCy decided it does, and its dictionary form

#  spaCy worked out that "was" and "reviewing" are verbs, and "applications"
#  and "loans" are nouns, then picked the right lemma for each. That context
#  is exactly what NLTK lacked in part 2.


# ----------------------------------------------------------------------------
#  PART 4 — Head to head
# ----------------------------------------------------------------------------
print("\n4) STEMMING vs LEMMATIZATION")   # a heading for the side-by-side comparison
print(f"   {'WORD':<14} {'STEM (chopped)':<16} LEMMA (looked up)")   # column headings for the comparison table
for w in ["business", "policies", "studies", "better", "was", "universities"]:   # six words chosen to show the gap between the two methods
    print(f"   {w:<14} {stemmer.stem(w):<16} {nlp(w)[0].lemma_}")   # print the word, the chopped stub, and the looked-up dictionary form

#  Middle column: "busi", "polici", "studi" — none are real words.
#  Right column: every one is real and readable.
#
#  LOOK TWICE AT "better". This file's header says a dictionary sends it to
#  "good", but the table says "well". Both are right, for different readings:
#     "a better rate"  -> ADJECTIVE -> good
#     "she did better" -> ADVERB    -> well
#  With no sentence around it, spaCy guesses adverb. Two defensible answers,
#  which is the cost of a tool that needs the word's job.
print(f"\n   'better' as adjective -> {lemma.lemmatize('better', 'a')}")   # look up 'better' as a describing word, which gives 'good'
print(f"   'better' as adverb    -> {lemma.lemmatize('better', 'r')}")   # look up 'better' as an adverb instead, which gives 'well'


# ============================================================================
#  KEY TAKEAWAY
#     Lemmatization = look the word up, return its dictionary headword.
#     Pros : always a real word; handles irregulars like was -> be.
#     Cons : slower, needs the word's job, and when the dictionary is
#            ambiguous it picks one answer silently — see "saw".
#     RULE OF THUMB
#       Fast search index, nobody reads it        -> stemming.
#       Output shown to a human or fed to a model -> lemmatization.
# ============================================================================

# -> "banking" gives "banking" as a noun but "bank" as a verb — the job decides
# -> "saw" as a verb gives "saw", NOT "see": the textbook example fails, because
#    "to saw" is also a verb and NLTK returns the shortest of a 3-3 tie
# -> spaCy works the job out automatically, so you do not have to
# -> stemming gives "busi"/"polici"; lemmatization gives "business"/"policy"
