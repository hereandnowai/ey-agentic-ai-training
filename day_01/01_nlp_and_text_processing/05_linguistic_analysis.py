# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 05 — LINGUISTIC ANALYSIS
# ============================================================================
#
#  WHAT IS IT?
#     So far we have cut text into words and cleaned them. But a sentence is
#     not a bag of words — it has structure. "The bank rejected the customer"
#     and "The customer rejected the bank" contain identical words and mean
#     opposite things. Linguistic analysis recovers that structure: which word
#     is the doer, which is the action, and what hangs off what.
#
#  WHY DOES A BANK CARE?
#     Those two sentences go to completely different teams. One is a lending
#     decision to review; the other is churn. Counting words cannot tell them
#     apart. Grammar can, and it is one line of code.
#
#  ABOUT THIS FILE
#     Every word opened up, then "who did what to whom", then the things being
#     talked about, then the reversed-sentence proof that structure matters.
# ============================================================================

import spacy                              # the library that reads structure
from spacy.glossary import explain        # turns grammar codes into English

nlp = spacy.load("en_core_web_sm")        # spaCy's small English model

TEXT = "The senior manager approved a large housing loan for the customer."   # one ordinary banking sentence for spaCy to read
doc = nlp(TEXT)                           # every word now carries its analysis


# ----------------------------------------------------------------------------
#  PART 1 — Open up every word
# ----------------------------------------------------------------------------
print("\n1) EVERY WORD, EXPLAINED")   # a heading for this first part
print(f"   {'WORD':<11}{'JOB':<8}{'ATTACHED TO':<12}ROLE")   # column headings, padded so the four columns line up
for t in doc:   # walk through the sentence one word at a time
    if t.is_punct:                        # punctuation has no structure
        continue   # skip this word and move to the next one
    print(f"   {t.text:<11}{t.pos_:<8}{t.head.text:<12}"   # print the word, its job, the word it hangs off, and its role
          f"{explain(t.dep_) or t.dep_}")

#  Read the ATTACHED TO column: nearly everything points back to "approved".
#  The verb is the centre of a sentence and everything else hangs off it.


# ----------------------------------------------------------------------------
#  PART 2 — Who did what to whom?
# ----------------------------------------------------------------------------
print("\n2) WHO DID WHAT TO WHOM")   # a heading for this second part
for t in doc:   # walk through the words again, looking for two particular roles
    if t.dep_ == "nsubj":                 # nsubj marks the DOER
        print("   doer  :", t.text)   # print who performed the action
    if t.dep_ == "dobj":                  # dobj marks what it was done TO
        print("   action:", t.head.text)   # print the action itself, which is the word this one hangs off
        print("   to    :", t.text)   # print who the action was done to

#  The computer has worked out: manager -> approved -> loan. That single fact
#  is the core meaning of the whole sentence, and it is now machine-readable.


# ----------------------------------------------------------------------------
#  PART 3 — The things being talked about
# ----------------------------------------------------------------------------
print("\n3) THE THINGS MENTIONED (noun chunks)")   # a heading for the noun-groups part
for chunk in doc.noun_chunks:             # a noun plus its describing words
    print(f"   '{chunk.text}'  (main word: {chunk.root.text})")   # print the whole phrase, and the single word at its centre

#  It grabbed "a large housing loan" as ONE thing, not four separate words.
#  That is how you pull clean topics out of a long document.


# ----------------------------------------------------------------------------
#  PART 4 — PROOF that structure beats counting
# ----------------------------------------------------------------------------
print("\n4) SAME WORDS, OPPOSITE MEANING")   # a heading for the proof at the end
for text in ["The bank rejected the customer.",   # two sentences built from exactly the same five words
             "The customer rejected the bank."]:
    d = nlp(text)   # let spaCy read this sentence and work out its structure
    doer = [t.text for t in d if t.dep_ == "nsubj"][0]   # find the word doing the action
    target = [t.text for t in d if t.dep_ == "dobj"][0]   # find the word the action was done to
    print(f"   '{text}'")   # show the sentence itself
    print(f"      {doer} -> rejected -> {target}")   # show the direction spaCy found: who did it to whom

#  Both sentences contain the SAME five words, so any method based on counting
#  scores them as identical — we prove exactly that in file 07. Structure is
#  the only thing on Day 1 that tells them apart.


# ============================================================================
#  KEY TAKEAWAY
#     A sentence carries meaning in its STRUCTURE, not only in its words.
#     Each part of speech answers a different business question:
#       nouns      -> what the message is about
#       verbs      -> what happened
#       adjectives -> what the customer thinks
#     Structure is more expensive than counting and needs a model per
#     language, so use it when direction matters — not on every document.
# ============================================================================

# -> nearly every word attaches to the verb, which is the sentence's centre
# -> spaCy extracts manager -> approved -> loan without any rules from us
# -> noun chunks capture "a large housing loan" as a single thing
# -> the reversed pair proves word counting cannot see direction
