# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 05 — LINGUISTIC ANALYSIS
# ==============================================================================
#
#  WHAT IS LINGUISTIC ANALYSIS?
#     So far we have treated a sentence as a BAG of separate words. But a
#     sentence is not a bag — it has structure. Compare these two:
#         "The bank rejected the customer."
#         "The customer rejected the bank."
#     Exactly the same five words. Completely opposite meanings. The difference
#     is not WHICH words are present, it is WHO IS DOING WHAT TO WHOM.
#     Linguistic analysis is the job of uncovering that hidden structure.
#
#  WHAT DOES IT ACTUALLY GIVE US?
#     For each word it tells us:
#       - its JOB in the sentence (noun, verb, adjective...)
#       - which other word it is ATTACHED to, and how (its "head")
#       - its ROLE in the action (who acted, who was acted upon)
#     Put together, this forms a tree showing how the sentence is wired up.
#     This is called DEPENDENCY PARSING — because each word depends on another.
#
#  WHY DOES A BANK CARE?
#     "The customer complained about the agent" and "The agent complained about
#     the customer" need completely different handling. A bag of words cannot
#     tell them apart. Structure can. It also lets us pull out clean facts, like
#     every "thing" mentioned in a document (the noun chunks).
#
#  ABOUT THIS FILE
#     We take one banking sentence and open it right up: every word's job, what
#     it is attached to, and its role. Then we pull out the noun chunks (the
#     "things" being talked about), inspect fine grammar details like tense and
#     number, and finish with the reversed-sentence proof that structure matters.
# ==============================================================================

import spacy                                         # the library that reads sentence structure
from spacy import explain                            # a helper that turns short grammar codes into plain English

nlp = spacy.load("en_core_web_sm")                   # load spaCy's small English model
from observability import observe            # our one-line tracing helper (introduced in topic 2)

sentence = "The senior manager approved a large housing loan for the new customer in Mumbai."   # one banking sentence
with observe("parse sentence structure", sentence=sentence) as step:   # record this step
    doc = nlp(sentence)                              # run it through spaCy; every word now carries its analysis
    step.result(noun_chunks=[c.text for c in doc.noun_chunks])   # record the "things" it found


# ------------------------------------------------------------------------------
#  PART 1 — Open up every word in the sentence
# ------------------------------------------------------------------------------
print("\n1) EVERY WORD, FULLY EXPLAINED")            # heading
print(f"   {'WORD':<11}{'JOB':<8}{'ATTACHED TO':<13}{'ITS ROLE IN THE SENTENCE'}")   # column titles
print("   " + "-" * 62)                              # a divider line
for token in doc:                                    # walk through the sentence one word at a time
    if token.is_punct:                               # punctuation has no interesting structure
        continue                                     # so skip it and move to the next word
    role = explain(token.dep_) or token.dep_         # turn the short role code into readable English
    print(f"   {token.text:<11}{token.pos_:<8}{token.head.text:<13}{role}")   # word, job, the word it hangs off, its role
# Read the "ATTACHED TO" column: nearly everything points back to "approved".
# That is because the verb is the centre of the sentence — everything hangs off it.


# ------------------------------------------------------------------------------
#  PART 2 — Who did what to whom?
# ------------------------------------------------------------------------------
print("\n2) WHO DID WHAT TO WHOM")                   # heading
for token in doc:                                    # look through the words again
    if token.dep_ == "nsubj":                        # "nsubj" marks the DOER of the action
        print("   the DOER    :", token.text)        # print who performed the action
    if token.dep_ == "dobj":                         # "dobj" marks the THING the action was done to
        print("   the ACTION  :", token.head.text)   # the verb this thing hangs off is the action
        print("   done TO     :", token.text)        # and this is what received the action
# So the computer has now worked out: manager -> approved -> loan.
# That single fact is the core meaning of the whole sentence.


# ------------------------------------------------------------------------------
#  PART 3 — The "things" being talked about (noun chunks)
# ------------------------------------------------------------------------------
print("\n3) THE THINGS MENTIONED (noun chunks)")     # heading
for chunk in doc.noun_chunks:                        # a noun chunk is a noun plus the words describing it
    print(f"   '{chunk.text}'  (the main word is '{chunk.root.text}')")   # show the whole phrase and its key word
# Notice it grabbed "a large housing loan" as ONE thing, not four separate words.
# This is extremely useful for pulling clean topics out of long documents.


# ------------------------------------------------------------------------------
#  PART 4 — The fine print: tense, number, and other details
# ------------------------------------------------------------------------------
print("\n4) FINE GRAMMAR DETAILS")                   # heading
print(f"   {'WORD':<12}{'JOB':<8}{'DETAILED TAG':<14}{'EXTRA DETAIL'}")   # column titles
print("   " + "-" * 60)                              # a divider line
for token in doc:                                    # go through the words once more
    if token.pos_ in ("NOUN", "VERB", "ADJ"):        # only look at the meaning-carrying words
        detail = str(token.morph) or "-"             # morph holds details like tense and singular/plural
        print(f"   {token.text:<12}{token.pos_:<8}{token.tag_:<14}{detail}")   # print all four facts
# "approved" carries Tense=Past, so we know this already happened.
# Nouns carry Number=Sing or Number=Plur, so we know how many.


# ------------------------------------------------------------------------------
#  PART 5 — PROOF that structure matters more than word counts
# ------------------------------------------------------------------------------
print("\n5) SAME WORDS, OPPOSITE MEANING")           # heading

pair = [                                             # two sentences built from identical words
    "The bank rejected the customer.",
    "The customer rejected the bank.",
]

for text in pair:                                    # analyse each sentence in turn
    d = nlp(text)                                    # run it through spaCy
    doer = [t.text for t in d if t.dep_ == "nsubj"]  # find who is doing the action
    target = [t.text for t in d if t.dep_ == "dobj"] # find who is receiving the action
    print(f"   '{text}'")                            # show the sentence
    print(f"      the doer is '{doer[0]}', and it was done to '{target[0]}'")   # show the structure spaCy found

print("\n   Both sentences contain the SAME 5 words.")   # make the point explicit
print("   A word-counting approach would call them identical.")   # what a bag of words would wrongly conclude
print("   Structure is the only thing that tells them apart.")    # why this file exists


# ==============================================================================
#  KEY TAKEAWAY
#     Linguistic analysis reveals the wiring of a sentence, not just its words.
#     It gives you: each word's job, what it attaches to, and who did what to whom.
#     Noun chunks are a quick, practical win — clean "things" pulled from text.
#     Remember: word counting is fast but blind to meaning; structure sees more.
#     This is also the foundation for the NER work we do in file 13.
# ==============================================================================

# -> nearly every word hangs off the verb "approved"
# -> the computer extracts: manager -> approved -> loan
# -> "a large housing loan" is correctly grabbed as one single thing
# -> the two reversed sentences are correctly identified as opposites
