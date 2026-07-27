# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 14 — PART-OF-SPEECH (POS) TAGGING
# ==============================================================================
#
#  WHAT IS PART-OF-SPEECH TAGGING?
#     Every word in a sentence has a JOB. Some name things (nouns), some describe
#     actions (verbs), some add detail (adjectives), some just hold the sentence
#     together (prepositions, articles).
#     POS tagging is labelling every word with the job it is doing. It is the
#     grammar lesson from school, done automatically and at scale.
#
#  WHY IS THIS USEFUL?
#     - PULL OUT TOPICS   : the NOUNS of a document are usually what it is about
#     - PULL OUT ACTIONS  : the VERBS tell you what happened
#     - PULL OUT OPINIONS : the ADJECTIVES carry most of the sentiment
#     - HELP OTHER TOOLS  : lemmatization (file 03) needs to know a word's job to
#                           pick the right dictionary form
#
#  THE CATCH THAT MAKES IT INTERESTING
#     The same word can do different jobs in different sentences:
#         "the bank approved my loan"   -> bank is a NOUN (a company)
#         "please bank the cheque"      -> bank is a VERB (an action)
#     So a tagger cannot just look words up in a list. It must read the whole
#     sentence and decide from context. That is why it is a trained model.
#
#  TWO KINDS OF TAG (this confuses everyone at first)
#     COARSE tags are simple and readable  : NOUN, VERB, ADJ
#     FINE tags are detailed and cryptic   : NN, NNS, VBD, VBG, JJ
#     The fine tags carry extra information — NN is a singular noun while NNS is
#     plural, VBD is a past-tense verb while VBG ends in "-ing".
#     Start with the coarse tags; reach for the fine ones when you need detail.
#
#  ABOUT THIS FILE
#     We tag a banking sentence with both NLTK and spaCy, decode what the cryptic
#     tags mean, prove that context decides a word's job, and then use tagging for
#     three genuinely practical jobs: extracting topics, extracting actions, and
#     extracting the opinion words from customer feedback.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk import pos_tag                             # NLTK's part-of-speech tagger
from nltk.tokenize import word_tokenize              # the word cutter from file 01
import spacy                                         # a modern library that also tags words
from spacy import explain                            # turns short grammar codes into plain English

nltk.download("punkt", quiet=True)                   # rules for finding word edges
nltk.download("punkt_tab", quiet=True)               # newer name for the same rules file
nltk.download("averaged_perceptron_tagger", quiet=True)       # the trained tagger model
nltk.download("averaged_perceptron_tagger_eng", quiet=True)   # newer name for the same model

nlp = spacy.load("en_core_web_sm")                   # load spaCy's small English model
from observability import observe            # our one-line tracing helper (introduced in topic 2)

sentence = "The senior manager quickly approved three large housing loans yesterday."   # a banking sentence


# ------------------------------------------------------------------------------
#  PART 1 — Tagging with NLTK
# ------------------------------------------------------------------------------
print("\n1) TAGGING WITH NLTK")                      # heading
print("   the sentence:", sentence)                  # show what we are tagging

tokens = word_tokenize(sentence)                     # cut the sentence into words first
nltk_tags = pos_tag(tokens)                          # label each word with its job

print(f"\n   {'WORD':<12}{'TAG':<7}{'WHAT THAT TAG MEANS'}")   # column titles
print("   " + "-" * 56)                              # a divider line
for word, tag in nltk_tags:                          # go through each tagged word
    meaning = explain(tag) or "punctuation"          # decode the cryptic tag into English
    print(f"   {word:<12}{tag:<7}{meaning}")         # print the word, its tag, and the meaning
# NLTK gives you only the FINE tags, which is why they look cryptic.


# ------------------------------------------------------------------------------
#  PART 2 — Tagging with spaCy (which gives you both kinds of tag)
# ------------------------------------------------------------------------------
print("\n2) TAGGING WITH spaCy")                     # heading

doc = nlp(sentence)                                  # run the sentence through spaCy

print(f"\n   {'WORD':<12}{'SIMPLE':<8}{'DETAILED':<10}{'WHAT THE DETAILED TAG MEANS'}")   # column titles
print("   " + "-" * 66)                              # a divider line
for token in doc:                                    # go through each token
    meaning = explain(token.tag_) or "-"             # decode the detailed tag
    print(f"   {token.text:<12}{token.pos_:<8}{token.tag_:<10}{meaning}")   # print all four columns

print("\n   >> The SIMPLE column is readable at a glance: NOUN, VERB, ADJ.")   # the coarse tags
print("   >> The DETAILED column adds precision: NNS means a PLURAL noun,")    # what fine tags add
print("      and VBD means a PAST TENSE verb.")                                # another example


# ------------------------------------------------------------------------------
#  PART 3 — PROOF that context decides the job
# ------------------------------------------------------------------------------
print("\n3) THE SAME WORD, DIFFERENT JOBS")          # heading

context_pairs = [                                    # each pair uses one word in two different jobs
    ("The bank approved my loan", "Please bank the cheque today"),
    ("I need to book a meeting", "Please read this book"),
    ("They will charge a fee", "The charge was reversed"),
]

for sentence_a, sentence_b in context_pairs:         # go through each pair of sentences
    doc_a = nlp(sentence_a)                          # tag the first sentence
    doc_b = nlp(sentence_b)                          # tag the second sentence
    shared = ({t.text.lower() for t in doc_a} & {t.text.lower() for t in doc_b})   # find words in both
    target = next(w for w in ["bank", "book", "charge"] if w in shared)            # pick the word we care about

    job_a = next(t.pos_ for t in doc_a if t.text.lower() == target)   # its job in the first sentence
    job_b = next(t.pos_ for t in doc_b if t.text.lower() == target)   # its job in the second sentence

    print(f"\n   the word '{target}':")              # heading for this word
    print(f"      '{sentence_a}'")                   # show the first sentence
    print(f"         -> {target} is a {job_a}")      # and the job it does there
    print(f"      '{sentence_b}'")                   # show the second sentence
    print(f"         -> {target} is a {job_b}")      # and the different job it does there

print("\n   >> Same spelling, different jobs, correctly identified each time.")   # the result
print("   >> A simple word list could never do this. Context is everything.")     # why a model is needed


# ------------------------------------------------------------------------------
#  PART 4 — Practical use one: what is this document about?
# ------------------------------------------------------------------------------
#  The NOUNS in a document are usually its subject matter. Extracting just the
#  nouns is a quick, surprisingly effective way to summarise a topic.
# ------------------------------------------------------------------------------
print("\n4) EXTRACTING TOPICS (the nouns)")          # heading

report = ("The bank reported strong growth in mortgage lending during the quarter. "   # a short business report
          "Customers increased their deposits, while the fraud team investigated "
          "several suspicious transactions across multiple branches.")

print("   the text:", report[:70], "...")            # show a trimmed version of the text

with observe("extract topics from report", characters=len(report)) as step:   # record this step
    doc4 = nlp(report)                               # tag the whole report
    step.result(nouns=[t.lemma_ for t in doc4 if t.pos_ in ("NOUN", "PROPN")])   # record the topics
nouns = [t.lemma_ for t in doc4 if t.pos_ in ("NOUN", "PROPN")]   # keep the naming words, in dictionary form

print("\n   the nouns (its topics):", nouns)         # show what the document is about
print("   >> Reading just those words tells you the subject without the full text.")   # why this works


# ------------------------------------------------------------------------------
#  PART 5 — Practical use two: what happened? (the verbs)
# ------------------------------------------------------------------------------
print("\n5) EXTRACTING ACTIONS (the verbs)")         # heading

verbs = [t.lemma_ for t in doc4 if t.pos_ == "VERB"]   # keep the action words, in dictionary form
print("   the verbs (what happened):", verbs)        # show the actions
print("   >> Nouns tell you the SUBJECT. Verbs tell you the EVENTS.")   # the useful distinction
print("   >> Together they are a rough summary of any document.")        # combining them


# ------------------------------------------------------------------------------
#  PART 6 — Practical use three: pulling opinions out of feedback
# ------------------------------------------------------------------------------
#  Adjectives carry most of the opinion in a sentence. Extracting them is a fast
#  way to see how customers describe your service — and it pairs neatly with the
#  sentiment analysis from file 12.
# ------------------------------------------------------------------------------
print("\n6) EXTRACTING OPINIONS (the adjectives)")   # heading

reviews = [                                          # a handful of customer comments
    "The staff were friendly and the service was excellent",
    "A terrible experience with slow and unhelpful support",
    "The app is fast but the interface looks outdated",
]

for review in reviews:                               # go through each comment
    d = nlp(review)                                  # tag it
    adjectives = [t.text for t in d if t.pos_ == "ADJ"]   # keep only the describing words
    print(f"\n   \"{review}\"")                       # show the comment
    print(f"      opinion words: {adjectives}")      # show just the adjectives

print("\n   >> The adjectives alone capture the customer's opinion.")   # the result
print("   >> Collect these across thousands of reviews and you learn exactly")   # scaling it up
print("      which words customers use about your service, good and bad.")        # the business insight


# ==============================================================================
#  KEY TAKEAWAY
#     POS tagging labels each word with the job it is doing in the sentence.
#     Coarse tags (NOUN, VERB, ADJ) are readable; fine tags (NN, VBD, JJ) add detail.
#     A word's job depends on CONTEXT, so this needs a trained model, not a list.
#     THREE QUICK WINS
#       nouns      -> what the document is about
#       verbs      -> what happened
#       adjectives -> what people think
#     It also quietly powers other tools: lemmatization needs it, and so does the
#     structural analysis in file 05.
#     Classical NLP techniques like this remain useful in the LLM era because they
#     are fast, free, predictable and completely explainable.
# ==============================================================================

# -> every word in the sentence is labelled with its grammatical job
# -> "bank", "book" and "charge" are each correctly read two different ways
# -> the nouns alone reveal the document's topic
# -> the adjectives alone reveal the customer's opinion
