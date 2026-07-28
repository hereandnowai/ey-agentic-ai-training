# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 14 — PART-OF-SPEECH TAGGING
# ============================================================================
#
#  WHAT IS IT?
#     Labelling every word with its job in the sentence: noun, verb,
#     adjective, and so on. The same grammar you were taught at school, done
#     automatically and in context.
#
#  WHY DOES A BANK CARE?
#     Because each part of speech answers a different business question:
#       nouns      -> what the message is ABOUT (which product, which service)
#       verbs      -> what HAPPENED (rejected, failed, delayed)
#       adjectives -> what the customer THINKS (slow, helpful, unfair)
#     Same document, three questions, three parts of speech.
#
#  IT ALSO FEEDS FILE 03
#     Lemmatization needs the word's job to pick the right dictionary form.
#     Tagging is what supplies it, which is why spaCy could do automatically
#     what NLTK needed us to specify by hand.
#
#  ABOUT THIS FILE
#     Tagging with NLTK and spaCy, the same word doing different jobs, and
#     three practical extractions: topics, actions and opinions.
# ============================================================================

import nltk                               # the classic toolkit for text
import spacy                              # a modern library that also tags
from nltk import pos_tag                  # NLTK's tagger
from nltk.tokenize import word_tokenize   # the word cutter from file 01
from spacy.glossary import explain        # turns grammar codes into English

for data in ["punkt_tab", "averaged_perceptron_tagger_eng"]:   # go through the two data files these tools need
    nltk.download(data, quiet=True)       # rules and the trained tagger

nlp = spacy.load("en_core_web_sm")        # spaCy's small English model

TEXT = "The senior manager quickly approved three large housing loans."   # one ordinary banking sentence to label


# ----------------------------------------------------------------------------
#  PART 1 — Tagging, with NLTK and with spaCy
# ----------------------------------------------------------------------------
print("\n1) NLTK")   # a heading for the NLTK version
print(f"   {'WORD':<12}{'TAG':<7}MEANING")   # column headings for the table below
for word, tag in pos_tag(word_tokenize(TEXT)):   # cut the sentence into words, then label each word with its job
    print(f"   {word:<12}{tag:<7}{explain(tag) or 'punctuation'}")   # print the word, its short code, and what that code means in English

doc = nlp(TEXT)   # let spaCy read the same sentence
print("\n2) spaCy — simple and detailed tags")   # a heading for the spaCy version
print(f"   {'WORD':<12}{'SIMPLE':<8}{'DETAIL':<7}MEANING")   # column headings, this time with two levels of detail
for t in doc:   # go through every word spaCy found
    print(f"   {t.text:<12}{t.pos_:<8}{t.tag_:<7}{explain(t.tag_) or '-'}")   # print the word, its simple job, its detailed code, and the meaning

#  The SIMPLE column is readable at a glance: NOUN, VERB, ADJ. The DETAILED
#  column adds precision — NNS means a PLURAL noun, VBD a PAST TENSE verb.


# ----------------------------------------------------------------------------
#  PART 2 — The same word doing different jobs
# ----------------------------------------------------------------------------
print("\n3) SAME WORD, DIFFERENT JOB")   # a heading for the part where one word changes job
for word, sent_a, sent_b in [   # three words, each shown in two sentences doing two different jobs
        ("bank", "The bank approved my loan", "Please bank the cheque today"),
        ("book", "I need to book a meeting", "Please read this book"),
        ("charge", "They will charge a fee", "The charge was reversed")]:
    job_a = next(t.pos_ for t in nlp(sent_a) if t.text.lower() == word)   # find the job this word does in the first sentence
    job_b = next(t.pos_ for t in nlp(sent_b) if t.text.lower() == word)   # find the job the same word does in the second sentence
    print(f"   '{word}' is a {job_a} in \"{sent_a}\"")   # print the first sentence and the job the word does there
    print(f"   '{word}' is a {job_b} in \"{sent_b}\"")   # print the second sentence and the different job it does there

#  Same spelling, different jobs, correctly identified each time. A simple
#  word list could never do this — only context decides, and only a model
#  trained on real sentences can read context.


# ----------------------------------------------------------------------------
#  PART 3 — Three practical extractions from one document
# ----------------------------------------------------------------------------
REPORT = ("The bank reported strong growth in mortgage lending during the "   # a short business report, written across the lines below
          "quarter. Customers increased their deposits, while the fraud team "
          "investigated several suspicious transactions across branches.")

report = nlp(REPORT)   # let spaCy read and label the whole report
nouns = [t.lemma_ for t in report if t.pos_ in ("NOUN", "PROPN")]   # keep the naming words, in their dictionary form
verbs = [t.lemma_ for t in report if t.pos_ == "VERB"]   # keep the action words, in their dictionary form
adjectives = [t.lemma_ for t in report if t.pos_ == "ADJ"]   # keep the describing words, in their dictionary form

print("\n4) WHAT IS IT ABOUT? (nouns)")   # a heading for the topics
print("  ", nouns)   # print the naming words, which tell you what the report is about
print("\n5) WHAT HAPPENED? (verbs)")   # a heading for the events
print("  ", verbs)   # print the action words, which tell you what happened
print("\n6) WHAT DO THEY THINK? (adjectives)")   # a heading for the opinions
print("  ", adjectives)   # print the describing words, which carry most of the opinion

#  Read the noun list alone and you know the subject without the full text.
#  The verbs give you the events. The adjectives carry most of the opinion,
#  which pairs neatly with the sentiment scoring in file 12 — extract the
#  adjectives first and you can see WHAT the customer is describing, not just
#  how they feel overall.


# ============================================================================
#  KEY TAKEAWAY
#     Tagging labels every word's job, in context, so the same spelling can be
#     a noun in one sentence and a verb in the next.
#     THE PRACTICAL USE: nouns for topics, verbs for events, adjectives for
#     opinions. THE RISK: one wrong tag feeds a wrong lemma into every step
#     downstream, and nothing will warn you.
# ============================================================================

# -> NLTK and spaCy agree on the simple tags; spaCy adds tense and number
# -> "bank", "book" and "charge" each change job with the sentence around them
# -> nouns give topics, verbs give events, adjectives give opinions
# -> this is what supplies the word's job to lemmatization in file 03
