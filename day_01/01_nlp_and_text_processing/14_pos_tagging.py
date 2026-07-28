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

for data in ["punkt_tab", "averaged_perceptron_tagger_eng"]:
    nltk.download(data, quiet=True)       # rules and the trained tagger

nlp = spacy.load("en_core_web_sm")        # spaCy's small English model

TEXT = "The senior manager quickly approved three large housing loans."


# ----------------------------------------------------------------------------
#  PART 1 — Tagging, with NLTK and with spaCy
# ----------------------------------------------------------------------------
print("\n1) NLTK")
print(f"   {'WORD':<12}{'TAG':<7}MEANING")
for word, tag in pos_tag(word_tokenize(TEXT)):
    print(f"   {word:<12}{tag:<7}{explain(tag) or 'punctuation'}")

doc = nlp(TEXT)
print("\n2) spaCy — simple and detailed tags")
print(f"   {'WORD':<12}{'SIMPLE':<8}{'DETAIL':<7}MEANING")
for t in doc:
    print(f"   {t.text:<12}{t.pos_:<8}{t.tag_:<7}{explain(t.tag_) or '-'}")

#  The SIMPLE column is readable at a glance: NOUN, VERB, ADJ. The DETAILED
#  column adds precision — NNS means a PLURAL noun, VBD a PAST TENSE verb.


# ----------------------------------------------------------------------------
#  PART 2 — The same word doing different jobs
# ----------------------------------------------------------------------------
print("\n3) SAME WORD, DIFFERENT JOB")
for word, sent_a, sent_b in [
        ("bank", "The bank approved my loan", "Please bank the cheque today"),
        ("book", "I need to book a meeting", "Please read this book"),
        ("charge", "They will charge a fee", "The charge was reversed")]:
    job_a = next(t.pos_ for t in nlp(sent_a) if t.text.lower() == word)
    job_b = next(t.pos_ for t in nlp(sent_b) if t.text.lower() == word)
    print(f"   '{word}' is a {job_a} in \"{sent_a}\"")
    print(f"   '{word}' is a {job_b} in \"{sent_b}\"")

#  Same spelling, different jobs, correctly identified each time. A simple
#  word list could never do this — only context decides, and only a model
#  trained on real sentences can read context.


# ----------------------------------------------------------------------------
#  PART 3 — Three practical extractions from one document
# ----------------------------------------------------------------------------
REPORT = ("The bank reported strong growth in mortgage lending during the "
          "quarter. Customers increased their deposits, while the fraud team "
          "investigated several suspicious transactions across branches.")

report = nlp(REPORT)
nouns = [t.lemma_ for t in report if t.pos_ in ("NOUN", "PROPN")]
verbs = [t.lemma_ for t in report if t.pos_ == "VERB"]
adjectives = [t.lemma_ for t in report if t.pos_ == "ADJ"]

print("\n4) WHAT IS IT ABOUT? (nouns)")
print("  ", nouns)
print("\n5) WHAT HAPPENED? (verbs)")
print("  ", verbs)
print("\n6) WHAT DO THEY THINK? (adjectives)")
print("  ", adjectives)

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
