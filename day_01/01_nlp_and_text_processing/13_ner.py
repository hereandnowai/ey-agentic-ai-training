# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 13 — NAMED ENTITY RECOGNITION (NER)
# ============================================================================
#
#  WHAT IS IT?
#     Finding the FACTS inside a sentence and labelling them: which words are
#     a person, a company, a place, an amount, a date. Prose goes in, database
#     rows come out.
#
#  WHY DOES A BANK CARE?
#     Ten thousand loan agreements become a table nobody had to read. And the
#     same technique is used for privacy redaction before documents leave the
#     building — which is where this file gets uncomfortable.
#
#  THE LESSON THAT MATTERS MOST
#     Part 4. Our redaction code runs without a single error and produces text
#     that LOOKS redacted while still containing the customer's city and the
#     amount they owe. NER is a PREDICTION, not a lookup, and when it misses
#     something it does so silently.
#
#  ABOUT THIS FILE
#     Finding entities, the labels worth knowing, extracting a structured
#     record, the redaction failure, and where NER gets things wrong.
# ============================================================================

import spacy                               # the library that finds entities
from spacy.glossary import explain         # turns entity codes into English

nlp = spacy.load("en_core_web_sm")         # spaCy's small English model


# ----------------------------------------------------------------------------
#  PART 1 — Finding the facts in a sentence
# ----------------------------------------------------------------------------
NEWS = ("HDFC Bank approved a loan of Rs.45,00,000 to Priya Sharma in Mumbai "
        "on 12th June 2026, according to Reuters.")

print("\n1) THE FACTS IN A SENTENCE")
print("  ", NEWS)
print(f"\n   {'FOUND':<20}{'LABEL':<10}MEANING")
for ent in nlp(NEWS).ents:
    print(f"   {ent.text:<20}{ent.label_:<10}{explain(ent.label_) or ''}")

#  The sentence is now a list of FACTS. Note it knew "HDFC Bank" is ONE entity
#  rather than two words, and that "Priya Sharma" is a person while "Mumbai"
#  is a place — purely from patterns learned during training.
#
#  THE LABELS WORTH KNOWING
#    PERSON  people      ORG   companies    GPE   cities, countries
#    MONEY   amounts     DATE  dates        PERCENT  percentages
#  GPE is the odd one: "Geo-Political Entity", meaning a place with a
#  government. It is the label people most often fail to look for.


# ----------------------------------------------------------------------------
#  PART 2 — Turning a document into a structured record
# ----------------------------------------------------------------------------
AGREEMENT = (
    "This agreement is made between ICICI Bank and Rajesh Kumar, residing in "
    "Pune. The bank sanctions a housing loan of Rs.85,00,000 at an interest "
    "rate of 8.5 percent for 20 years, effective from 1st August 2026."
)

record = {}
for ent in nlp(AGREEMENT).ents:            # group every entity by its label
    record.setdefault(ent.label_, []).append(ent.text)

print("\n2) A STRUCTURED RECORD")
for label, values in record.items():
    print(f"   {label:<10}{values}")

#  A paragraph of prose has become structured data. Run this over 10,000
#  agreements and you have a database that would take a team weeks to build.


# ----------------------------------------------------------------------------
#  PART 3 — AUTOMATIC REDACTION, AND ITS SILENT FAILURE
# ----------------------------------------------------------------------------
SENSITIVE = ("Please contact Anita Desai at the Chennai branch regarding "
             "her overdue payment of Rs.12,500 due on 5th July 2026.")
HIDE = {"PERSON", "GPE", "MONEY", "DATE"}   # what we consider sensitive

doc = nlp(SENSITIVE)
redacted = SENSITIVE
#  Work BACKWARDS: replacing text shifts the positions of everything after it,
#  so going forwards would corrupt the entities we have not handled yet.
for ent in reversed(doc.ents):
    if ent.label_ in HIDE:
        redacted = (redacted[:ent.start_char] + f"[{ent.label_}]"
                    + redacted[ent.end_char:])

print("\n3) REDACTION")
print("   before:", SENSITIVE)
print("   after :", redacted)

found = {ent.label_ for ent in doc.ents}
print("\n   CHECKING OUR OWN WORK:")
for label in sorted(HIDE):
    print(f"      {label:<8}"
          f"{'hidden' if label in found else 'NOT FOUND — still exposed!'}")

#  LOOK CAREFULLY AT THE REDACTED TEXT. "Chennai" is still there. "Rs.12,500"
#  is still there. We ASKED for GPE and MONEY to be hidden, but the model
#  never spotted them, so nothing was hidden.
#
#  THIS IS THE MOST IMPORTANT LESSON ON THE PAGE. The code ran without a
#  single error and produced text that LOOKS redacted — it has square brackets
#  in it, it passes a glance. A named branch plus an exact overdue amount is
#  often enough to identify one customer, and this document was about to be
#  sent to an outside supplier.
#
#  Never trust NER blindly for compliance. Use it as a first pass, combine it
#  with pattern rules for amounts, and always keep a human review step.


# ----------------------------------------------------------------------------
#  PART 4 — Where NER gets it wrong
# ----------------------------------------------------------------------------
print("\n4) NER IS A PREDICTION, NOT A LOOKUP")
for text in ["Apple reported strong quarterly results",
             "I ate an apple during the meeting",
             "Mr Patel visited the Kotak branch in Jaipur last Tuesday",
             "The customer paid 5 lakh rupees toward the loan"]:
    ents = [(e.text, e.label_) for e in nlp(text).ents]
    print(f"   \"{text[:52]}\"")
    print(f"      {ents or 'nothing found'}")

#  The same word "apple" is a company in one sentence and a fruit in the
#  other, and context is the only thing that decides. Indian formats like
#  "5 lakh rupees" are often missed entirely, because the model was trained
#  mostly on Western text. If your documents use local conventions, TEST
#  before you trust.


# ============================================================================
#  KEY TAKEAWAY
#     NER turns prose into database rows, which is genuinely transformative
#     at scale. But it predicts rather than looks up, so it misses things —
#     and it misses them SILENTLY, with no error and no warning.
#     For anything compliance-related: first pass only, plus pattern rules,
#     plus a human. Never on its own.
# ============================================================================

# -> a sentence becomes a labelled list of facts, multi-word names included
# -> a loan agreement becomes a structured record with no rules written
# -> the redaction LOOKS successful but leaked Chennai and Rs.12,500
# -> "apple" is a company or a fruit depending only on context
