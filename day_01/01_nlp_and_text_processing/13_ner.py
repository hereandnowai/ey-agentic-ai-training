# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 13 — NAMED ENTITY RECOGNITION (NER)
# ==============================================================================
#
#  WHAT IS A "NAMED ENTITY"?
#     A named entity is a real thing in the world that has a NAME:
#       a person      (Priya Sharma)
#       a company     (HDFC Bank)
#       a place       (Mumbai)
#       a date        (12th June 2026)
#       an amount     (Rs.45,00,000)
#     They are the specific, factual details in a sentence — as opposed to the
#     ordinary words holding it together.
#
#  WHAT IS NER?
#     Named Entity Recognition is the job of finding those things automatically
#     AND labelling what each one is. Not just "Mumbai is a word" but "Mumbai is
#     a PLACE". It is the difference between reading text and extracting FACTS.
#
#  WHY IS THIS SO USEFUL IN BANKING?
#     Most valuable bank information sits in unstructured text — loan agreements,
#     KYC documents, emails, news articles. NER turns that text into rows of data
#     you can put in a database.
#       - Pull the borrower, amount and date out of 10,000 loan agreements
#       - Spot every company mentioned in today's financial news
#       - Find and redact personal details before sharing data (privacy)
#       - Screen customer names against sanctions lists
#
#  HOW DOES IT KNOW?
#     A model was trained on a large amount of text where humans had already
#     marked the entities. It learned the patterns: capitalisation, surrounding
#     words, sentence position. It is genuinely predicting, not looking up a list
#     — which is why it can recognise a company name it has never seen before,
#     and also why it sometimes gets things wrong.
#
#  ABOUT THIS FILE
#     We extract entities from a financial news sentence, learn what the labels
#     mean, process a loan document into a structured record, build a simple
#     privacy redaction tool, and finish by looking honestly at where NER fails.
# ==============================================================================

import spacy                                         # the library that finds named entities
from spacy import explain                            # turns short entity codes into plain English

nlp = spacy.load("en_core_web_sm")                   # load spaCy's small English model
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — Finding entities in a financial news sentence
# ------------------------------------------------------------------------------
news = ("HDFC Bank approved a loan of Rs.45,00,000 to Priya Sharma in Mumbai "   # a realistic news sentence
        "on 12th June 2026, according to Reuters.")                              # split across two lines for readability

print("\n1) FINDING THE FACTS IN A SENTENCE")        # heading
print("   the sentence:", news)                      # show what we are analysing

doc = nlp(news)                                      # run it through spaCy; entities are now marked

print(f"\n   {'WHAT IT FOUND':<22}{'LABEL':<12}{'WHAT THAT LABEL MEANS'}")   # column titles
print("   " + "-" * 68)                              # a divider line
for ent in doc.ents:                                 # go through every entity spaCy found
    meaning = explain(ent.label_) or ent.label_      # turn the short code into readable English
    print(f"   {ent.text:<22}{ent.label_:<12}{meaning}")   # print the text, its label, and what the label means

print("\n   >> The sentence has been turned into a list of FACTS.")   # the key result
print("   >> Notice it knew 'HDFC Bank' is one entity, not two words.")   # multi-word entities
print("   >> It also knew 'Priya Sharma' is a person and 'Mumbai' is a place,")   # different types
print("      purely from the patterns it learned during training.")   # how it managed that


# ------------------------------------------------------------------------------
#  PART 2 — The labels worth knowing
# ------------------------------------------------------------------------------
print("\n2) THE MOST USEFUL ENTITY LABELS")          # heading

useful_labels = [                                    # the labels you will actually use in banking work
    ("PERSON", "people's names"),
    ("ORG", "companies, agencies, institutions"),
    ("GPE", "countries, cities, states"),
    ("MONEY", "amounts of money"),
    ("DATE", "dates and periods"),
    ("PERCENT", "percentages"),
    ("CARDINAL", "plain numbers"),
    ("LOC", "non-political locations, like rivers or regions"),
]

for label, description in useful_labels:             # go through each one
    print(f"   {label:<10} {description}")           # print the code and what it covers

print("\n   TIP: GPE is the odd one. It stands for 'Geo-Political Entity',")   # the confusing label explained
print("   which simply means a place with a government — a city or country.")   # in plain terms


# ------------------------------------------------------------------------------
#  PART 3 — Turning a loan document into a database record
# ------------------------------------------------------------------------------
print("\n3) EXTRACTING A STRUCTURED RECORD FROM A DOCUMENT")   # heading

document = (                                         # a paragraph in the style of a real loan agreement
    "This agreement is made between ICICI Bank and Rajesh Kumar, residing in Pune. "
    "The bank sanctions a housing loan of Rs.85,00,000 at an interest rate of 8.5 percent "
    "for a term of 20 years, effective from 1st August 2026."
)

print("   the document:")                            # heading
print("     ", document)                             # show the text we are processing

with observe("extract entities from agreement", characters=len(document)) as step:   # record this step
    doc2 = nlp(document)                             # run it through spaCy
    step.result(entities=[(e.text, e.label_) for e in doc2.ents])   # record every fact found

record = {}                                          # an empty record we will fill with the facts we find
for ent in doc2.ents:                                # go through every entity found
    record.setdefault(ent.label_, []).append(ent.text)   # group the entities by their label

print("\n   the structured record it produced:")     # heading
for label, values in record.items():                 # go through each group of facts
    print(f"      {label:<10} {values}")             # print the label and everything found under it

print("\n   >> A paragraph of prose has become structured data.")   # the transformation
print("   >> Run this over 10,000 agreements and you have a database")   # the scale argument
print("      that would otherwise take a team of people weeks to build.")   # the business value


# ------------------------------------------------------------------------------
#  PART 4 — A privacy tool: hiding personal details automatically
# ------------------------------------------------------------------------------
#  Before sharing real customer data with a supplier, a testing team, or an
#  outside AI service, you must remove the personal details. NER can do this
#  automatically. This is a genuine, everyday use in regulated industries.
# ------------------------------------------------------------------------------
print("\n4) AUTOMATIC PRIVACY REDACTION")            # heading

sensitive = ("Please contact Anita Desai at the Chennai branch regarding "   # text containing personal details
             "her overdue payment of Rs.12,500 due on 5th July 2026.")       # more details to hide

print("   the original text:")                       # heading
print("     ", sensitive)                            # show it before redaction

doc3 = nlp(sensitive)                                # find the entities
hide_these = {"PERSON", "GPE", "MONEY", "DATE"}      # the kinds of detail we consider sensitive

redacted = sensitive                                 # start with a copy of the original text
for ent in reversed(doc3.ents):                      # work through entities BACK to front
    if ent.label_ in hide_these:                     # if this entity is one we want to hide
        redacted = redacted[:ent.start_char] + f"[{ent.label_}]" + redacted[ent.end_char:]   # swap it for its label
# We go backwards so that replacing text does not shift the positions of the
# entities we have not handled yet. Going forwards would corrupt the result.

print("\n   the redacted version:")                  # heading
print("     ", redacted)                             # show it after redaction

#  Now let us check our own work honestly, instead of assuming it worked.
found_labels = {ent.label_ for ent in doc3.ents}     # the kinds of entity spaCy actually detected
print("\n   CHECKING OUR OWN WORK:")                 # heading
for label in sorted(hide_these):                     # go through everything we WANTED to hide
    status = "hidden" if label in found_labels else "NOT FOUND — still exposed!"   # did we manage it?
    print(f"      {label:<8} {status}")              # report honestly on each one

print("\n   >> LOOK CAREFULLY AT THE REDACTED TEXT ABOVE.")   # draw attention to the failure
print("   >> 'Chennai' is still there. 'Rs.12,500' is still there.")   # name exactly what leaked
print("      We ASKED for GPE and MONEY to be hidden, but the model never")   # what we asked for
print("      spotted them, so nothing was hidden. A silent, invisible failure.")   # why it is dangerous
print("\n   >> THIS IS THE MOST IMPORTANT LESSON ON THE PAGE. The code ran")   # the meta-lesson
print("      without a single error and produced text that LOOKS redacted.")   # the false reassurance
print("      A quick glance would have shipped customer data to an outsider.")   # the real-world consequence
print("   >> Never trust NER blindly for compliance. Use it as a first pass,")   # the safe usage rule
print("      combined with pattern rules for amounts, and always human review.")   # what to add alongside it


# ------------------------------------------------------------------------------
#  PART 5 — Where NER gets it wrong
# ------------------------------------------------------------------------------
print("\n5) THE LIMITS — NER IS A PREDICTION, NOT A LOOKUP")   # heading

tricky = [                                           # sentences designed to be difficult
    "Apple reported strong quarterly results",
    "I ate an apple during the meeting",
    "Mr Patel visited the Kotak branch in Jaipur last Tuesday",
    "The customer paid 5 lakh rupees toward the loan",
]

for text in tricky:                                  # go through each tricky sentence
    d = nlp(text)                                    # analyse it
    found = [(e.text, e.label_) for e in d.ents]     # collect what it found
    print(f"\n   \"{text}\"")                         # show the sentence
    print(f"      found: {found if found else 'nothing'}")   # show the entities, or say nothing was found

print("\n   >> 'Apple' is correctly read differently in the first two sentences,")   # a genuine success
print("      because the model uses the surrounding words as context.")              # how it manages that
print("   >> But Indian formats like 'lakh' are often missed, because the model")     # a genuine failure
print("      was trained mostly on American and European text.")                     # the honest reason
print("   >> LESSON: always test NER on YOUR OWN documents before trusting it.")     # the practical advice
print("      For specialist domains you can train a custom model on your data.")      # the available fix


# ==============================================================================
#  KEY TAKEAWAY
#     NER finds the real-world things in text and labels what they are.
#     It turns unstructured prose into structured, queryable facts.
#     COMMON BANKING USES
#       document data extraction, KYC processing, privacy redaction,
#       sanctions screening, and monitoring news for company mentions
#     IT IS A PREDICTION, SO IT MAKES MISTAKES
#       test it on your own documents; never rely on it alone for compliance
#     WHERE THIS GOES NEXT
#       On Day 5 and 6 we attach entities to document chunks as METADATA, which
#       lets a RAG system filter by things like customer name or date before it
#       searches. That filtering step is what makes retrieval accurate at scale.
# ==============================================================================

# -> a news sentence is broken into people, organisations, places and dates
# -> a loan agreement paragraph becomes a structured record
# -> the redaction demo LEAKS "Chennai" and "Rs.12,500" on purpose, proving that
#    a clean-looking output can still be a silent compliance failure
# -> "Apple" the company and "apple" the fruit are correctly told apart
# -> Indian number formats like "5 lakh" are shown being missed, honestly
