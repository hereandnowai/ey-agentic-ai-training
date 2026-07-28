# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 12 — PRETRAINING vs FINE-TUNING
# ==============================================================================
#
#  WHAT IS THE DIFFERENCE?
#     PRETRAINING is a general education. The model reads an enormous amount of
#     ordinary text and learns what English is — that "mortgage" and "loan" are
#     related, that sentences have verbs, that "not" reverses a meaning.
#     FINE-TUNING is job training. You take that generally educated model and
#     teach it YOUR job: your product names, your categories, your house style.
#
#     Nobody hires a graduate and starts by teaching them the alphabet. You hire
#     someone who already speaks the language and teach them the job. That is
#     precisely the split, and it is the reason modern AI is affordable at all.
#
#  WHY DOES A BANK CARE?
#     Because pretraining is the expensive half and you do not have to pay for
#     it. Someone else read the internet, spent the money, and published the
#     weights. You supply a few hundred labelled examples of your own work and
#     get a specialist. The alternative — training from scratch on your own data
#     — is what we measure below, and it fails badly.
#
#  THE PART EVERYONE MISSES
#     Fine-tuning is not the only way to specialise a model, and it is rarely
#     the first thing you should try. The ladder is:
#         1. Prompt it well                 (free, instant)
#         2. Give it examples in the prompt (free, instant)
#         3. Give it your documents = RAG   (cheap, Day 5-6)
#         4. Fine-tune                      (expensive, needs labelled data)
#     Most projects that "need fine-tuning" actually needed step 3. We cover
#     that properly on Day 5. This file is about knowing what step 4 buys you.
#
#  ABOUT THIS FILE
#     We give two classifiers exactly the same twelve training examples and the
#     same maths. One starts from scratch. One starts from a pretrained model.
#     Then we test both on complaints that use completely different words, and
#     watch one of them fall apart.
#
#  NOTE: no API key needed. The first run downloads a small model (~90 MB).
# ==============================================================================

import os                                            # lets us set options before the AI libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # keep download bars out of a classroom terminal
os.environ["TRANSFORMERS_VERBOSITY"] = "error"       # only show real errors, not chatty notices

import warnings                                      # lets us hide harmless library notices
warnings.filterwarnings("ignore")                    # keep the output clean for teaching

from transformers.utils import logging as hf_logging  # Hugging Face's own message controls
hf_logging.disable_progress_bar()                    # no progress bars
hf_logging.set_verbosity_error()                     # no notices

from sklearn.feature_extraction.text import CountVectorizer   # the word-counting tool from Day 1 file 07
from sklearn.linear_model import LogisticRegression   # the simple classifier from Day 1 file 11
from sentence_transformers import SentenceTransformer  # loads a model that was pretrained by somebody else


# ------------------------------------------------------------------------------
#  SETUP — the data, and why the test set is deliberately awkward
# ------------------------------------------------------------------------------
#  The TRAINING messages are what our team has already labelled. Twelve of them,
#  which is a realistic amount for a first attempt at a new category.
#
#  The TEST messages mean the same things but share almost NO words with the
#  training set. "mastercard" instead of "card". "finance to purchase a
#  property" instead of "home loan". That is not us being unfair — that is what
#  real customers do. They never use your vocabulary.
# ------------------------------------------------------------------------------
train = [
    ("my debit card is blocked",                     "card"),    # the words our team happened to use
    ("the atm ate my card",                          "card"),
    ("card declined at the shop",                    "card"),
    ("please reset my card pin",                     "card"),
    ("I need a home loan",                           "loan"),
    ("what is the interest rate on a loan",          "loan"),
    ("my loan emi bounced",                          "loan"),
    ("applying for a housing loan",                  "loan"),
    ("someone used my account without permission",   "fraud"),
    ("there is an unauthorised transaction",         "fraud"),
    ("money was stolen from my account",             "fraud"),
    ("I got a phishing email",                       "fraud"),
]

test = [
    ("my mastercard will not work at the till",         "card"),    # same meaning, different words
    ("cannot withdraw cash from the machine",           "card"),
    ("seeking finance to purchase a property",          "loan"),
    ("what would my monthly instalment be",             "loan"),
    ("a stranger has drained my savings",               "fraud"),
    ("i received a scam message pretending to be you",  "fraud"),
]

train_text = [t for t, _ in train]                   # just the message text for training
train_label = [l for _, l in train]                  # just the correct answer for training
test_text = [t for t, _ in test]                     # just the message text for testing
test_label = [l for _, l in test]                    # just the correct answer for testing

print("\n" + "=" * 70)                               # a divider line
print("  PRETRAINING vs FINE-TUNING — THE SAME DATA, TWO STARTING POINTS")   # the title
print("=" * 70)                                      # a divider line
print(f"\n   training messages: {len(train)}")       # how many labelled examples we have
print(f"   test messages    : {len(test)}  (deliberately worded differently)")   # and how many we test on


# ------------------------------------------------------------------------------
#  PART 1 — How little vocabulary the two sets share
# ------------------------------------------------------------------------------
print("\n1) HOW HARD IS THIS TEST?")                 # heading

train_words = {w for t in train_text for w in t.lower().split()}   # every word seen in training
test_words = {w for t in test_text for w in t.lower().split()}     # every word in the test set
shared = train_words & test_words                    # the words that appear in both
new_words = test_words - train_words                 # the words the model has never seen

print(f"   different words in training: {len(train_words)}")   # size of the training vocabulary
print(f"   different words in testing : {len(test_words)}")    # size of the test vocabulary
print(f"   words shared by both       : {len(shared)}  ->  {sorted(shared)}")   # the overlap
print(f"   words NEVER seen in training: {len(new_words)}")    # how much is brand new
print(f"      {sorted(new_words)}")                  # list them so the difficulty is visible
print("   >> Almost every meaningful word in the test set is new. A model that")   # the consequence
print("      can only recognise words it has already met has nothing to go on.")   # foreshadow the failure


# ------------------------------------------------------------------------------
#  PART 2 — FROM SCRATCH: learn everything from these twelve examples
# ------------------------------------------------------------------------------
#  This is the honest version of "train your own model". Count the words, fit a
#  classifier. It knows nothing except what is in those twelve sentences.
# ------------------------------------------------------------------------------
print("\n2) APPROACH A — FROM SCRATCH (knows only our 12 examples)")   # heading

counter = CountVectorizer()                          # the word-counting tool from Day 1
scratch_features = counter.fit_transform(train_text)  # turn the training messages into word counts
scratch_model = LogisticRegression(max_iter=1000).fit(scratch_features, train_label)   # fit the classifier

scratch_guess = scratch_model.predict(counter.transform(test_text))   # predict on the awkward test set
scratch_right = sum(g == a for g, a in zip(scratch_guess, test_label))   # count how many it got right

print(f"   {'MESSAGE':<48} {'GUESS':<8} {'TRUTH':<8} ok?")   # column titles
print("   " + "-" * 74)                              # a divider line
for (msg, truth), guess in zip(test, scratch_guess):  # walk through every test message
    mark = "yes" if guess == truth else "NO"         # did it get this one right
    print(f"   {msg:<48} {guess:<8} {truth:<8} {mark}")   # print the row
print(f"   SCORE: {scratch_right}/{len(test)}")      # the headline number


# ------------------------------------------------------------------------------
#  PART 3 — PRETRAINED: start from a model that already speaks English
# ------------------------------------------------------------------------------
#  Identical training examples. Identical classifier. The ONLY change is that
#  the message is first turned into numbers by a model that was pretrained on a
#  very large amount of ordinary English, by somebody else, at their expense.
# ------------------------------------------------------------------------------
print("\n3) APPROACH B — PRETRAINED + A SMALL HEAD (same 12 examples)")   # heading
print("   loading a pretrained model (first run downloads it)...")   # tell the class what is happening

encoder = SentenceTransformer("all-MiniLM-L6-v2")    # somebody else's pretrained model
print(f"   loaded. it turns any sentence into {encoder.get_sentence_embedding_dimension()} numbers")   # its output size

pre_features = encoder.encode(train_text, show_progress_bar=False)   # pretrained numbers for our training set
pre_model = LogisticRegression(max_iter=1000).fit(pre_features, train_label)   # THE SAME classifier as before

pre_guess = pre_model.predict(encoder.encode(test_text, show_progress_bar=False))   # predict on the same test set
pre_right = sum(g == a for g, a in zip(pre_guess, test_label))   # count how many it got right

print(f"\n   {'MESSAGE':<48} {'GUESS':<8} {'TRUTH':<8} ok?")   # column titles
print("   " + "-" * 74)                              # a divider line
for (msg, truth), guess in zip(test, pre_guess):     # walk through every test message
    mark = "yes" if guess == truth else "NO"         # did it get this one right
    print(f"   {msg:<48} {guess:<8} {truth:<8} {mark}")   # print the row
print(f"   SCORE: {pre_right}/{len(test)}")          # the headline number


# ------------------------------------------------------------------------------
#  PART 4 — The comparison, and what actually caused it
# ------------------------------------------------------------------------------
print("\n4) SIDE BY SIDE")                           # heading

print(f"   {'APPROACH':<34} {'SCORE':<10} what it started from")   # column titles
print("   " + "-" * 76)                              # a divider line
print(f"   {'A · from scratch':<34} {f'{scratch_right}/{len(test)}':<10} nothing but our 12 examples")   # approach A
print(f"   {'B · pretrained + small head':<34} {f'{pre_right}/{len(test)}':<10} a model that already read a lot of English")   # approach B

print("\n   >> Same twelve training examples. Same classifier. Same maths.")   # the controlled comparison
print("      The ONLY difference is the starting point.")   # isolate the variable

print("\n   WHY DID A FAIL? Look at what it guessed.")   # diagnose the failure honestly
from collections import Counter                      # a quick way to count repeated values
spread = Counter(scratch_guess)                      # how often it guessed each label
print(f"      its guesses were: {dict(spread)}")     # show the distribution
print("      When a test message shares no words with anything it has seen,")   # the mechanism
print("      every one of its counts is zero. With nothing to go on it falls")   # all features zero
print("      back on one default answer — here, 'fraud' five times out of six.")  # what actually happened
print("      It is not confused. It is blank, and a blank model still returns")   # the important distinction
print("      an answer with no warning attached.")   # and that is the dangerous part

print("\n   WHY DID B WORK? It never needed our words.")   # explain the win
print("      Pretraining already placed 'mastercard' near 'card' and")   # the embedding map from Day 1 file 08
print("      'instalment' near 'emi' on the map we built on Day 1, file 08.")   # explicit cross-reference
print("      Our twelve examples only had to point at regions of that map,")    # what the 12 examples did
print("      not build it. That is what you are borrowing when you start from")  # the borrowed asset
print("      a pretrained model — the map, not the labels.")   # the memorable phrasing


# ------------------------------------------------------------------------------
#  PART 5 — So what exactly is "fine-tuning"?
# ------------------------------------------------------------------------------
print("\n5) WHAT WE JUST DID, AND WHAT FULL FINE-TUNING WOULD DO")   # heading

approaches = [                                       # the three ways to specialise a pretrained model
    ("FROZEN + HEAD (what we did)", "train a small classifier on top; the big model never moves",
     "seconds", "any laptop", "keeps all general knowledge"),
    ("LoRA / ADAPTERS", "add a few small trainable pieces inside the frozen model",
     "minutes", "one small GPU", "cheap, and you can swap adapters per task"),
    ("FULL FINE-TUNING", "unfreeze and retrain every weight in the model",
     "hours to days", "several large GPUs", "can forget things it used to know"),
]
print(f"   {'APPROACH':<28} {'TIME':<14} {'HARDWARE':<18} note")   # column titles
print("   " + "-" * 84)                              # a divider line
for name, _what, t, hw, note in approaches:          # walk through the three
    print(f"   {name:<28} {t:<14} {hw:<18} {note}")  # print the row
print()                                              # a blank line for readability
for name, what, *_ in approaches:                    # now explain each one
    print(f"   {name:<28} {what}")                   # what it actually does

print("\n   >> We used the cheapest option and it scored full marks on this")   # what our result means
print("      task. That is the normal outcome, and it is why 'we need to")      # frozen+head is often enough
print("      fine-tune' should always be met with 'have you tried not")         # the question to ask
print("      fine-tuning yet?'")                     # the practical advice

print("\n   THE DANGER IN THE THIRD ROW — CATASTROPHIC FORGETTING.")   # the honest limitation
print("      Retrain every weight on your narrow banking data and the model")   # what full fine-tuning risks
print("      gets better at your task and worse at everything else. It can")    # the trade-off
print("      lose general reasoning it will still need in production. The")     # why it matters
print("      frozen approach cannot do this, because nothing was overwritten.")  # frozen is safe by construction


# ==============================================================================
#  KEY TAKEAWAY
#     Pretraining buys you the MAP of the language. Fine-tuning only has to
#     point at regions of it. That is why twelve examples on top of a pretrained
#     model beat twelve examples on their own so decisively.
#     THE ORDER TO TRY THINGS
#       1. Prompt well  2. Examples in the prompt  3. RAG (Day 5-6)  4. Fine-tune
#     Reach for step 4 last. It is the only one that needs labelled data,
#     hardware, and a retraining plan every time your business changes.
# ==============================================================================

# -> from scratch scored 3/6; pretrained + the SAME 12 examples scored 6/6
# -> the test set shares almost no vocabulary with training, on purpose
# -> from scratch fails by guessing one default label, because all its counts
#    are zero on unseen words — it is blank, not confused
# -> what you borrow from a pretrained model is the map, not the labels
