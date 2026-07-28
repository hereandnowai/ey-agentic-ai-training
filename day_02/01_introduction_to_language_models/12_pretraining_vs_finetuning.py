# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 12 — PRETRAINING vs FINE-TUNING
# ============================================================================
#
#  THE DIFFERENCE
#     PRETRAINING is a general education. The model reads an enormous amount
#     of ordinary text and learns what English IS — that "mortgage" and "loan"
#     are related, that "not" reverses a meaning.
#     FINE-TUNING is job training. You take that educated model and teach it
#     YOUR job: your product names, your categories, your house style.
#     Nobody hires a graduate and starts by teaching them the alphabet. You
#     hire someone who already speaks the language and teach them the job.
#
#  WHY A BANK CARES
#     Pretraining is the expensive half and you do not have to pay for it.
#     Someone else read the internet and published the weights. You supply a
#     few hundred labelled examples and get a specialist.
#
#  THE PART EVERYONE MISSES
#     Fine-tuning is rarely the first thing to try. The ladder is:
#       1. prompt it well                  free, instant
#       2. give examples in the prompt     free, instant
#       3. give it your documents = RAG    cheap, Days 5-6
#       4. fine-tune                       expensive, needs labelled data
#     Most projects that "need fine-tuning" actually needed step 3.
#
#  ABOUT THIS FILE
#     Two classifiers, the SAME twelve examples, the SAME maths. One starts
#     from scratch, one from a pretrained model. Then we test both on
#     complaints worded completely differently, and watch one fall apart.
#
#  DATA: from lesson_data.py in this folder.
# ============================================================================

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import warnings
warnings.filterwarnings("ignore")

from transformers.utils import logging as hf_logging
hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

from collections import Counter
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from lesson_data import FINETUNE_TEST, FINETUNE_TRAIN, SPECIALISATION

train_x = [t for t, _ in FINETUNE_TRAIN]
train_y = [l for _, l in FINETUNE_TRAIN]
test_x = [t for t, _ in FINETUNE_TEST]
test_y = [l for _, l in FINETUNE_TEST]


# ----------------------------------------------------------------------------
#  PART 1 — How hard is this test?
# ----------------------------------------------------------------------------
train_words = {w for t in train_x for w in t.lower().split()}
test_words = {w for t in test_x for w in t.lower().split()}
shared = train_words & test_words

print("\n1) HOW HARD IS THIS TEST?")
print(f"   {len(train_x)} training examples, {len(test_x)} test messages")
print(f"   words shared by both: {len(shared)} -> {sorted(shared)}")
print(f"   words never seen in training: {len(test_words - train_words)}")

#  Almost every MEANINGFUL word in the test set is new. That is not us being
#  unfair — it is what real customers do. They never use your vocabulary.
#  A model that can only recognise words it has already met has nothing to go
#  on here.


# ----------------------------------------------------------------------------
#  PART 2 — Approach A: from scratch
# ----------------------------------------------------------------------------
counter = CountVectorizer()                # word counting, from Day 1
scratch = LogisticRegression(max_iter=1000).fit(
    counter.fit_transform(train_x), train_y)
scratch_guess = scratch.predict(counter.transform(test_x))
scratch_right = sum(g == a for g, a in zip(scratch_guess, test_y))

print("\n2) FROM SCRATCH (knows only our 12 examples)")
print(f"   {'MESSAGE':<46}{'GUESS':<8}{'TRUTH':<8}OK?")
for (msg, truth), guess in zip(FINETUNE_TEST, scratch_guess):
    print(f"   {msg:<46}{guess:<8}{truth:<8}"
          f"{'yes' if guess == truth else 'NO'}")
print(f"   SCORE: {scratch_right}/{len(test_x)}")


# ----------------------------------------------------------------------------
#  PART 3 — Approach B: start from a pretrained model
# ----------------------------------------------------------------------------
#  IDENTICAL examples. IDENTICAL classifier. The ONLY change is that the text
#  is first turned into numbers by a model somebody else pretrained on a very
#  large amount of English, at their expense.
print("\n3) PRETRAINED + A SMALL HEAD (first run downloads ~90 MB)")
encoder = SentenceTransformer("all-MiniLM-L6-v2")
pretrained = LogisticRegression(max_iter=1000).fit(
    encoder.encode(train_x, show_progress_bar=False), train_y)
pre_guess = pretrained.predict(encoder.encode(test_x, show_progress_bar=False))
pre_right = sum(g == a for g, a in zip(pre_guess, test_y))

print(f"   {'MESSAGE':<46}{'GUESS':<8}{'TRUTH':<8}OK?")
for (msg, truth), guess in zip(FINETUNE_TEST, pre_guess):
    print(f"   {msg:<46}{guess:<8}{truth:<8}"
          f"{'yes' if guess == truth else 'NO'}")
print(f"   SCORE: {pre_right}/{len(test_x)}")


# ----------------------------------------------------------------------------
#  PART 4 — What actually caused the difference
# ----------------------------------------------------------------------------
print("\n4) SIDE BY SIDE")
print(f"   from scratch            : {scratch_right}/{len(test_x)}")
print(f"   pretrained + small head : {pre_right}/{len(test_x)}")
print(f"   what scratch guessed    : {dict(Counter(scratch_guess))}")

#  Same twelve examples, same classifier, same maths. The ONLY difference is
#  the starting point.
#
#  WHY A FAILED. When a test message shares no words with anything it has
#  seen, every one of its counts is zero. With nothing to go on it falls back
#  on one default label. It is not confused — it is BLANK, and a blank model
#  still returns an answer with no warning attached.
#
#  WHY B WORKED. It never needed our words. Pretraining had already placed
#  "mastercard" near "card" and "instalment" near "emi" on the map we built
#  on Day 1, file 08. Our twelve examples only had to POINT AT regions of
#  that map, not build it.
#  That is what you borrow from a pretrained model: the map, not the labels.


# ----------------------------------------------------------------------------
#  PART 5 — So what exactly is "fine-tuning"?
# ----------------------------------------------------------------------------
print("\n5) THREE WAYS TO SPECIALISE, CHEAPEST FIRST")
print(f"   {'APPROACH':<18}{'TIME':<15}{'HARDWARE':<20}NOTE")
for name, _what, when, hw, note in SPECIALISATION:
    print(f"   {name:<18}{when:<15}{hw:<20}{note}")
print()
for name, what, *_ in SPECIALISATION:
    print(f"   {name:<18}{what}")

#  We used the CHEAPEST option and it scored full marks. That is the normal
#  outcome, and it is why "we need to fine-tune" should always be met with
#  "have you tried not fine-tuning yet?"
#
#  THE DANGER IN THE THIRD ROW — CATASTROPHIC FORGETTING. Retrain every weight
#  on narrow banking data and the model gets better at your task and worse at
#  everything else. It can lose general reasoning it will still need in
#  production. The frozen approach cannot do this, because nothing was
#  overwritten.


# ============================================================================
#  KEY TAKEAWAY
#     Pretraining buys you the MAP of the language. Fine-tuning only has to
#     point at regions of it — which is why twelve examples on top of a
#     pretrained model beat twelve examples on their own so decisively.
#     THE ORDER TO TRY THINGS: prompt, examples, RAG, then fine-tune.
#     Reach for the last one last. It is the only one needing labelled data,
#     hardware, and a retraining plan every time the business changes.
# ============================================================================

# -> the test set shares almost no vocabulary with training, on purpose
# -> from scratch scored 3/6; pretrained with the SAME 12 examples scored 6/6
# -> from scratch fails by defaulting to one label — blank, not confused
# -> what you borrow from a pretrained model is the map, not the labels
