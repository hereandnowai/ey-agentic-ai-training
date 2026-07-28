# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 02 — A NEURAL NETWORK FOR TEXT
# ============================================================================
#
#  WHAT WE ARE DOING
#     File 01 built ONE neuron that read one number. Here we stack many
#     neurons and feed them real customer complaints, to route each one to
#     the loan, card or fraud team.
#
#  WHY DOES A BANK CARE?
#     This is the same job Day 1 file 11 did with scikit-learn. Doing it again
#     with a neural network lets us compare them honestly — and the answer is
#     not the one people expect.
#
#  THE TWO THINGS TO WATCH FOR
#     OVERFITTING  the model scores far better on messages it has already seen
#                  than on new ones. It memorised instead of learning.
#     THE HONEST COMPARISON  a neural network with thousands of numbers does
#                  not automatically beat a simple model with a few hundred.
#
#  ABOUT THIS FILE
#     Load 150 real-looking complaints, turn them into numbers, build and
#     train a network, measure the training/test gap, then race it against
#     Day 1's scikit-learn model.
#
#  THE DATA lives in lesson_data.py in this folder, so we can use 150 varied
#  messages without spending the lesson typing them out. Open that file later.
# ============================================================================

import os   # lets us set options before TensorFlow starts up
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TensorFlow's start-up noise
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # switch off one more start-up notice

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")   # keep the classroom output clean

import absl.logging   # the logger TensorFlow uses underneath
absl.logging.set_verbosity(absl.logging.ERROR)   # tell that logger to print only real errors

import numpy as np   # a library for working with grids of numbers
import tensorflow as tf   # the deep learning library
from scipy.sparse import csr_matrix   # the sparse type the counting tool hands back
from sklearn.feature_extraction.text import TfidfVectorizer   # the rarity-weighted counting tool from Day 1
from sklearn.linear_model import LogisticRegression   # the simple classifier from Day 1, for comparison
from sklearn.model_selection import train_test_split   # splits data into a learning half and a testing half
from sklearn.preprocessing import LabelEncoder   # turns team names like 'loan' into plain numbers

from lesson_data import COMPLAINTS        # 150 labelled banking messages

tf.get_logger().setLevel("ERROR")   # silence the last chatty logger
np.random.seed(42)   # fix the randomness so your numbers match these notes
tf.random.set_seed(42)   # fix TensorFlow's randomness too


# ----------------------------------------------------------------------------
#  PART 1 — The data, and turning it into numbers
# ----------------------------------------------------------------------------
messages = [m for m, _ in COMPLAINTS]      # just the text
labels = [t for _, t in COMPLAINTS]        # just the team it belongs to

vectorizer = TfidfVectorizer(stop_words="english")   # the tool from Day 1
X = csr_matrix(vectorizer.fit_transform(messages)).toarray()   # turn every message into a row of numbers of the same length
encoder = LabelEncoder()                   # turns loan/card/fraud into 0/1/2
y = encoder.fit_transform(labels)   # turn the team names into 0, 1 and 2
categories = np.asarray(encoder.classes_)   # keep the team names, in the order their numbers map to

print("\n1) THE DATA")   # a heading for the data part
print(f"   {len(messages)} messages across {len(categories)} teams")   # print how many messages and how many teams we have
print(f"   each becomes {X.shape[1]} numbers (one per vocabulary word)")   # print how many numbers describe each message
print(f"   the full grid is {X.shape[0]} rows x {X.shape[1]} columns")   # print the shape of the whole grid

#  Every row is the same length, which is what a network needs.
#  Word ORDER is already lost here — this is still a bag of words (Day 1
#  file 07). Fixing that is what files 03 to 09 are about.

X_train, X_test, y_train, y_test = train_test_split(   # split into a learning half and a held-back testing half
    X, y, test_size=0.3, random_state=42, stratify=y)
print(f"   training on {len(X_train)}, testing on {len(X_test)} unseen")   # print how the messages were split between the two


# ----------------------------------------------------------------------------
#  PART 2 — Build and train the network
# ----------------------------------------------------------------------------
model = tf.keras.Sequential([   # build the network as a stack of layers, in order
    tf.keras.layers.Input(shape=(X.shape[1],)),      # one input per word
    tf.keras.layers.Dense(32, activation="relu"),    # 32 pattern-spotters
    tf.keras.layers.Dense(len(categories), activation="softmax"),
])
model.compile(optimizer="adam",   # tell it how to learn and what to measure
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

EPOCHS = 120   # how many times to read the whole training set
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=8, verbose=0)   # do the actual learning, quietly

print(f"\n2) TRAINING ({model.count_params():,} numbers to learn)")   # a heading showing how many numbers the network has to learn
print(f"   {'EPOCH':<9}{'LOSS':<12}ACCURACY")   # column headings for the table below
for epoch in [0, 29, 59, 89, EPOCHS - 1]:   # five snapshots taken through the training run
    print(f"   {epoch + 1:<9}{history.history['loss'][epoch]:<12.4f}"   # print the round number, how wrong it was, and how often it was right
          f"{history.history['accuracy'][epoch]:.0%}")

#  The loss falls and the accuracy climbs — the same correction loop you
#  watched by hand in file 01, now running on thousands of numbers instead
#  of two. Nothing new is happening; there is just more of it.


# ----------------------------------------------------------------------------
#  PART 3 — The honest test, and the overfitting gap
# ----------------------------------------------------------------------------
#  NOTE FOR THE INSTRUCTOR: the exact figures move a point or two between
#  runs even with the seeds fixed, because TensorFlow's parallel maths is not
#  perfectly reproducible. The lesson depends on the GAP, not the exact number.
_, test_accuracy = model.evaluate(X_test, y_test, verbose=0)   # score the trained network on messages it has never seen
train_accuracy = history.history["accuracy"][-1]   # how well it did on the messages it had already seen

print("\n3) TRAINING SCORE vs REAL SCORE")   # a heading for the honest comparison
print(f"   on messages it had already seen : {train_accuracy:.0%}")   # the flattering number, from messages it memorised
print(f"   on messages it had never seen   : {test_accuracy:.0%}")   # the honest number, from messages it has never seen
print(f"   the gap                         : {train_accuracy - test_accuracy:.0%}")   # the gap between them, which is the thing that matters

#  That gap is OVERFITTING. The model partly MEMORISED the training messages
#  rather than learning what makes a complaint a fraud complaint.
#  An analogy: a student who memorises last year's exam paper scores brilliantly
#  on last year's paper and badly on this year's. The training score is last
#  year's paper. Only the second number means anything.

print("\n   some of its answers on unseen messages:")   # a heading for a few individual answers
predictions = model.predict(X_test, verbose=0)   # ask the network to label every held-back message
for probs, truth in list(zip(predictions, y_test))[:6]:   # look at the first six of its answers
    guess = int(np.argmax(probs))   # the team it thought was most likely
    mark = "correct" if guess == truth else "WRONG  "   # mark whether that guess was right or wrong
    print(f"      {mark}  said '{categories[guess]}', was '{categories[truth]}'"   # print the verdict, what it said, what was true, and how sure it was
          f"  ({probs[guess]:.0%} sure)")

#  Look at the wrong answers and their confidence. The model is not hesitating
#  when it gets one wrong — it is 85% sure and still wrong. Confidence is not
#  correctness, and a number that high is exactly what fools a reviewer.


# ----------------------------------------------------------------------------
#  PART 4 — Head to head with Day 1's simple model
# ----------------------------------------------------------------------------
simple = LogisticRegression(max_iter=1000)    # exactly what Day 1 file 11 used
simple.fit(X_train, y_train)   # train the simple Day 1 model on exactly the same data
simple_accuracy = simple.score(X_test, y_test)   # score it on exactly the same held-back messages

print("\n4) NEURAL NETWORK vs DAY 1's MODEL")   # a heading for the head-to-head
print(f"   {'APPROACH':<24}{'ACCURACY':<12}NUMBERS LEARNED")   # column headings for the table below
print(f"   {'neural network':<24}{test_accuracy:<12.0%}{model.count_params():,}")   # the neural network's score and how many numbers it learned
print(f"   {'logistic regression':<24}{simple_accuracy:<12.0%}"   # the simple model's score and how many numbers it learned
      f"{X.shape[1] * len(categories) + len(categories):,}")

#  READ THAT TABLE BEFORE MOVING ON, because it does not say what people
#  expect. The neural network learns roughly ten times more numbers, takes far
#  longer to train, is much harder to explain to a regulator — and it LOSES.
#
#  WHY? Because bag-of-words features are already a simple, mostly linear
#  problem, and a linear model solves those perfectly well. The network's extra
#  capacity has nothing useful to do, so it spends it memorising the training
#  set instead. That is the 31% gap in part 3, showing up as a lower score here.
#  Neural networks earn their keep when the pattern is genuinely complex —
#  and above all when ORDER matters, which bag of words has thrown away.
#  That is exactly the gap files 03 to 09 close.


# ============================================================================
#  KEY TAKEAWAY
#     Stacking neurons is just file 01 repeated, with more numbers.
#     ALWAYS compare training accuracy against unseen accuracy: the gap
#     between them is the only honest measure you have.
#     AND ALWAYS try the simple model first. Here it BEAT the network while
#     learning a tenth as many numbers. "We tried the simple thing and it won"
#     is a far better answer to a client than an unexplainable network.
# ============================================================================

# -> 150 complaints become a grid of numbers, one row per message
# -> the network scores far higher on messages it has seen than on new ones
# -> that gap is overfitting: memorising, not learning
# -> logistic regression BEAT it, 78% to 69%, while learning a tenth as many
#    numbers — bag-of-words is already an easy, mostly linear problem
# -> the network's wrong answers came with 72-85% confidence attached
