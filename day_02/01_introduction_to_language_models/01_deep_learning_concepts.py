# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 01 — DEEP LEARNING CONCEPTS
# ============================================================================
#
#  WHERE WE ARE
#     On Day 1 every technique COUNTED things. TF-IDF counted words, n-grams
#     counted what follows what. Counting took us a long way, but file 15 hit
#     a wall: you cannot count your way to understanding language.
#     Today we replace counting with LEARNING. This file is the foundation.
#
#  WHAT IS A NEURAL NETWORK, REALLY?
#     Forget brains. It is a machine that adjusts numbers until it stops being
#     wrong.
#     Picture a loan officer who has never seen a loan. You show them an
#     application, they guess "approve", you say "wrong", they adjust their
#     thinking slightly. Ten thousand applications later their guesses are
#     good — not because anyone gave them rules, but because they were
#     corrected ten thousand times.
#     That is literally the whole algorithm. The rest is arithmetic.
#
#  THE FOUR PIECES YOU MUST KNOW
#     WEIGHTS    how much each input matters. These are what get learned.
#     BIAS       a nudge up or down, applied regardless of the inputs.
#     ACTIVATION a squashing step that lets the network bend, not just draw
#                straight lines.
#     LOSS       one number saying how wrong we are. Training = shrink it.
#
#  ABOUT THIS FILE
#     One neuron built by hand on a loan application, the squashing step and
#     why it is essential, a neuron learning in front of you, and then the
#     same thing in three lines of Keras.
# ============================================================================

import os                                  # set options before TensorFlow starts
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TensorFlow's start-up noise
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # switch off one more start-up notice from TensorFlow

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")          # keep the classroom output clean

import absl.logging   # the logger TensorFlow uses underneath
absl.logging.set_verbosity(absl.logging.ERROR)   # tell that logger to print only real errors

import numpy as np   # a library for working with lists of numbers
import tensorflow as tf   # the deep learning library we build the network with

tf.get_logger().setLevel("ERROR")   # silence the last chatty logger
np.random.seed(42)                         # fixed randomness, so your numbers
tf.random.set_seed(42)                     # match these notes exactly


def sigmoid(x):   # a helper that squashes any number into the range 0 to 1
    #  squashes any number into the range 0 to 1 — the classic S-curve
    return 1 / (1 + np.exp(-x))   # the S-shaped curve: big numbers approach 1, very negative ones approach 0


# ----------------------------------------------------------------------------
#  PART 1 — One neuron, built by hand
# ----------------------------------------------------------------------------
#  A loan application described by three scores, each between 0 and 1.
FEATURES = ["income", "low debt", "credit history"]   # the names of the three things we know about this applicant
inputs = np.array([0.8, 0.3, 0.9])         # this applicant's three scores
weights = np.array([0.5, 0.2, 0.3])        # how much the neuron cares about each
bias = -0.4                                # a constant nudge, here cautious

print("\n1) ONE NEURON, BY HAND")   # a heading for this first part
for name, value, weight in zip(FEATURES, inputs, weights):   # walk the three names, scores and importances together
    print(f"   {name:<16}{value:.1f} x {weight:.1f} = {value * weight:.2f}")   # print each score multiplied by how much it counts

total = np.dot(inputs, weights) + bias     # multiply, add up, add the bias
print(f"   total + bias ({bias})   = {total:.3f}")   # print the three contributions added up, plus the constant nudge
print(f"   after squashing        = {sigmoid(total):.3f}")   # print that total after squashing it into a 0-to-1 range
print(f"   >> {sigmoid(total):.0%} chance this loan is good")   # read the squashed number as a percentage chance

#  That is a complete neuron. Multiply, add, squash. Nothing else.
#  The three weights are the only things that will ever change.


# ----------------------------------------------------------------------------
#  PART 2 — The activation, and why a network is useless without one
# ----------------------------------------------------------------------------
print("\n2) THE SQUASHING STEP")   # a heading for the squashing part
print(f"   {'RAW':<9}{'SIGMOID':<11}{'RELU':<9}READING")   # column headings for the table below
for raw in [-4.0, -1.0, 0.0, 1.0, 4.0]:   # five raw scores, from very negative to very positive
    s = sigmoid(raw)   # squash this raw score into the 0-to-1 range
    reading = ("confident no" if s < 0.2 else   # turn the squashed number into a plain-English reading
               "confident yes" if s > 0.8 else "unsure")
    print(f"   {raw:<9.1f}{s:<11.3f}{max(0.0, raw):<9.1f}{reading}")   # print the raw score, both squashing methods, and the reading

#  SIGMOID turns a score into a probability — good for a final answer.
#  RELU just deletes negatives. Fast, and used in hidden layers.
#
#  WHY IT IS ESSENTIAL, with a concrete example. Suppose two layers with no
#  squashing: the first computes 2x, the second computes 3 times that. The
#  result is 6x — which is just ONE straight line again. Stacking straight
#  lines can only ever give you another straight line, so a hundred layers
#  would be no better than one. The squashing is what lets a network bend and
#  learn a complicated boundary.


# ----------------------------------------------------------------------------
#  PART 3 — Watching a neuron learn
# ----------------------------------------------------------------------------
X = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3])   # six applicants' income scores
y = np.array([1, 1, 1, 0, 0, 0])               # 1 = approve, 0 = decline
w, b = 0.0, 0.0                                # the neuron knows nothing yet
LEARNING_RATE = 2.0                            # how big a correction to make

print("\n3) WATCHING IT LEARN (starts at w=0.0, b=0.0)")   # a heading for the learning part
print(f"   {'ROUND':<8}{'WEIGHT':<10}{'BIAS':<10}LOSS")   # column headings for the table below
for step in range(301):   # correct the neuron three hundred times
    predictions = sigmoid(X * w + b)       # the neuron's current guesses
    error = predictions - y                # how far off each guess was
    if step % 60 == 0:   # report progress every sixty rounds rather than every single one
        loss = np.mean(error ** 2)         # one number for "how wrong"
        print(f"   {step:<8}{w:<10.3f}{b:<10.3f}{loss:.4f}")   # print the round number, the current weight and bias, and how wrong it is
    w -= LEARNING_RATE * np.mean(error * X)   # nudge each number in the
    b -= LEARNING_RATE * np.mean(error)       # direction that reduces the loss

print(f"   final: a high income now scores {sigmoid(0.9 * w + b):.0%},"   # print what the trained neuron now says about a high and a low income
      f" a low one {sigmoid(0.1 * w + b):.0%}")

#  Nobody told it "high income is good". It started at zero, was wrong 300
#  times, and each correction moved the weight a little. That is training.


# ----------------------------------------------------------------------------
#  PART 4 — The same thing, in three lines of Keras
# ----------------------------------------------------------------------------
print("\n4) THE SAME NEURON IN KERAS")   # a heading for the library version
print(f"   {'STEP SIZE':<12}{'ROUNDS':<9}{'HIGH INCOME':<13}LOW INCOME")   # column headings for the table below
for step_size in [0.001, 0.2]:             # the library default, then ours
    np.random.seed(42)                     # rebuild identically each time
    tf.random.set_seed(42)   # fix TensorFlow's randomness too, so both runs start identically
    model = tf.keras.Sequential([   # build the same one-neuron network, using the library
        tf.keras.layers.Input(shape=(1,)),              # one input: income
        tf.keras.layers.Dense(1, activation="sigmoid"),  # one neuron
    ])
    model.compile(loss="binary_crossentropy",   # tell it how to measure wrongness and how big a correction to make
                  optimizer=tf.keras.optimizers.Adam(learning_rate=step_size))
    model.fit(X, y, epochs=300, verbose=0)   # part 3's loop, done for us
    high, low = model.predict(np.array([0.9, 0.1]), verbose=0).flatten()   # ask the trained network about a high income and a low one
    print(f"   {step_size:<12}{300:<9}{high:<13.0%}{low:.0%}")   # print the step size used and both answers

#  Same neuron, same 300 rounds. Only the step size changed, and read what
#  it did to the answer.
#  At Adam's DEFAULT step of 0.001 the model is still pointing the WRONG WAY
#  after 300 rounds — it scores the high income lower than the low one. It is
#  not broken and it is not finished; it has simply taken 300 very small steps
#  from a random starting point and has not got anywhere yet.
#  At 0.2 the same code is completely confident, and correct.
#  THE LESSON: the default is not the right answer, it is a safe starting
#  point. A model that "will not learn" is very often a model whose step size
#  is wrong — and it fails SILENTLY, with no error and a confident-looking
#  percentage that happens to be backwards.


# ============================================================================
#  KEY TAKEAWAY
#     A neuron is: multiply the inputs by weights, add a bias, squash.
#     Training is: guess, measure how wrong, nudge every weight, repeat.
#     The squashing step is not decoration — without it a deep network
#     collapses into a single straight line.
#     WATCH THE STEP SIZE. Part 4 shows the same neuron learning well or
#     barely at all, depending only on that one number.
#     NEXT: file 02 puts many of these neurons together to classify real
#     customer complaints.
# ============================================================================

# -> one neuron scored a strong application at 58% before any training
# -> without an activation, stacking layers gives you one straight line
# -> the neuron learned "high income is good" from being wrong 300 times
# -> at Adam's default step, 300 rounds leaves the model pointing BACKWARDS;
#    at a step of 0.2 the identical code is confident and correct
