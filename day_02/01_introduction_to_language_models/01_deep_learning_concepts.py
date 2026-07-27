# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 01 — DEEP LEARNING CONCEPTS
# ==============================================================================
#
#  WHERE WE ARE
#     On Day 1 every technique COUNTED things. TF-IDF counted words, n-grams
#     counted what follows what. Counting took us a long way, but file 15 hit a
#     wall: you cannot count your way to understanding language.
#     Today we replace counting with LEARNING. This file is the foundation.
#
#  WHAT IS A NEURAL NETWORK, REALLY?
#     Forget brains. A neural network is a machine that adjusts numbers until it
#     stops being wrong.
#     Picture a loan officer who has never seen a loan. You show them an
#     application and they guess "approve". You say "wrong". They adjust their
#     thinking slightly. You show them ten thousand more. Eventually their
#     guesses are good — not because anyone gave them rules, but because they
#     were corrected ten thousand times.
#     That is literally the whole algorithm. The rest is arithmetic.
#
#  THE FOUR PIECES YOU MUST KNOW
#     WEIGHTS    how much each input matters. These are what get learned.
#     BIAS       a nudge up or down, applied regardless of the inputs.
#     ACTIVATION a squashing function that lets the network bend, not just
#                draw straight lines.
#     LOSS       a single number saying how wrong we currently are. The entire
#                goal of training is to make this number smaller.
#
#  ABOUT THIS FILE
#     We build one neuron by hand in plain arithmetic, so nothing is hidden.
#     Then we watch it learn by being corrected. Then we stack neurons into a
#     network, and finally rebuild the same thing in Keras in six lines — so you
#     can see exactly what the library is doing for you.
# ==============================================================================

import os                                              # lets us set options before TensorFlow starts
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"               # hide TensorFlow's noisy start-up messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"              # hide one more start-up notice

import warnings                                        # lets us silence library warnings
warnings.filterwarnings("ignore")                      # keep the classroom output clean
import absl.logging                                    # the logger TensorFlow uses underneath
absl.logging.set_verbosity(absl.logging.ERROR)         # only show real errors

import numpy as np                                     # for working with lists of numbers
import tensorflow as tf                                # the deep learning library
from observability import observe            # our one-line tracing helper (from Day 1)
tf.get_logger().setLevel("ERROR")                      # silence the last chatty logger

np.random.seed(42)                                     # fixed randomness so your results match these notes
tf.random.set_seed(42)                                 # same for TensorFlow


# ------------------------------------------------------------------------------
#  PART 1 — ONE NEURON, BUILT BY HAND
# ------------------------------------------------------------------------------
#  A neuron does exactly three things:
#     1. multiply each input by its weight
#     2. add them all up, plus the bias
#     3. squash the result into a sensible range
#  That is all. No magic.
# ------------------------------------------------------------------------------
print("\n1) ONE NEURON, BUILT BY HAND")               # heading

#  A loan application described by three numbers, each scaled to roughly 0-1.
inputs = np.array([0.8, 0.3, 0.9])                     # [good income, low existing debt, long credit history]
labels = ["income", "low debt", "credit history"]      # what each number means

weights = np.array([0.5, 0.2, 0.3])                    # how much the neuron currently cares about each one
bias = -0.4                                            # a constant nudge, here making it slightly cautious

print("   the application:")                           # heading
for name, value, weight in zip(labels, inputs, weights):   # walk through the three inputs together
    print(f"      {name:<16} value {value:.1f}  x  weight {weight:.1f}  =  {value * weight:.2f}")   # show each contribution

total = np.dot(inputs, weights) + bias                 # multiply everything, add it up, add the bias
print(f"\n   add them up, plus the bias ({bias}):  {total:.3f}")   # the raw score


def sigmoid(x):                                        # squashes any number into the range 0 to 1
    return 1 / (1 + np.exp(-x))                        # the classic S-shaped curve


output = sigmoid(total)                                # squash the raw score into a probability
print(f"   squash it with sigmoid            :  {output:.3f}")   # the neuron's final answer
print(f"\n   the neuron says: {output:.0%} chance this loan is good")   # read it as a probability
print("   >> That is a complete neuron. Multiply, add, squash. Nothing else.")   # the whole idea


# ------------------------------------------------------------------------------
#  PART 2 — WHY THE SQUASHING MATTERS
# ------------------------------------------------------------------------------
print("\n2) THE ACTIVATION FUNCTION (the squashing step)")   # heading

print(f"   {'RAW SCORE':<12}{'SIGMOID':<12}{'RELU':<12}{'WHAT IT MEANS'}")   # column titles
print("   " + "-" * 58)                                # a divider line
for raw in [-4.0, -1.0, 0.0, 1.0, 4.0]:                # a range of raw scores
    sig = sigmoid(raw)                                 # sigmoid squashes to 0..1
    relu = max(0.0, raw)                               # ReLU simply zeroes out anything negative
    meaning = "confident no" if sig < 0.2 else "confident yes" if sig > 0.8 else "unsure"   # plain reading
    print(f"   {raw:<12.1f}{sig:<12.3f}{relu:<12.1f}{meaning}")   # print the row

print("\n   >> SIGMOID turns a score into a probability. Good for final answers.")   # when to use sigmoid
print("   >> RELU just deletes negatives. Fast, and used in hidden layers.")          # when to use ReLU
print("   >> WITHOUT any activation, stacking layers is pointless: adding straight")  # the crucial point
print("      lines together only ever gives you another straight line. The squashing") # why linearity fails
print("      is what lets a network learn a curved, complicated boundary.")            # what it buys us


# ------------------------------------------------------------------------------
#  PART 3 — WATCHING IT LEARN
# ------------------------------------------------------------------------------
#  Learning = guess, measure how wrong, adjust, repeat.
#  We will teach one neuron a rule nobody programs in: "approve if income is high".
# ------------------------------------------------------------------------------
print("\n3) WATCHING A NEURON LEARN")                  # heading

X = np.array([[0.9], [0.8], [0.7], [0.2], [0.1], [0.3]])   # six applications, each just an income score
y = np.array([1, 1, 1, 0, 0, 0])                       # the right answer: 1 = approve, 0 = decline

w = 0.0                                                # start with no opinion at all
b = 0.0                                                # and no bias
learning_rate = 2.0                                    # how big a correction to make each time

print("   starting from w=0.0, b=0.0 (the neuron knows nothing)")   # the starting point
print(f"\n   {'ROUND':<8}{'WEIGHT':<10}{'BIAS':<10}{'LOSS (how wrong)'}")   # column titles
print("   " + "-" * 46)                                # a divider line

with observe("train one neuron by hand", rounds=301) as _step:   # record the learning loop
    for round_number in range(0, 301):                     # correct the neuron 300 times
        predictions = sigmoid(X.flatten() * w + b)         # the neuron's current guesses for all six
        loss = np.mean((predictions - y) ** 2)             # average squared error: one number for "how wrong"

        error = predictions - y                            # how far off each guess was
        w -= learning_rate * np.mean(error * X.flatten())  # nudge the weight in the direction that reduces error
        b -= learning_rate * np.mean(error)                # nudge the bias the same way

        if round_number % 60 == 0:                         # print every 60th round so the table stays short
            print(f"   {round_number:<8}{w:<10.3f}{b:<10.3f}{loss:.4f}")   # show the progress

print("\n   the trained neuron's answers:")            # heading
for income, truth in zip(X.flatten(), y):              # check it on the data it learned from
    guess = sigmoid(income * w + b)                    # what it now predicts
    verdict = "approve" if guess > 0.5 else "decline"  # turn the probability into a decision
    correct = "correct" if (guess > 0.5) == bool(truth) else "WRONG"   # was it right?
    print(f"      income {income:.1f} -> {guess:.2f} ({verdict:<8}) {correct}")   # show the result

print("\n   >> The loss fell steadily. Nobody wrote 'approve if income is high'.")   # the key observation
print("   >> The neuron discovered that rule by being corrected 300 times.")         # how it learned
print("   >> THAT is training. Everything else in deep learning is this, scaled up.")   # the central idea


# ------------------------------------------------------------------------------
#  PART 4 — STACKING NEURONS INTO LAYERS
# ------------------------------------------------------------------------------
print("\n4) FROM ONE NEURON TO A NETWORK")            # heading

print("   One neuron can only draw a single straight dividing line.")   # the limitation
print("   Real problems need curved, complicated boundaries.")           # what we actually need
print("   So we stack neurons into LAYERS:\n")                          # the solution

print("      INPUT LAYER      the numbers describing one application")   # where data enters
print("           |")                                                    # an arrow
print("      HIDDEN LAYER     neurons that each spot a different pattern")   # the learning happens here
print("           |")                                                    # an arrow
print("      OUTPUT LAYER     one neuron giving the final probability")   # where the answer comes out

print("\n   Each hidden neuron learns to notice something different — one might")   # what hidden layers do
print("   react to 'high income AND low debt', another to 'short credit history'.")  # concrete examples
print("   'DEEP learning' just means having several hidden layers.")                 # where the name comes from


# ------------------------------------------------------------------------------
#  PART 5 — THE SAME THING IN KERAS
# ------------------------------------------------------------------------------
#  Everything above, in six lines. Keras handles the corrections for us.
# ------------------------------------------------------------------------------
print("\n5) THE SAME IDEA IN KERAS")                   # heading

model = tf.keras.Sequential([                          # a stack of layers, in order
    tf.keras.layers.Input(shape=(3,)),                 # each application is described by 3 numbers
    tf.keras.layers.Dense(4, activation="relu"),       # hidden layer: 4 neurons, ReLU squashing
    tf.keras.layers.Dense(1, activation="sigmoid"),    # output layer: 1 neuron giving a probability
])

model.compile(                                         # set up how the model will learn
    optimizer="adam",                                  # the algorithm that decides how big each correction is
    loss="binary_crossentropy",                        # how we measure wrongness for yes/no problems
    metrics=["accuracy"],                              # also track the percentage it gets right
)

print("   the network we just described:")             # heading
print(f"      input     : 3 numbers per application")  # the input size
print(f"      hidden    : 4 neurons (relu)")           # the hidden layer
print(f"      output    : 1 neuron (sigmoid)")         # the output layer
print(f"      total numbers being learned: {model.count_params()}")   # the count of weights and biases

print("\n   where do those numbers come from?")        # explain the parameter count
print("      layer 1: 3 inputs x 4 neurons + 4 biases = 16")   # first layer's parameters
print("      layer 2: 4 inputs x 1 neuron  + 1 bias   =  5")   # second layer's parameters
print("      total                                    = 21")   # the sum

print("\n   Every one of those 21 numbers starts random and gets corrected,")   # tie back to Part 3
print("   exactly like the single weight we trained by hand in part 3.")        # same process, more numbers
print("\n   >> A modern LLM does the same thing with BILLIONS of numbers.")     # the scale jump
print("   >> Same arithmetic. Same correction loop. Just very much bigger.")    # what actually changes


# ==============================================================================
#  KEY TAKEAWAY
#     A neuron multiplies inputs by weights, adds a bias, and squashes the result.
#     Training = guess, measure the loss, nudge the weights, repeat.
#     Activation functions are what let a network learn curves instead of lines.
#     Layers stack neurons so different neurons can spot different patterns.
#     "Deep" simply means more than one hidden layer.
#     WHERE THIS GOES
#       file 02  we train a real network on the banking text from Day 1
#       file 03  we find out why plain networks cannot handle word ORDER
#       file 07  attention — the idea that replaced everything before it
#     Nothing in an LLM is different in kind from what you just built by hand.
#     Only the scale changes.
# ==============================================================================

# -> one neuron computes 0.53 from three loan features
# -> sigmoid gives probabilities; ReLU deletes negatives
# -> a neuron learns "approve if income is high" from 300 corrections, unprogrammed
# -> the same model in Keras has 21 learnable numbers
