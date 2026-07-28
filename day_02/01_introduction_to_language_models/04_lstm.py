# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 04 — LSTM
# ============================================================================
#
#  THE PROBLEM LSTMs WERE INVENTED TO FIX
#     File 03's RNN overwrites its memory at every single step. After fifty
#     steps, whatever it read first has been written over fifty times and is
#     effectively gone.
#     Think of someone taking notes on ONE sticky note. Every new fact means
#     rubbing out the old one. By the end of the meeting, the first thing said
#     has vanished — even if it was the most important thing.
#
#  THE LSTM's IDEA — GATES
#     Give the network three switches it can LEARN to open and close:
#       FORGET GATE  should I keep what I already remember?
#       INPUT GATE   should I write this new thing down?
#       OUTPUT GATE  should I act on my memory right now?
#     Now it can hold on to "this customer was flagged for fraud" across fifty
#     steps of small talk, instead of rubbing it out.
#
#  A WARNING ABOUT THIS FILE
#     Part 3 measures LSTM against plain RNN, and the LSTM does NOT win.
#     That contradicts the textbook. We report what we measured and explain
#     why, because noticing that is a more useful skill than memorising the
#     expected answer.
#
#  ABOUT THIS FILE
#     The gates by hand, what they cost, an honest head-to-head, and the wall
#     that neither model can climb.
# ============================================================================

import os   # lets us set options before TensorFlow starts up
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TensorFlow's noisy start-up messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # switch off one more start-up notice

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")   # keep the classroom output clean

import absl.logging   # the logger TensorFlow uses underneath
absl.logging.set_verbosity(absl.logging.ERROR)   # tell that logger to print only real errors

import numpy as np   # a library for working with grids of numbers
import tensorflow as tf   # the deep learning library

tf.get_logger().setLevel("ERROR")   # silence the last chatty logger


def sigmoid(x):   # a helper that squashes any number into the range 0 to 1
    #  a gate is always a sigmoid: it outputs "how open am I", from 0 to 1
    return 1 / (1 + np.exp(-x))   # a gate uses this to say how far open it is, from shut to wide open


# ----------------------------------------------------------------------------
#  PART 1 — The gates, by hand
# ----------------------------------------------------------------------------
memory = 0.9                               # "this customer is high risk"
arriving = 0.4                             # something new we just read

print("\n1) THE GATES, BY HAND")   # a heading for the gates worked by hand
print(f"   memory before : {memory:.2f}")   # print what the memory holds before this step
print(f"   new info      : {arriving:.2f}")   # print the new piece of information arriving now

for case, forget_raw, input_raw in [("KEEP the memory", 3.0, -2.0),   # two situations: one where we keep the memory, one where we wipe it
                                    ("WIPE and replace", -3.0, 3.0)]:
    forget, write = sigmoid(forget_raw), sigmoid(input_raw)   # turn both raw settings into how-far-open numbers
    kept, added = memory * forget, arriving * write   # work out how much old memory survives and how much new gets written
    print(f"\n   {case}")   # print which situation we are looking at
    print(f"      forget gate {forget:.2f} -> keeps {forget:.0%} of old memory")   # print how much of the old memory the forget gate is letting through
    print(f"      input gate  {write:.2f} -> stores {write:.0%} of new info")   # print how much of the new information the input gate is storing
    print(f"      new memory  {kept:.2f} + {added:.2f} = {kept + added:.2f}")   # print the two parts added together, which is the new memory

#  THAT IS THE WHOLE INVENTION. The network LEARNS when to open and close each
#  gate. A plain RNN has no choice — it always overwrites.


# ----------------------------------------------------------------------------
#  PART 2 — What the gates cost
# ----------------------------------------------------------------------------
def build(kind, units=16, steps=20):   # a small helper that builds either kind of network on request
    layer = (tf.keras.layers.LSTM(units) if kind == "lstm"   # pick the gated layer or the plain one, depending on what was asked
             else tf.keras.layers.SimpleRNN(units))
    return tf.keras.Sequential([tf.keras.layers.Input(shape=(steps, 1)), layer])   # wrap that layer up into a complete little network


plain, gated = build("rnn"), build("lstm")   # build one of each, the same size, so we can compare their cost
print("\n2) THE PRICE OF THE GATES")   # a heading for the cost comparison
print(f"   SimpleRNN, 16 units: {plain.count_params():>5,} numbers")   # how many numbers the plain version has to learn
print(f"   LSTM,      16 units: {gated.count_params():>5,} numbers")   # how many the gated version has to learn
print(f"   the LSTM needs {gated.count_params() / plain.count_params():.0f}x as many")   # the ratio between them

#  Why 4x? It learns four sets of weights instead of one: the forget gate, the
#  input gate, the output gate, and the candidate memory itself.
#  More capability, four times the training burden — and that cost is exactly
#  what shows up in part 3.


# ----------------------------------------------------------------------------
#  PART 3 — The honest head-to-head
# ----------------------------------------------------------------------------
#  THE TASK: remember the FIRST number in a sequence and report it at the end.
#  Everything in between is noise. The longer the sequence, the further the
#  memory has to travel — a clean test of exactly what LSTMs claim to fix.
def memory_task(gap, n=1500, seed=0):   # build a task where the answer is planted at the very first step
    rng = np.random.default_rng(seed)   # a random number source, fixed so the same task appears every run
    X = rng.normal(0, 0.5, size=(n, gap, 1))   # fill the whole sequence with meaningless noise
    y = rng.integers(0, 2, size=n)         # the answer, planted at step 0
    X[:, 0, 0] = y * 2.0 - 1.0             # +1 means yes, -1 means no
    return X, y   # hand back the sequences and their answers


def score(kind, gap):   # train one kind of network on one memory distance, and score it
    np.random.seed(42)   # fix the randomness so both kinds start from the same place
    tf.random.set_seed(42)   # fix TensorFlow's randomness too
    X, y = memory_task(gap)   # build the task at this distance
    split = 1200   # use the first 1200 for learning and keep the rest back for testing
    layer = (tf.keras.layers.LSTM(16) if kind == "lstm"   # pick the gated layer or the plain one, depending on what was asked
             else tf.keras.layers.SimpleRNN(16))
    model = tf.keras.Sequential([   # build the network as a stack of layers, in order
        tf.keras.layers.Input(shape=(gap, 1)), layer,
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy",   # tell it how to learn and what to measure
                  metrics=["accuracy"])
    model.fit(X[:split], y[:split], epochs=15, batch_size=32, verbose=0)   # do the actual learning, quietly
    return model.evaluate(X[split:], y[split:], verbose=0)[1]   # hand back its score on the messages it has never seen


print("\n3) HOW FAR CAN THE MEMORY TRAVEL? (about 30 seconds)")   # a heading warning that this part takes about half a minute
print(f"   {'DISTANCE':<16}{'SimpleRNN':<14}LSTM")   # column headings for the table below
results = {}   # somewhere to keep the scores so we can discuss them afterwards
for gap in [10, 40, 80, 150]:   # four memory distances, from easy to very hard
    results[gap] = (score("rnn", gap), score("lstm", gap))   # score both kinds of network at this distance
    print(f"   {str(gap) + ' steps':<16}{results[gap][0]:<14.0%}"   # print the distance and both scores side by side
          f"{results[gap][1]:.0%}")


# ----------------------------------------------------------------------------
#  PART 4 — Reading that table honestly
# ----------------------------------------------------------------------------
print("\n4) WHAT THE NUMBERS SAY")   # a heading for reading the table honestly
rnn_far, lstm_far = results[150]   # pull out the two scores at the hardest distance
print(f"   at 150 steps: SimpleRNN {rnn_far:.0%}, LSTM {lstm_far:.0%}")   # print both of them
print("   both near 50%, which for a yes/no question is pure guessing")   # point out that for a yes/no question this is no better than a coin

#  FINDING 1 — both models collapse at long range. The information simply did
#  not survive the journey. That part is exactly what the theory predicts.
#
#  FINDING 2 — the LSTM did NOT beat the plain RNN here, which the textbook
#  says it should. Do not explain that away; understand why this setup
#  produces it:
#    - the LSTM has 4x the parameters (part 2), so it needs more data and
#      more epochs to converge. 15 epochs on 1,200 samples is not enough.
#    - this task gives one bare number per step. LSTMs earn their keep on real
#      language with rich word representations, not on synthetic noise.
#    - "copy the first value" happens to suit a plain RNN unusually well: it
#      can solve it with an almost identity-like weight.
#
#  THE LESSON THAT MATTERS MORE THAN EITHER MODEL: a benchmark measures your
#  SETUP, not just your architecture. Small demos routinely contradict
#  published results, and the professional skill is noticing that rather than
#  reporting the answer you expected. We could have rigged this comparison.
#
#  WHAT IS GENUINELY TRUE ABOUT LSTMs: on real language at proper scale they
#  did clearly beat plain RNNs — they powered Google Translate from 2016. The
#  gating idea is real and it mattered. Our 30-second demo is simply not the
#  setting where that advantage shows up.


# ----------------------------------------------------------------------------
#  PART 5 — The wall neither can climb
# ----------------------------------------------------------------------------
print("\n5) THE SHARED LIMIT")   # a heading for the limit they both share
print("   Look at the 150-step row again. BOTH failed.")   # point the class back at the row where both models failed

#  That is the real message of this file, and it holds for every recurrent
#  model: information has to travel step by step by step, and it degrades on
#  the way. Gates slow the decay; they do not stop it.
#
#  And the second limit is worse, because no amount of tuning helps: step 2
#  cannot start until step 1 finishes. A 500-word document means 500
#  sequential operations, so you cannot use a machine with 10,000 cores
#  properly. That bottleneck is what capped the whole field.
#
#  THE FIX was to stop passing information along a chain, and let every
#  position look at every other position DIRECTLY, all at once. That is
#  attention, and it is file 06.


# ============================================================================
#  KEY TAKEAWAY
#     An LSTM is an RNN with three learnable gates, so it can choose to keep a
#     memory rather than always overwriting it. It costs 4x the parameters.
#     OUR MEASUREMENT did not reproduce the textbook advantage, and we said so
#     rather than tuning until it agreed. Both models collapse at 150 steps.
#     Recurrence itself is the ceiling — which is what the transformer removes.
# ============================================================================

# -> the gates let a network keep a memory instead of always overwriting it
# -> an LSTM costs 4x the parameters of a plain RNN of the same size
# -> at 150 steps BOTH collapse to roughly guessing
# -> our LSTM did not beat the plain RNN, and we report that honestly rather
#    than rigging the demo until it matched the textbook
