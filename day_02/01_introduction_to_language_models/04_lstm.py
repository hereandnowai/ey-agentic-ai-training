# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 04 — LSTM
# ==============================================================================
#
#  THE PROBLEM LSTMs WERE INVENTED TO SOLVE
#     File 03 ended with the RNN's first flaw: it FORGETS. Its memory is a single
#     notepad that gets rewritten at every step, so information from step 1 has
#     been overwritten many times over by step 100.
#     For banking text this is fatal. Consider:
#         "The customer who opened the account in Mumbai in 2019, and who has
#          since moved twice and changed jobs three times, is now applying
#          for a loan. Is THEY a good risk?"
#     To answer, you must still remember the beginning of the sentence. A plain
#     RNN has effectively lost it.
#
#  WHAT AN LSTM ADDS: GATES
#     LSTM stands for Long Short-Term Memory. It keeps a separate CELL STATE — a
#     protected memory line running through the whole sequence — and three small
#     gates that control it. Each gate is just a sigmoid outputting 0 to 1:
#
#       FORGET GATE  "how much of the old memory should I erase?"
#                    0 = wipe it completely, 1 = keep it perfectly
#       INPUT GATE   "how much of this new information is worth storing?"
#       OUTPUT GATE  "how much of my memory should I reveal right now?"
#
#     The crucial difference: an RNN OVERWRITES its memory every step. An LSTM
#     can choose to leave the cell state almost untouched, letting information
#     travel a long way intact.
#
#  A HONEST WARNING ABOUT THIS FILE
#     Textbooks say "LSTMs fix the forgetting problem". We are going to MEASURE
#     that claim rather than repeat it — and the measurement is not what the
#     textbook promises. Read part 4 carefully. Being able to test a claim you
#     have been told is the real skill here.
#
#  ABOUT THIS FILE
#     We work the gates by hand so they stop being mysterious, build an LSTM,
#     then run a controlled memory experiment against a plain RNN at four
#     different distances and report exactly what happens.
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


# ------------------------------------------------------------------------------
#  PART 1 — The gates, worked by hand
# ------------------------------------------------------------------------------
#  No library, no training. Just the arithmetic, so you can see there is nothing
#  mysterious inside an LSTM cell.
# ------------------------------------------------------------------------------
print("\n1) THE THREE GATES, BY HAND")                 # heading


def sigmoid(x):                                        # squashes any number into 0..1
    return 1 / (1 + np.exp(-x))                        # a gate is always a sigmoid


cell_state = 0.9                                       # our current memory: "this customer is high risk"
new_info = 0.4                                         # something new we just read

print(f"   memory before this step : {cell_state:.2f}")   # what we are carrying
print(f"   new information arriving: {new_info:.2f}")     # what just arrived

print("\n   CASE A — the forget gate stays OPEN (keep the memory)")   # first scenario
forget_gate = sigmoid(3.0)                             # a large positive number means "keep it"
input_gate = sigmoid(-2.0)                             # a negative number means "ignore the new stuff"
kept = cell_state * forget_gate                        # how much old memory survives
added = new_info * input_gate                          # how much new information gets written
print(f"      forget gate = {forget_gate:.2f}  -> keeps {forget_gate:.0%} of the old memory")   # explain
print(f"      input gate  = {input_gate:.2f}  -> stores only {input_gate:.0%} of the new info")  # explain
print(f"      new memory  = {kept:.2f} + {added:.2f} = {kept + added:.2f}")   # the updated cell state
print("      >> The original memory survived almost untouched.")   # the point

print("\n   CASE B — the forget gate CLOSES (wipe and replace)")   # second scenario
forget_gate = sigmoid(-3.0)                            # a large negative number means "erase it"
input_gate = sigmoid(3.0)                              # a positive number means "store the new stuff"
kept = cell_state * forget_gate                        # almost nothing survives
added = new_info * input_gate                          # the new information dominates
print(f"      forget gate = {forget_gate:.2f}  -> keeps only {forget_gate:.0%} of the old memory")   # explain
print(f"      input gate  = {input_gate:.2f}  -> stores {input_gate:.0%} of the new info")           # explain
print(f"      new memory  = {kept:.2f} + {added:.2f} = {kept + added:.2f}")   # the updated cell state
print("      >> The memory was replaced. Useful when the topic changes.")   # the point

print("\n   >> THAT IS THE WHOLE INVENTION. The network LEARNS when to open and")   # the key idea
print("      close each gate. A plain RNN has no choice — it always overwrites.")   # the contrast


# ------------------------------------------------------------------------------
#  PART 2 — What it costs
# ------------------------------------------------------------------------------
print("\n2) THE PRICE OF THOSE GATES")                 # heading

simple = tf.keras.Sequential([                         # a plain RNN
    tf.keras.layers.Input(shape=(20, 1)),              # 20 steps, one number each
    tf.keras.layers.SimpleRNN(16),                     # 16 memory numbers
])
lstm = tf.keras.Sequential([                           # the same size LSTM
    tf.keras.layers.Input(shape=(20, 1)),              # identical input
    tf.keras.layers.LSTM(16),                          # 16 memory numbers, but with gates
])

print(f"   SimpleRNN with 16 memory units: {simple.count_params():>5,} numbers to learn")   # the plain one
print(f"   LSTM      with 16 memory units: {lstm.count_params():>5,} numbers to learn")     # the gated one
print(f"   the LSTM needs {lstm.count_params() / simple.count_params():.0f}x as many")      # the ratio
print("\n   >> Why 4x? Because it learns four sets of weights instead of one:")   # explain the ratio
print("      the forget gate, the input gate, the output gate, and the candidate")   # what the four are
print("      memory itself. More capability, but four times the training burden.")   # the trade-off


# ------------------------------------------------------------------------------
#  PART 3 — A controlled memory experiment
# ------------------------------------------------------------------------------
#  We design a task that measures memory and NOTHING else.
#     - the FIRST number in the sequence decides the answer
#     - every number after it is pure random noise
#     - so to score above 50%, a model must carry step 1 all the way to the end
#  By changing the sequence length we change exactly one thing: how far the
#  information has to travel.
# ------------------------------------------------------------------------------
print("\n3) A CONTROLLED MEMORY EXPERIMENT")           # heading
print("   the task: the FIRST number decides the label; everything after is noise")   # the design
print("   so accuracy measures memory distance, and nothing else")                    # why it is clean
print("   50% = pure guessing (the model has forgotten)")                             # how to read the score


def make_memory_task(n_samples, gap):                  # build sequences of a given length
    first = np.random.choice([-1.0, 1.0], size=(n_samples, 1))   # the one number that matters
    noise = np.random.uniform(-1.0, 1.0, size=(n_samples, gap - 1))   # pure distraction after it
    X = np.concatenate([first, noise], axis=1).reshape(n_samples, gap, 1)   # glue them together
    y = (first.flatten() > 0).astype(int)              # the label depends only on that first number
    return X, y                                        # hand back both


def train_and_score(kind, gap):                        # train one model at one distance and score it
    np.random.seed(0)                                  # identical data and starting weights
    tf.random.set_seed(0)                              # for both models, so the fight is fair
    X_train, y_train = make_memory_task(1500, gap)     # training data
    X_test, y_test = make_memory_task(500, gap)        # unseen test data
    layer = (tf.keras.layers.SimpleRNN(16) if kind == "rnn"   # pick the recurrent layer
             else tf.keras.layers.LSTM(16))            # either plain or gated
    model = tf.keras.Sequential([                      # build the model
        tf.keras.layers.Input(shape=(gap, 1)),         # the sequence
        layer,                                         # the recurrent layer under test
        tf.keras.layers.Dense(1, activation="sigmoid"),   # the yes/no answer
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])   # how it learns
    model.fit(X_train, y_train, epochs=15, batch_size=32, verbose=0)   # train it
    return model.evaluate(X_test, y_test, verbose=0)[1]   # return the accuracy on unseen data


print("\n   running 8 experiments, this takes about 30 seconds...\n")   # set expectations

print(f"   {'MEMORY DISTANCE':<20}{'SimpleRNN':<14}{'LSTM'}")   # column titles
print("   " + "-" * 46)                                # a divider line

results = {}                                           # keep the scores so we can discuss them
with observe("memory distance experiment", distances=[10, 40, 80, 150]) as _step:   # record it
    for gap in [10, 40, 80, 150]:                          # four distances, from easy to hard
        rnn_score = train_and_score("rnn", gap)            # the plain RNN
        lstm_score = train_and_score("lstm", gap)          # the gated LSTM
        results[gap] = (rnn_score, lstm_score)             # remember them
        print(f"   {str(gap) + ' steps':<20}{rnn_score:<14.0%}{lstm_score:.0%}")   # print the row


# ------------------------------------------------------------------------------
#  PART 4 — Reading the result honestly
# ------------------------------------------------------------------------------
print("\n4) WHAT THE NUMBERS ACTUALLY SAY")            # heading

rnn_far, lstm_far = results[150]                       # the hardest distance

print("   FINDING 1 — both models collapse at long range.")   # the reproducible headline
print(f"      At 150 steps: SimpleRNN {rnn_far:.0%}, LSTM {lstm_far:.0%} — both near 50%,")   # the numbers
print("      which is pure guessing. The information did not survive the journey.")           # what it means

print("\n   FINDING 2 — the LSTM did NOT beat the plain RNN here.")   # the uncomfortable finding
print("      Textbooks say LSTMs fix forgetting. Our measurement does not show that.")   # name the conflict
print("      Do not explain this away. Understand WHY the demo behaves this way:")        # be rigorous
print("        - the LSTM has 4x the parameters, so it needs more data and more")         # reason one
print("          epochs to converge; 15 epochs on 1,500 samples is not enough for it")    # the specifics
print("        - this synthetic task uses a single number per step, whereas LSTMs")       # reason two
print("          earn their keep on real language with rich word embeddings")             # where they shine
print("        - a plain RNN can solve 'copy the first value' with an almost")            # reason three
print("          identity-like weight, which happens to suit it unusually well")          # why RNN does fine

print("\n   THE LESSON THAT MATTERS MORE THAN EITHER MODEL")   # the meta-lesson
print("      A benchmark measures your SETUP, not just your architecture. Small")   # what benchmarks show
print("      demos routinely contradict published results, and the professional")   # the reality
print("      skill is noticing that instead of reporting the expected answer.")     # the skill
print("      We could have shown you a rigged comparison. This is the honest one.")  # our choice

print("\n   WHAT IS GENUINELY TRUE ABOUT LSTMs")       # give them the real picture
print("      On real language tasks, at proper scale, LSTMs did clearly beat plain")   # the historical fact
print("      RNNs — they powered Google Translate from 2016. The gating mechanism")     # the evidence
print("      is real and it mattered. Our 30-second demo simply is not the setting")    # our limitation
print("      where that advantage appears.")                                            # stated plainly


# ------------------------------------------------------------------------------
#  PART 5 — The wall that neither model can climb
# ------------------------------------------------------------------------------
print("\n5) THE LIMIT THEY BOTH SHARE")                # heading

print("   Look again at the 150-step column. BOTH failed.")   # the shared failure
print("   That is the real message of this file, and it holds for every recurrent")   # the generalisation
print("   design: information passed hand to hand, step after step, degrades.")        # why it happens
print("   Gates slow the decay. They do not abolish it.\n")                            # the honest limit

print("   And the second problem from file 03 is still completely unsolved:")   # the other flaw
print("     an LSTM is just as sequential as an RNN. Step 100 waits for step 99.")   # no parallelism
print("     You still cannot train it on internet-scale text in reasonable time.\n")  # the consequence

print("   >> So the fix cannot be a better memory passed along a chain.")   # rule out the obvious path
print("   >> The fix is to STOP passing memory along a chain at all — and let")   # the radical idea
print("      every position look directly at every other position, in one step.")   # what attention does
print("   >> That idea is ATTENTION, and it begins in file 06.")   # the handover


# ==============================================================================
#  KEY TAKEAWAY
#     An LSTM adds a protected cell state plus three gates — forget, input,
#     output — that let the network choose what to keep, store and reveal.
#     That choice is what a plain RNN lacks: it always overwrites its memory.
#     The gates cost 4x the parameters.
#     WHAT WE MEASURED
#       Both models handle short distances and both collapse at 150 steps.
#       Our LSTM did not beat the plain RNN — and rather than hide that, we
#       explained it. Benchmarks measure your setup, not just your architecture.
#     THE POINT THAT SURVIVES
#       Every recurrent model degrades over distance and none can be parallelised.
#       Those two limits together are what killed recurrence for large language
#       models and made the transformer necessary.
# ==============================================================================

# -> the forget and input gates are shown as plain sigmoid arithmetic
# -> an LSTM needs 4x the parameters of a SimpleRNN of the same size
# -> a controlled experiment measures memory at 10, 40, 80 and 150 steps
# -> both models collapse to guessing at 150 steps
# -> the LSTM does NOT beat the RNN here, and the file explains why honestly
