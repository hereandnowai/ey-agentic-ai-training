# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 03 — RNNs AND SEQUENCE MODELS
# ==============================================================================
#
#  THE PROBLEM WE ARE FINALLY GOING TO FIX
#     Every technique so far has thrown word order away. Day 1 file 07 showed it
#     bluntly: "the bank rejected the customer" and "the customer rejected the
#     bank" produce IDENTICAL numbers. File 02 yesterday had the same blind spot.
#     Order is not a detail. In banking it decides the answer.
#
#  A BANKING EXAMPLE WHERE ORDER IS EVERYTHING
#     An account starts at zero. Two events happen:
#         deposit 500, then withdraw 300   -> balance never goes negative. Fine.
#         withdraw 300, then deposit 500   -> balance hits -300. OVERDRAFT.
#     Identical events. Identical totals. Opposite outcomes.
#     A bag-of-words model literally CANNOT tell these apart — it sees the same
#     two numbers either way. This is not a matter of needing more data. It is
#     mathematically impossible for it.
#
#  WHAT IS AN RNN?
#     A Recurrent Neural Network reads a sequence ONE STEP AT A TIME and keeps a
#     running memory, called the HIDDEN STATE, between steps.
#     Think of a bank teller processing transactions in order, keeping the
#     running balance on a notepad. Each new transaction updates the notepad.
#     The notepad is the hidden state. That memory is the whole invention.
#
#  ABOUT THIS FILE
#     We build the overdraft dataset, prove a bag-of-words model cannot possibly
#     solve it, then train an RNN on the same data and watch it succeed. Finally
#     we expose the RNN's own weakness — the one that leads to file 04.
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
tf.get_logger().setLevel("ERROR")                      # silence the last chatty logger

from sklearn.linear_model import LogisticRegression    # a bag-of-words style model, for comparison
from observability import observe            # our one-line tracing helper (from Day 1)

np.random.seed(42)                                     # fixed randomness so your results match these notes
tf.random.set_seed(42)                                 # same for TensorFlow


# ------------------------------------------------------------------------------
#  PART 1 — Building the overdraft dataset
# ------------------------------------------------------------------------------
#  Each example is a short sequence of transactions on an account starting at 0.
#  The label answers one question: did the balance EVER go below zero?
# ------------------------------------------------------------------------------
print("\n1) THE OVERDRAFT DATASET")                    # heading

SEQ_LENGTH = 6                                         # how many transactions per account
N_SAMPLES = 3000                                       # how many accounts to simulate


def make_dataset(n_samples, seq_length):               # build sequences and their overdraft labels
    sequences = np.random.choice(                      # pick random transaction amounts
        [-300, -200, -100, 100, 200, 300],             # withdrawals are negative, deposits positive
        size=(n_samples, seq_length),                  # one row per account
    )
    running = np.cumsum(sequences, axis=1)             # the running balance after each transaction
    labels = (running.min(axis=1) < 0).astype(int)     # 1 if the balance EVER dipped below zero
    return sequences, labels                           # hand back both


X_seq, y = make_dataset(N_SAMPLES, SEQ_LENGTH)         # the training data
print(f"   simulated {N_SAMPLES} accounts, {SEQ_LENGTH} transactions each")   # the size
print(f"   overdrawn: {y.mean():.0%} of accounts")     # how balanced the labels are

print("\n   two example accounts:")                    # heading
for i in [0, 1]:                                       # show the first two
    balance = np.cumsum(X_seq[i])                      # the running balance
    print(f"      transactions: {list(X_seq[i])}")     # the sequence of events
    print(f"      balance after each: {list(balance)}")   # how the balance moved
    print(f"      ever negative? {'YES - overdraft' if y[i] else 'no'}\n")   # the label


# ------------------------------------------------------------------------------
#  PART 2 — PROOF that a bag-of-words model cannot do this
# ------------------------------------------------------------------------------
#  A bag-of-words model sees only WHICH events happened, not their order. We can
#  simulate that exactly by sorting each sequence — sorting destroys order while
#  keeping the multiset of events perfectly intact.
# ------------------------------------------------------------------------------
print("\n2) WHY BAG-OF-WORDS CANNOT WIN HERE")         # heading

X_bag = np.sort(X_seq, axis=1)                         # sort each row: same events, order destroyed

print("   the same account, with and without order:")   # heading
print(f"      in order : {list(X_seq[0])}")            # the real sequence
print(f"      sorted   : {list(X_bag[0])}   <- what a bag-of-words model effectively sees")   # order gone

#  Find two accounts with identical event multisets but different labels.
lookup = {}                                            # remember the first label seen for each sorted pattern
clash = None                                           # will hold a contradictory pair once we find one
for i in range(N_SAMPLES):                             # scan the dataset
    key = tuple(X_bag[i])                              # the order-free signature of this account
    if key in lookup and lookup[key][1] != y[i]:       # same events, different outcome
        clash = (lookup[key][0], i)                    # remember both accounts
        break                                          # one example is enough
    lookup.setdefault(key, (i, y[i]))                  # otherwise record it

if clash:                                              # we found a contradiction
    a, b = clash                                       # the two account numbers
    print("\n   HERE IS THE PROOF — two accounts with the SAME transactions:")   # heading
    print(f"      account A order: {list(X_seq[a])}  -> {'overdraft' if y[a] else 'fine'}")   # first account
    print(f"      account B order: {list(X_seq[b])}  -> {'overdraft' if y[b] else 'fine'}")   # second account
    print(f"      both sorted to : {list(X_bag[a])}")   # identical without order
    print("\n   >> Identical inputs, opposite answers. No bag-of-words model can")   # the impossibility
    print("      separate these, no matter how big or how well trained.")            # not a data problem

bag_model = LogisticRegression(max_iter=1000)          # a classic order-blind model
bag_model.fit(X_bag, y)                                # train it on the order-free version
bag_accuracy = bag_model.score(X_bag, y)               # score it

print(f"\n   bag-of-words model accuracy: {bag_accuracy:.0%}")   # its ceiling
print("   >> It has seen every account and still cannot get them all right.")   # even on training data


# ------------------------------------------------------------------------------
#  PART 3 — An RNN reads the sequence in order
# ------------------------------------------------------------------------------
print("\n3) TRAINING AN RNN")                          # heading

X_rnn = (X_seq / 300.0).reshape(N_SAMPLES, SEQ_LENGTH, 1)   # scale to roughly -1..1, one number per step

np.random.seed(42)                                     # re-fix randomness before building
tf.random.set_seed(42)                                 # so results are reproducible

rnn = tf.keras.Sequential([                            # a stack of layers
    tf.keras.layers.Input(shape=(SEQ_LENGTH, 1)),      # a sequence of 6 steps, 1 number each
    tf.keras.layers.SimpleRNN(16),                     # reads step by step, keeping a memory of 16 numbers
    tf.keras.layers.Dense(1, activation="sigmoid"),    # final answer: probability of overdraft
])
rnn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])   # how it learns

print("   the model reads ONE transaction at a time, keeping a running memory")   # what makes it different
print(f"   numbers being learned: {rnn.count_params():,}")   # the parameter count

with observe("train rnn on overdraft task", samples=N_SAMPLES) as step:   # record this step
    history = rnn.fit(X_rnn, y, epochs=25, batch_size=32, verbose=0)   # train it
    step.result(final_accuracy=round(float(history.history["accuracy"][-1]), 3))

print(f"\n   {'EPOCH':<9}{'LOSS':<12}{'ACCURACY'}")    # column titles
print("   " + "-" * 32)                                # a divider line
for e in [0, 6, 12, 18, 24]:                           # five snapshots
    print(f"   {e + 1:<9}{history.history['loss'][e]:<12.4f}{history.history['accuracy'][e]:.0%}")   # the row

rnn_accuracy = history.history["accuracy"][-1]         # its final accuracy


# ------------------------------------------------------------------------------
#  PART 4 — The verdict
# ------------------------------------------------------------------------------
print("\n4) ORDER-BLIND vs ORDER-AWARE")               # heading
print(f"   {'MODEL':<32}{'ACCURACY'}")                 # column titles
print("   " + "-" * 44)                                # a divider line
print(f"   {'bag of words (order-blind)':<32}{bag_accuracy:.0%}")   # the old approach
print(f"   {'RNN (reads in order)':<32}{rnn_accuracy:.0%}")         # the new approach

print("\n   >> The RNN wins because it can do something the other cannot:")   # why it wins
print("      carry information forward from step to step.")                   # the hidden state
print("   >> The hidden state is doing exactly what a teller's notepad does —")   # the analogy again
print("      tracking the running balance as each transaction arrives.")          # made concrete


# ------------------------------------------------------------------------------
#  PART 5 — Testing it on hand-made cases
# ------------------------------------------------------------------------------
print("\n5) THE ORDER TEST")                           # heading

pair = np.array([                                      # the exact example from the file header
    [100, 200, -300, 100, 100, 100],                   # deposits first, then a withdrawal: safe
    [-300, 100, 200, 100, 100, 100],                   # withdrawal first: instant overdraft
])
pair_scaled = (pair / 300.0).reshape(2, SEQ_LENGTH, 1)   # scale it the same way as training
guesses = rnn.predict(pair_scaled, verbose=0).flatten()   # ask the RNN

for row, guess in zip(pair, guesses):                  # show each case
    truth = "OVERDRAFT" if np.cumsum(row).min() < 0 else "fine"   # the real answer
    said = "OVERDRAFT" if guess > 0.5 else "fine"      # what the RNN said
    mark = "correct" if truth == said else "WRONG"     # did it agree?
    print(f"   {str(list(row)):<40} truth {truth:<10} RNN says {said:<10} {mark}")   # the comparison

print("\n   >> Same six numbers in both rows. Only the order differs.")   # the crucial point
print("   >> A bag-of-words model would give the identical answer to both.")   # the contrast


# ------------------------------------------------------------------------------
#  PART 6 — The RNN's own weakness
# ------------------------------------------------------------------------------
print("\n6) WHERE RNNs BREAK DOWN")                    # heading

print("   Two serious problems, and both get worse as sequences get longer:\n")   # the preview

print("     1. FORGETTING (the vanishing gradient problem)")   # problem one
print("        The memory is overwritten a little at every step. After 50 steps")   # what happens
print("        the influence of step 1 has faded to almost nothing. For a 500-word")   # the practical effect
print("        document, the beginning is simply gone by the time you reach the end.")   # concrete
print("        >> File 04 introduces the LSTM, which was designed to fix this.\n")   # where it is addressed

print("     2. NO PARALLEL PROCESSING (the fatal one)")   # problem two
print("        Step 5 cannot be computed until step 4 is finished, which needs")   # the dependency chain
print("        step 3, and so on. The maths is inherently sequential.")            # why it is slow
print("        Modern GPUs get their speed from doing thousands of calculations")   # what hardware wants
print("        AT ONCE, and an RNN structurally cannot use that.")                  # the mismatch
print("        Training on internet-scale text would take years.")                  # the consequence

print("\n   >> Problem 1 was patched by the LSTM (file 04).")   # the partial fix
print("   >> Problem 2 could not be patched — it is baked into the design.")   # the fundamental issue
print("   >> Solving it required abandoning sequential reading entirely.")     # the radical step
print("      That solution is the TRANSFORMER, and it starts in file 06.")     # the handover


# ==============================================================================
#  KEY TAKEAWAY
#     An RNN reads a sequence step by step, carrying a hidden state — a memory —
#     from each step to the next. That memory is what lets it use word ORDER.
#     Some problems are mathematically impossible without order: we proved it by
#     finding two accounts with identical transactions and opposite outcomes.
#     RNNs have two flaws: they forget long-range information, and they cannot be
#     parallelised — which makes training at internet scale impossible.
#     WHERE THIS GOES
#       file 04  LSTM — a better memory, fixing the forgetting
#       file 06  the transformer — drops sequential reading altogether
#       file 07  attention — how it looks at all positions at once instead
# ==============================================================================

# -> two accounts with identical transactions get opposite labels, proving
#    order-blind models cannot solve this even in principle
# -> the bag-of-words model plateaus below 100% on its own training data
# -> the RNN reads in order and scores far higher
# -> "deposit then withdraw" and "withdraw then deposit" are told apart correctly
