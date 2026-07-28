# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 03 — RNNs AND SEQUENCE MODELS
# ============================================================================
#
#  THE PROBLEM WITH EVERYTHING SO FAR
#     Every model up to now has been ORDER-BLIND. Day 1 file 07 proved it:
#     "the bank rejected the customer" and "the customer rejected the bank"
#     produce identical rows of numbers. File 02's network had the same flaw,
#     because it was fed the same bag of words.
#
#  WHY THAT MATTERS TO A BANK — A CLEARER EXAMPLE THAN WORDS
#     Take an account with six transactions: -300, -200, -100, +100, +200,
#     +300. Did it ever go overdrawn?
#       Withdrawals first : -300, -500, -600 ... yes, badly overdrawn.
#       Deposits first    : +300, +500, +600 ... never below zero.
#     SAME six amounts. Opposite answers. Only the ORDER differs.
#     No order-blind model can ever tell these apart — and we prove that
#     below rather than just assert it.
#
#  WHAT AN RNN DOES DIFFERENTLY
#     It reads one step at a time and keeps a MEMORY of what it has seen.
#     Step 1 updates the memory, step 2 updates it again, and so on. Because
#     the memory carries forward, order finally matters.
#
#  ABOUT THIS FILE
#     Build the overdraft dataset, PROVE an order-blind model cannot solve it,
#     then train an RNN on the same data and watch it succeed.
#
#  DATA: from lesson_data.py in this folder.
# ============================================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression

from lesson_data import make_overdraft_data   # the account simulator

tf.get_logger().setLevel("ERROR")

X_seq, y = make_overdraft_data()           # 3000 accounts, 6 transactions each
N, STEPS = X_seq.shape


# ----------------------------------------------------------------------------
#  PART 1 — The dataset
# ----------------------------------------------------------------------------
print("\n1) THE OVERDRAFT DATASET")
print(f"   {N} accounts, {STEPS} transactions each")
print(f"   went overdrawn: {y.mean():.0%}")
for i in [0, 1]:
    print(f"   account {i}: {list(X_seq[i])}")
    print(f"      running balance: {list(np.cumsum(X_seq[i]))}")
    print(f"      overdrawn? {'YES' if y[i] else 'no'}")


# ----------------------------------------------------------------------------
#  PART 2 — PROOF that an order-blind model cannot win
# ----------------------------------------------------------------------------
#  Sorting each row destroys the order while keeping every amount. That is
#  exactly what a bag-of-words model effectively sees.
X_bag = np.sort(X_seq, axis=1)

print("\n2) WHY ORDER-BLIND MODELS CANNOT WIN")
print(f"   in order: {list(X_seq[0])}")
print(f"   sorted  : {list(X_bag[0])}   <- what an order-blind model sees")

#  Now find two accounts with identical amounts but opposite outcomes.
seen, clash = {}, None
for i in range(N):
    key = tuple(X_bag[i])                  # the order-free signature
    if key in seen and seen[key][1] != y[i]:
        clash = (seen[key][0], i)          # same amounts, different answer
        break
    seen.setdefault(key, (i, y[i]))

if clash:
    a, b = clash
    print("\n   PROOF — two accounts with the SAME six amounts:")
    print(f"      A: {list(X_seq[a])} -> {'overdraft' if y[a] else 'fine'}")
    print(f"      B: {list(X_seq[b])} -> {'overdraft' if y[b] else 'fine'}")
    print(f"      both sort to {list(X_bag[a])}")

#  Identical inputs, opposite answers. No order-blind model can separate
#  these, no matter how big or how well trained. This is not a data problem
#  or a tuning problem — it is impossible by construction.

blind = LogisticRegression(max_iter=1000).fit(X_bag, y)
print(f"\n   order-blind accuracy: {blind.score(X_bag, y):.0%}")
print("   >> and that is on data it has already SEEN — its hard ceiling")


# ----------------------------------------------------------------------------
#  PART 3 — An RNN on the same data
# ----------------------------------------------------------------------------
X_rnn = (X_seq / 300.0).reshape(N, STEPS, 1)   # scale to about -1..1
np.random.seed(42)
tf.random.set_seed(42)

rnn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(STEPS, 1)),   # 6 steps, one number each
    tf.keras.layers.SimpleRNN(16),             # reads step by step, keeps a memory
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
rnn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = rnn.fit(X_rnn, y, epochs=25, batch_size=32, verbose=0)

print(f"\n3) THE RNN ({rnn.count_params():,} numbers)")
print(f"   {'EPOCH':<9}{'LOSS':<12}ACCURACY")
for epoch in [0, 8, 16, 24]:
    print(f"   {epoch + 1:<9}{history.history['loss'][epoch]:<12.4f}"
          f"{history.history['accuracy'][epoch]:.0%}")

print(f"\n   order-blind model : {blind.score(X_bag, y):.0%}")
print(f"   RNN               : {history.history['accuracy'][-1]:.0%}")

#  The RNN clears the ceiling the order-blind model could never reach, and it
#  does so with far FEWER numbers. It is not more powerful in any general
#  sense — it simply has the right shape for the problem. It reads the
#  transactions in order and keeps a running memory, which is exactly what
#  "did the balance ever dip below zero?" requires.


# ----------------------------------------------------------------------------
#  PART 4 — Where RNNs break
# ----------------------------------------------------------------------------
print("\n4) THE LIMITS")
for headline, detail in [
    ("They forget",
     "the memory is overwritten at every step, so by step 50 the first step "
     "has all but vanished. Six steps is easy; a 500-word document is not."),
    ("They cannot be parallelised",
     "step 2 needs the result of step 1, so a 500-step sequence takes 500 "
     "sequential operations. This is what caps training speed."),
    ("Long-range links are lost",
     "'The customer who opened an account in Mumbai in 2019 ... wants to "
     "close IT' — linking 'it' back to 'account' needs memory across 20 words."),
]:
    print(f"   {headline}")
    print(f"      {detail}")

#  The first problem is what LSTMs were invented to fix — file 04.
#  The second is what the transformer fixed, and it is the bigger of the two:
#  removing the sequential bottleneck is what made today's models possible.


# ============================================================================
#  KEY TAKEAWAY
#     An RNN reads one step at a time and carries a memory forward, so ORDER
#     finally matters. We proved an order-blind model cannot solve the
#     overdraft task at all, then solved it with fewer numbers.
#     THE CEILING: the memory fades over long sequences, and the step-by-step
#     reading cannot be parallelised. Files 04 and 06 deal with each in turn.
# ============================================================================

# -> two accounts with identical amounts have opposite answers, so an
#    order-blind model is beaten before it starts
# -> the RNN clears that ceiling using far fewer numbers
# -> its memory fades over long sequences, and it cannot be parallelised
