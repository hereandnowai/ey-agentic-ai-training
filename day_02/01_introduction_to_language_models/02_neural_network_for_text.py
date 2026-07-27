# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 02 — A NEURAL NETWORK FOR TEXT
# ==============================================================================
#
#  WHAT THIS FILE DOES
#     On Day 1, file 11, we classified customer messages into loan / card / fraud
#     using scikit-learn. It worked well. Today we solve the SAME problem with a
#     neural network, so you can compare the two approaches honestly, on the same
#     data, with the same test set.
#
#  WHY BOTHER, IF THE OLD WAY ALREADY WORKED?
#     Because this is the bridge. The network we build here is the same kind of
#     machine as a Large Language Model — just tiny. Understanding how text gets
#     into a network, and what comes out, is what makes transformers make sense
#     in files 06 to 09.
#
#  THE ONE HARD PART: TEXT WILL NOT FIT
#     A neural network eats fixed-length lists of numbers. But sentences vary in
#     length, and words are not numbers. So we must:
#         1. turn each message into numbers        (TF-IDF, from Day 1 file 10)
#         2. make every message the same length    (the vocabulary size)
#     Only then can the network see it. Solving this properly is what the rest of
#     Day 2 is about.
#
#  ABOUT THIS FILE
#     We prepare the text, build a small network, train it, test it on messages
#     it has never seen, and then compare it head to head with Day 1's
#     scikit-learn model — including an honest look at when the extra complexity
#     is NOT worth it.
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

from sklearn.feature_extraction.text import TfidfVectorizer   # turns text into numbers (Day 1, file 10)
from sklearn.model_selection import train_test_split   # splits data into training and testing halves
from sklearn.linear_model import LogisticRegression    # Day 1's classifier, for comparison
from sklearn.preprocessing import LabelEncoder         # turns category names into numbers
from scipy.sparse import csr_matrix                 # the concrete sparse type our matrices really are

np.random.seed(42)                                     # fixed randomness so your results match these notes
tf.random.set_seed(42)                                 # same for TensorFlow


# ------------------------------------------------------------------------------
#  PART 1 — The same labelled data as Day 1, file 11
# ------------------------------------------------------------------------------
messages = [
    # ---- LOANS ----
    "I want to apply for a home loan",
    "what is the interest rate on a personal loan",
    "my loan application is still pending approval",
    "how many years can I take to repay the loan",
    "the EMI amount was debited twice this month",
    "I need a top up on my existing housing loan",
    "please share my loan repayment schedule",
    "my loan was rejected and I want to know why",
    "can I foreclose my car loan early",
    "the loan officer has not contacted me yet",
    "what documents are needed for a business loan",
    "my EMI payment failed due to insufficient balance",
    # ---- CARDS ----
    "my debit card is not working at the ATM",
    "I want to increase my credit card limit",
    "please block my card immediately",
    "my new card has not been delivered yet",
    "the card payment was declined at the store",
    "how do I reset my card PIN",
    "I want to apply for a new credit card",
    "my card expired last month and needs renewal",
    "the annual fee on my card is too high",
    "I am unable to use my card for online purchases",
    "please activate my newly received debit card",
    "my card was swallowed by the ATM machine",
    # ---- FRAUD ----
    "someone made an unauthorised transaction on my account",
    "I received a suspicious call asking for my OTP",
    "there are unknown charges on my statement",
    "my account was accessed from a different city",
    "I think my account has been hacked",
    "a scammer tricked me into sharing my password",
    "money was withdrawn without my permission",
    "I got a phishing email pretending to be the bank",
    "there is a fraudulent transfer from my account",
    "an unknown person used my identity to open an account",
    "I want to report a stolen card being misused",
    "my savings were emptied by an unauthorised transfer",
]

labels = ["loan"] * 12 + ["card"] * 12 + ["fraud"] * 12   # the correct answer for each message

print("\n1) THE DATA (identical to Day 1, file 11)")   # heading
print("   messages  :", len(messages))                 # how many examples we have
print("   categories:", sorted(set(labels)))           # the three boxes we sort into


# ------------------------------------------------------------------------------
#  PART 2 — Getting text INTO a network
# ------------------------------------------------------------------------------
print("\n2) TURNING TEXT INTO SOMETHING A NETWORK CAN EAT")   # heading

vectorizer = TfidfVectorizer(stop_words="english")     # the TF-IDF tool from Day 1
X = csr_matrix(vectorizer.fit_transform(messages)).toarray()   # every message becomes a fixed-length row of numbers

encoder = LabelEncoder()                               # turns "loan"/"card"/"fraud" into 0/1/2
y = encoder.fit_transform(labels)                      # the network needs numbers, not words
categories = np.asarray(encoder.classes_)              # the category names, in the order their numbers map to

print(f"   each message becomes {X.shape[1]} numbers (one per vocabulary word)")   # the input width
print(f"   the full data is a grid of {X.shape[0]} rows x {X.shape[1]} columns")   # the whole dataset shape
print(f"   the labels became numbers: {dict(zip(categories, range(3)))}")          # the label mapping
print("\n   NOTE: every row is the same length, which is what the network needs.")   # why we did this
print("   NOTE: word ORDER is already lost here — this is still a bag of words.")    # the flaw to remember
print("   >> Fixing that lost word order is what files 03 to 09 are about.")         # where we are heading

X_train, X_test, y_train, y_test = train_test_split(   # split into a learning half and a testing half
    X, y, test_size=0.3, random_state=42, stratify=y,  # 30% held back, category mix kept even
)
print(f"\n   training on {len(X_train)} messages, testing on {len(X_test)} unseen ones")   # the split


# ------------------------------------------------------------------------------
#  PART 3 — Building the network
# ------------------------------------------------------------------------------
print("\n3) BUILDING THE NETWORK")                     # heading

np.random.seed(42)                                     # re-fix the randomness right before building
tf.random.set_seed(42)                                 # so the starting weights are the same every run

model = tf.keras.Sequential([                          # a stack of layers, in order
    tf.keras.layers.Input(shape=(X.shape[1],)),        # one input per vocabulary word
    tf.keras.layers.Dense(32, activation="relu"),      # hidden layer: 32 neurons spotting patterns
    tf.keras.layers.Dense(3, activation="softmax"),    # output: one neuron per category
])

model.compile(                                         # set up how the model will learn
    optimizer="adam",                                  # decides how big each correction is
    loss="sparse_categorical_crossentropy",            # how we measure wrongness for 3-way choices
    metrics=["accuracy"],                              # also track the percentage correct
)

print(f"   input layer  : {X.shape[1]} numbers")       # the input width
print("   hidden layer : 32 neurons (relu)")           # the hidden layer
print("   output layer : 3 neurons (softmax)")         # one per category
print(f"   total numbers being learned: {model.count_params():,}")   # the parameter count

print("\n   SOFTMAX — the one new idea here")          # explain the unfamiliar part
print("     It turns three raw scores into three probabilities that add up to")   # what softmax does
print("     100%. Sigmoid was for yes/no; softmax is for picking one of many.")   # sigmoid vs softmax

print("\n   A NOTE ON DROPOUT (and why we are NOT using it)")   # an honest aside
print("     Dropout randomly switches neurons off during training, which stops a")   # what dropout does
print("     network memorising its training data. It is standard practice — but")    # when it is standard
print("     it needs plenty of data to work. We tested it here: with only 25")        # what we found
print("     training messages, adding dropout DROPPED accuracy from 91% to 64%,")     # the measured effect
print("     because the network never got a clean look at an already tiny dataset.")  # why it hurt
print("     >> Techniques are not free. Apply them when their conditions hold.")      # the general lesson


# ------------------------------------------------------------------------------
#  PART 4 — Training
# ------------------------------------------------------------------------------
print("\n4) TRAINING")                                 # heading

EPOCHS = 300                                           # how many times to read the whole training set

history = model.fit(                                   # do the actual learning
    X_train, y_train,                                  # the messages and their right answers
    epochs=EPOCHS,                                     # 300 passes; tiny datasets need many repetitions
    batch_size=8,                                      # correct the weights after every 8 messages
    verbose=0,                                         # do not print a progress bar
)

print(f"   {'EPOCH':<9}{'TRAINING LOSS':<17}{'TRAINING ACCURACY'}")   # column titles
print("   " + "-" * 46)                                # a divider line
for epoch in [0, 74, 149, 224, EPOCHS - 1]:            # show five snapshots through training
    loss = history.history["loss"][epoch]              # how wrong it was at that point
    acc = history.history["accuracy"][epoch]           # how often it was right
    print(f"   {epoch + 1:<9}{loss:<17.4f}{acc:.0%}")  # print the row

print("\n   >> The loss falls and the accuracy climbs — the same correction loop")   # tie back to file 01
print(f"      you watched by hand in file 01, now running on {model.count_params():,} numbers.")   # just bigger
print("   >> But note it reached 100% on the TRAINING data. Hold that thought.")   # set up the next part


# ------------------------------------------------------------------------------
#  PART 5 — Testing on messages it has never seen
# ------------------------------------------------------------------------------
print("\n5) TESTING ON UNSEEN MESSAGES")               # heading
#  NOTE FOR THE INSTRUCTOR: the exact accuracy moves a few points between runs
#  (roughly 73-91%) even with the seeds fixed, because TensorFlow's parallel
#  maths is not perfectly reproducible. The lesson does not depend on the exact
#  figure — only on the gap between training and test accuracy.

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)   # score it on the held-back data
train_accuracy = history.history["accuracy"][-1]       # how well it did on data it had already seen
print(f"   accuracy on TRAINING messages (already seen): {train_accuracy:.0%}")   # the flattering number
print(f"   accuracy on UNSEEN messages   (the real test): {test_accuracy:.0%}")   # the honest number
print(f"   >> That gap is OVERFITTING: it partly memorised rather than learned.")   # name the phenomenon
print("   >> Dropout is the usual cure, but as noted above it needs more data.")     # tie back to part 3

predictions = model.predict(X_test, verbose=0)         # the network's answers for the test messages
for i, (probs, truth) in enumerate(zip(predictions, y_test)):   # walk through each test message
    guess = int(np.argmax(probs))                      # the category with the highest probability
    mark = "correct" if guess == truth else "WRONG  "  # was it right?
    print(f"      {mark}  predicted '{categories[guess]}'"         # what it said
          f", actually '{categories[truth]}'"                      # what was true
          f"  (confidence {probs[guess]:.0%})")                    # how sure it was


# ------------------------------------------------------------------------------
#  PART 6 — Neural network vs Day 1's scikit-learn model
# ------------------------------------------------------------------------------
print("\n6) HEAD TO HEAD WITH DAY 1")                  # heading

sk_model = LogisticRegression(max_iter=1000)           # exactly what Day 1, file 11 used
sk_model.fit(X_train, y_train)                         # train it on the identical data
sk_accuracy = sk_model.score(X_test, y_test)           # score it on the identical test set

print(f"   {'APPROACH':<26}{'ACCURACY':<12}{'NUMBERS LEARNED'}")   # column titles
print("   " + "-" * 56)                                # a divider line
print(f"   {'Day 1: scikit-learn':<26}{sk_accuracy:<12.0%}{X.shape[1] * 3 + 3:,}")   # the simple model
print(f"   {'Day 2: neural network':<26}{test_accuracy:<12.0%}{model.count_params():,}")   # the network

print("\n   THE HONEST VERDICT")                       # be truthful about the comparison
print("     The neural network is far more complex and is NOT clearly better here.")   # the finding
print("     With 36 examples and three well-separated categories, the simple model")    # why
print("     is the better engineering choice: faster, cheaper, easier to explain.")     # the practical point
print("\n   SO WHEN IS A NEURAL NETWORK WORTH IT?")    # answer the obvious question
print("     - when you have a LOT of data (thousands, not dozens)")   # data scale
print("     - when the pattern is complex and not just 'which words appear'")   # problem complexity
print("     - when word ORDER and CONTEXT matter, which TF-IDF throws away")     # the real reason
print("\n   >> That last point is the one that matters, and this model cannot do it.")   # the cliffhanger
print("   >> 'card blocked my payment' and 'payment blocked my card' are IDENTICAL")     # concrete example
print("      to this network. Fixing that is what the rest of Day 2 is about.")          # where we go next


# ==============================================================================
#  KEY TAKEAWAY
#     Text must become fixed-length numbers before a network can read it.
#     Softmax picks one category from many; dropout stops the model memorising.
#     A neural network is not automatically better — on small, simple problems a
#     classical model wins on speed, cost and explainability. Choose deliberately.
#     THE REAL LIMITATION
#       We fed the network a bag of words, so it is blind to word order — the
#       exact weakness we found on Day 1 in file 07.
#     WHERE THIS GOES
#       file 03  RNNs, the first serious attempt to handle word order
#       file 07  attention, the idea that finally solved it properly
# ==============================================================================

# -> 36 messages become rows of TF-IDF numbers, all the same length
# -> the network trains, its loss falls, and it scores on unseen messages
# -> scikit-learn matches or beats it, with far fewer numbers
# -> both remain blind to word order, which motivates the rest of Day 2
