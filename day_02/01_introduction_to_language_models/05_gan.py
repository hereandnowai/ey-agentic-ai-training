# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 05 — GANs
# ==============================================================================
#
#  WHY A FILE ABOUT GANs IN A LANGUAGE COURSE?
#     Because GANs answered a question that every generative system must answer:
#     how do you train a model to CREATE something, when there is no single right
#     answer to compare against?
#     Classifying is easy to score — the message was fraud or it was not. But if
#     a model invents a synthetic customer record, what is the "correct" record?
#     There isn't one. GANs solved that with an idea worth knowing.
#
#  THE IDEA: TWO NETWORKS FIGHTING
#     GAN = Generative Adversarial Network. It is two networks with opposing jobs:
#
#       THE GENERATOR      a forger. Takes random noise, produces fake data,
#                          and tries to fool the other network.
#       THE DISCRIMINATOR  a detective. Sees real and fake examples mixed
#                          together and tries to tell which is which.
#
#     They train against each other. Every time the detective gets better, the
#     forger is forced to improve. Every time the forger improves, the detective
#     must sharpen up. Neither is ever told what "good" looks like directly —
#     the pressure comes entirely from the opponent.
#     That is what "adversarial" means, and it is the whole trick.
#
#  WHERE THIS MATTERS IN BANKING
#     SYNTHETIC DATA is the big one. Real customer data cannot leave the bank,
#     but a model trained on it can generate realistic fake records for testing,
#     for sharing with vendors, or for balancing a fraud dataset where genuine
#     fraud cases are rare. GANs are one of the standard ways to produce it.
#
#  WHY GANs DID NOT TAKE OVER TEXT
#     Text is made of discrete tokens — you cannot nudge the word "loan" 3%
#     towards "mortgage". Images are continuous (a pixel can shift slightly), and
#     that is why GANs conquered images but never language. Language went a
#     different route, which files 06 to 09 cover.
#
#  ABOUT THIS FILE
#     We train a real, tiny GAN to forge one thing: the distribution of monthly
#     transaction amounts in a bank. You will watch the forger start from noise
#     and gradually learn the shape of real customer spending.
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
#  PART 1 — The real data we want to forge
# ------------------------------------------------------------------------------
print("\n1) THE REAL DATA")                            # heading

REAL_MEAN = 4.0                                        # real customers average about 4 (thousand) per month
REAL_SPREAD = 1.2                                      # with this much variation around it


def real_samples(n):                                   # draw n genuine transaction amounts
    return np.random.normal(REAL_MEAN, REAL_SPREAD, size=(n, 1))   # a normal bell curve


real_batch = real_samples(2000)                        # a big sample so we can describe it
print(f"   real monthly spend: average {real_batch.mean():.2f}k, spread {real_batch.std():.2f}k")   # its shape
print("   the GAN is never told these two numbers.")   # the important constraint
print("   It must discover the shape purely by being caught out.")   # how it will learn


# ------------------------------------------------------------------------------
#  PART 2 — Building the forger and the detective
# ------------------------------------------------------------------------------
print("\n2) THE TWO NETWORKS")                         # heading

NOISE_SIZE = 8                                         # how many random numbers the forger starts from

generator = tf.keras.Sequential([                      # THE FORGER
    tf.keras.layers.Input(shape=(NOISE_SIZE,)),        # starts from pure random noise
    tf.keras.layers.Dense(16, activation="relu"),      # a hidden layer to shape it
    tf.keras.layers.Dense(1),                          # outputs one fake transaction amount
], name="generator")

discriminator = tf.keras.Sequential([                  # THE DETECTIVE
    tf.keras.layers.Input(shape=(1,)),                 # sees one amount at a time
    tf.keras.layers.Dense(16, activation="relu"),      # a hidden layer to judge it
    tf.keras.layers.Dense(1, activation="sigmoid"),    # outputs: probability this is REAL
], name="discriminator")

print(f"   generator     : {NOISE_SIZE} random numbers -> 1 fake amount   "   # describe the forger
      f"({generator.count_params()} parameters)")      # its size
print(f"   discriminator : 1 amount -> probability it is real       "         # describe the detective
      f"({discriminator.count_params()} parameters)")  # its size

d_optimizer = tf.keras.optimizers.Adam(0.001)          # the detective's learning algorithm
g_optimizer = tf.keras.optimizers.Adam(0.001)          # the forger's learning algorithm
loss_fn = tf.keras.losses.BinaryCrossentropy()         # how we score right and wrong for both


# ------------------------------------------------------------------------------
#  PART 3 — The training duel
# ------------------------------------------------------------------------------
#  One round has two halves:
#     1. show the detective real AND fake amounts; reward it for telling them apart
#     2. let the forger try again; reward it for whatever the detective believes
#  Notice the forger is never shown a real amount. It only ever learns from
#  whether the detective was fooled.
# ------------------------------------------------------------------------------
print("\n3) THE TRAINING DUEL")                        # heading

BATCH = 64                                             # how many amounts per round
ROUNDS = 3000                                          # how many rounds to fight


@tf.function                                           # compiles this into fast TensorFlow code
def train_round():                                     # play one full round of the duel
    # ---- half 1: train the detective -----------------------------------------
    real = tf.random.normal((BATCH, 1), REAL_MEAN, REAL_SPREAD)   # genuine amounts
    noise = tf.random.normal((BATCH, NOISE_SIZE))      # random seed for the forger
    fake = generator(noise, training=False)            # the forger's current attempts

    with tf.GradientTape() as tape:                    # watch the detective's calculations
        real_guess = discriminator(real, training=True)   # what it says about genuine amounts
        fake_guess = discriminator(fake, training=True)   # what it says about forgeries
        d_loss = (loss_fn(tf.ones_like(real_guess), real_guess)      # it should say 1 for real
                  + loss_fn(tf.zeros_like(fake_guess), fake_guess))  # and 0 for fake
    grads = tape.gradient(d_loss, discriminator.trainable_variables)   # how to improve it
    d_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))   # apply the correction

    # ---- half 2: train the forger --------------------------------------------
    noise = tf.random.normal((BATCH, NOISE_SIZE))      # a fresh batch of random seeds
    with tf.GradientTape() as tape:                    # watch the forger's calculations
        fake = generator(noise, training=True)         # make new forgeries
        judged = discriminator(fake, training=False)   # see what the detective thinks
        g_loss = loss_fn(tf.ones_like(judged), judged)   # the forger WANTS the detective to say "real"
    grads = tape.gradient(g_loss, generator.trainable_variables)   # how to improve the forger
    g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))   # apply the correction

    return d_loss, g_loss                              # hand back both scores


print(f"   {'ROUND':<9}{'FAKE AVERAGE':<16}{'FAKE SPREAD':<15}{'HOW IT IS DOING'}")   # column titles
print("   " + "-" * 62)                                # a divider line

with observe("gan training duel", rounds=ROUNDS) as _step:   # record the whole duel
    for round_number in range(ROUNDS + 1):                 # fight for the requested number of rounds
        train_round()                                      # one round of the duel

        if round_number % 600 == 0:                        # report every 600 rounds
            sample = generator(tf.random.normal((1000, NOISE_SIZE)), training=False).numpy()   # 1000 forgeries
            gap = abs(sample.mean() - REAL_MEAN)           # how far the forger's average is from the truth
            verdict = ("still random" if gap > 2.0         # a plain-language reading of progress
                       else "getting closer" if gap > 0.5
                       else "convincing")
            print(f"   {round_number:<9}{sample.mean():<16.2f}{sample.std():<15.2f}{verdict}")   # print the row


# ------------------------------------------------------------------------------
#  PART 4 — How good is the forgery?
# ------------------------------------------------------------------------------
print("\n4) COMPARING THE FORGERY WITH REALITY")       # heading

fakes = generator(tf.random.normal((2000, NOISE_SIZE)), training=False).numpy()   # a big batch of forgeries

print(f"   {'':<14}{'AVERAGE':<12}{'SPREAD':<12}{'LOWEST':<11}{'HIGHEST'}")   # column titles
print("   " + "-" * 56)                                # a divider line
print(f"   {'real data':<14}{real_batch.mean():<12.2f}{real_batch.std():<12.2f}"   # the genuine numbers
      f"{real_batch.min():<11.2f}{real_batch.max():.2f}")
print(f"   {'GAN forgery':<14}{fakes.mean():<12.2f}{fakes.std():<12.2f}"          # the forged numbers
      f"{fakes.min():<11.2f}{fakes.max():.2f}")

print("\n   a simple histogram, real vs forged:")      # heading
edges = np.linspace(0, 8, 9)                           # bucket boundaries from 0 to 8
real_counts, _ = np.histogram(real_batch, bins=edges)  # how many real amounts fall in each bucket
fake_counts, _ = np.histogram(fakes, bins=edges)       # the same for the forgeries

for i in range(len(edges) - 1):                        # draw one row per bucket
    label = f"{edges[i]:.0f}-{edges[i+1]:.0f}k"        # the bucket range
    real_bar = "#" * int(real_counts[i] / 25)          # a bar for the real data
    fake_bar = "#" * int(fake_counts[i] / 25)          # a bar for the forgeries
    print(f"   {label:<8} real |{real_bar:<28}|")      # the real row
    print(f"   {'':<8} fake |{fake_bar:<28}|")         # the forged row

print("\n   >> The forger never saw a single real amount. It learned the shape")   # the remarkable part
print("      purely from being caught, thousands of times.")                       # how it managed it


# ------------------------------------------------------------------------------
#  PART 5 — Why this matters, and why it is not how LLMs work
# ------------------------------------------------------------------------------
print("\n5) WHERE GANs FIT")                           # heading

print("   GOOD FOR")                                   # their strengths
print("     synthetic customer and transaction data for testing")   # the banking use
print("     balancing rare-event datasets, such as fraud cases")     # a common FS problem
print("     images: faces, medical scans, product photos")           # where they dominated

print("\n   HARD PARTS")                               # their well-known problems
print("     unstable training — the two networks can oscillate forever")   # instability
print("     mode collapse — the forger finds ONE convincing output and")   # mode collapse
print("     produces only that, ignoring the rest of the real variety")     # what that means

print("\n   WHY LANGUAGE WENT ELSEWHERE")             # the key point for this course
print("     Words are discrete. You cannot nudge 'loan' a little towards")   # the fundamental blocker
print("     'mortgage' the way you can brighten a pixel. The gradient the")   # why gradients fail
print("     forger needs simply does not exist for text.")                    # stated plainly
print("\n   >> So text generation kept the simpler idea you already built on")   # what text did instead
print("      Day 1, file 15: predict the next token, over and over.")            # the n-gram idea
print("   >> What changed was HOW that prediction is made. That is the")         # the real innovation
print("      transformer, and it starts in the next file.")                      # the handover


# ==============================================================================
#  KEY TAKEAWAY
#     A GAN trains two networks against each other: a generator that forges data
#     and a discriminator that detects forgeries. Neither is told what "good"
#     looks like — the pressure comes entirely from the opponent.
#     This solved the hard problem of training a model to CREATE, where there is
#     no single correct answer to compare against.
#     IN BANKING it is mainly used for synthetic data: realistic fake records for
#     testing and vendor sharing, and for balancing rare fraud datasets.
#     FOR LANGUAGE it was a dead end, because words are discrete and cannot be
#     nudged by small amounts. Text stuck with next-token prediction instead.
#     GANs are in this course for the evolution story, not because your agents
#     will use one. The next four files cover what language actually adopted.
# ==============================================================================

# -> a generator and discriminator are trained against each other for 3000 rounds
# -> the generator's average moves from random towards the real 4.0k
# -> the final histogram shows the forged distribution tracking the real one
# -> the forger never saw a single real value, only whether it was caught
