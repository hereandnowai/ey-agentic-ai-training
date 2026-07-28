# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 05 — GANs
# ============================================================================
#
#  WHY A FILE ABOUT GANs IN A LANGUAGE COURSE?
#     Because GANs answered a question every generative system must answer:
#     how do you train a model to CREATE something, when there is no single
#     right answer to compare against?
#     Classifying is easy to score — the message was fraud or it was not. But
#     if a model invents a synthetic customer record, what is the "correct"
#     record? There isn't one.
#
#  THE IDEA: TWO NETWORKS FIGHTING
#     GAN = Generative Adversarial Network. Two networks with opposing jobs:
#       THE GENERATOR      a forger. Turns random noise into fake data and
#                          tries to fool the other network.
#       THE DISCRIMINATOR  a detective. Sees real and fake mixed together and
#                          tries to tell which is which.
#     Neither is ever told what "good" looks like. Every time the detective
#     improves, the forger is forced to improve, and vice versa. All the
#     pressure comes from the opponent. That is what "adversarial" means.
#
#  WHY A BANK CARES
#     Synthetic data. You cannot hand real customer transactions to a vendor
#     or a test system, but you can hand over synthetic data with the same
#     statistical shape and no real person in it.
#
#  ABOUT THIS FILE
#     Real transaction data the GAN never sees, the two networks, the duel,
#     and a comparison of the forgery against reality.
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

tf.get_logger().setLevel("ERROR")
np.random.seed(42)
tf.random.set_seed(42)

REAL_MEAN, REAL_SPREAD = 4.0, 1.2          # real customers: ~4k/month spend
NOISE_SIZE = 8                             # random numbers the forger starts from
ROUNDS = 3000

real_batch = np.random.normal(REAL_MEAN, REAL_SPREAD, size=(2000, 1))

print("\n1) THE REAL DATA")
print(f"   monthly spend: average {real_batch.mean():.2f}k, "
      f"spread {real_batch.std():.2f}k")

#  The GAN is never told those two numbers. It must discover the shape purely
#  by being caught out, over and over.


# ----------------------------------------------------------------------------
#  PART 2 — The two networks
# ----------------------------------------------------------------------------
generator = tf.keras.Sequential([          # THE FORGER
    tf.keras.layers.Input(shape=(NOISE_SIZE,)),   # starts from pure noise
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1),              # outputs one fake amount
], name="generator")

discriminator = tf.keras.Sequential([      # THE DETECTIVE
    tf.keras.layers.Input(shape=(1,)),     # sees one amount
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),   # real or fake?
], name="discriminator")

g_opt = tf.keras.optimizers.Adam(0.002)
d_opt = tf.keras.optimizers.Adam(0.002)
loss_fn = tf.keras.losses.BinaryCrossentropy()

print("\n2) THE TWO NETWORKS")
print(f"   forger   : {generator.count_params():>4} numbers")
print(f"   detective: {discriminator.count_params():>4} numbers")


# ----------------------------------------------------------------------------
#  PART 3 — The duel
# ----------------------------------------------------------------------------
def train_round(batch=64):
    #  STEP 1 — train the detective on real and fake together
    real = np.random.normal(REAL_MEAN, REAL_SPREAD, size=(batch, 1))
    noise = tf.random.normal((batch, NOISE_SIZE))
    fake = generator(noise, training=False)
    with tf.GradientTape() as tape:
        d_loss = (loss_fn(tf.ones((batch, 1)), discriminator(real))
                  + loss_fn(tf.zeros((batch, 1)), discriminator(fake)))
    d_opt.apply_gradients(
        zip(tape.gradient(d_loss, discriminator.trainable_variables),
            discriminator.trainable_variables))

    #  STEP 2 — train the forger to make the detective say "real"
    noise = tf.random.normal((batch, NOISE_SIZE))
    with tf.GradientTape() as tape:
        g_loss = loss_fn(tf.ones((batch, 1)),
                         discriminator(generator(noise, training=True)))
    g_opt.apply_gradients(
        zip(tape.gradient(g_loss, generator.trainable_variables),
            generator.trainable_variables))


print("\n3) THE DUEL")
print(f"   {'ROUND':<9}{'FAKE AVG':<12}{'FAKE SPREAD':<14}HOW IT IS DOING")
for r in range(ROUNDS + 1):
    train_round()
    if r % 600 == 0:
        sample = generator(tf.random.normal((1000, NOISE_SIZE)),
                           training=False).numpy()
        gap = abs(sample.mean() - REAL_MEAN)
        verdict = ("still random" if gap > 2.0
                   else "getting closer" if gap > 0.5 else "convincing")
        print(f"   {r:<9}{sample.mean():<12.2f}{sample.std():<14.2f}{verdict}")


# ----------------------------------------------------------------------------
#  PART 4 — Forgery vs reality
# ----------------------------------------------------------------------------
fakes = generator(tf.random.normal((2000, NOISE_SIZE)), training=False).numpy()

print("\n4) FORGERY vs REALITY")
print(f"   {'':<14}{'AVERAGE':<11}{'SPREAD':<11}{'LOWEST':<10}HIGHEST")
for name, data in [("real data", real_batch), ("GAN forgery", fakes)]:
    print(f"   {name:<14}{data.mean():<11.2f}{data.std():<11.2f}"
          f"{data.min():<10.2f}{data.max():.2f}")

print("\n   the shape of each, side by side:")
edges = np.linspace(0, 8, 9)
real_counts, _ = np.histogram(real_batch, bins=edges)
fake_counts, _ = np.histogram(fakes, bins=edges)
for i in range(len(edges) - 1):
    print(f"   {edges[i]:.0f}-{edges[i+1]:.0f}k  real |"
          f"{'#' * int(real_counts[i] / 25):<26}|")
    print(f"          fake |{'#' * int(fake_counts[i] / 25):<26}|")

#  The forger never saw a single real amount. It learned the shape purely
#  from being caught, thousands of times.
#
#  NOW LOOK BACK AT THE DUEL TABLE. It reached "convincing" by round 600 and
#  then drifted BACKWARDS — by round 3000 its spread had shrunk and it was
#  only "getting closer" again. Nothing broke and no error appeared; the two
#  networks simply chased each other somewhere worse.
#  That is GAN training instability, live. It is the second bullet in part 5,
#  and it is why "train for longer" is not always the right answer.


# ----------------------------------------------------------------------------
#  PART 5 — Why GANs are NOT how language models work
# ----------------------------------------------------------------------------
print("\n5) WHY LANGUAGE MODELS DO NOT WORK THIS WAY")
for headline, detail in [
    ("Text is discrete",
     "you can nudge a number from 4.01 to 4.02, but there is nothing "
     "halfway between 'loan' and 'loans'. The forger's corrections have "
     "nowhere to go."),
    ("Training is unstable",
     "the two networks can oscillate or collapse. Ours needed a carefully "
     "chosen step size to behave at all."),
    ("Mode collapse",
     "the forger can find ONE convincing output and produce only that, "
     "fooling the detective while being useless."),
]:
    print(f"   {headline}")
    print(f"      {detail}")

#  So language models took the other route: predict the next token, which is
#  a CLASSIFICATION over a fixed vocabulary — stable, and discrete by nature.
#  You already built that on Day 1 with n-grams, and it is what files 06 to 09
#  scale up.
#  GANs remain excellent for images and for synthetic tabular data, which is
#  the FS use case worth remembering from this file.


# ============================================================================
#  KEY TAKEAWAY
#     A GAN trains a forger and a detective against each other, so neither
#     ever needs to be told what "correct" looks like. Ours learned the shape
#     of real spending without seeing one real amount.
#     BUT text is discrete, so this approach never worked for language.
#     Language models went the other way: predict the next token.
# ============================================================================

# -> the forger matched the real average and spread, never having seen the data
# -> the pressure comes entirely from the opponent, not from a target answer
# -> it peaked around round 600 and then drifted backwards — GAN instability
# -> text is discrete, so GAN-style training does not transfer to language
# -> for a bank, the real use is synthetic data with no real customer in it
