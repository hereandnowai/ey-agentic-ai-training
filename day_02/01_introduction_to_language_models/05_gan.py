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
np.random.seed(42)   # fix the randomness so your numbers match these notes
tf.random.set_seed(42)   # fix TensorFlow's randomness too

REAL_MEAN, REAL_SPREAD = 4.0, 1.2          # real customers: ~4k/month spend
NOISE_SIZE = 8                             # random numbers the forger starts from
ROUNDS = 3000   # how many rounds the two networks will fight for

real_batch = np.random.normal(REAL_MEAN, REAL_SPREAD, size=(2000, 1))   # invent 2000 genuine monthly spending amounts

print("\n1) THE REAL DATA")   # a heading for the real data
print(f"   monthly spend: average {real_batch.mean():.2f}k, "   # print the average and the spread of that real data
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

g_opt = tf.keras.optimizers.Adam(0.002)   # the rule for correcting the forger, and how big each correction is
d_opt = tf.keras.optimizers.Adam(0.002)   # the same, for the detective
loss_fn = tf.keras.losses.BinaryCrossentropy()   # how we measure how wrong either network was

print("\n2) THE TWO NETWORKS")   # a heading for the two networks
print(f"   forger   : {generator.count_params():>4} numbers")   # how many numbers the forger has to learn
print(f"   detective: {discriminator.count_params():>4} numbers")   # how many the detective has to learn


# ----------------------------------------------------------------------------
#  PART 3 — The duel
# ----------------------------------------------------------------------------
def train_round(batch=64):   # one round of the duel: first the detective learns, then the forger
    #  STEP 1 — train the detective on real and fake together
    real = np.random.normal(REAL_MEAN, REAL_SPREAD, size=(batch, 1))   # draw a fresh batch of genuine amounts
    noise = tf.random.normal((batch, NOISE_SIZE))   # draw a batch of random noise for the forger to work from
    fake = generator(noise, training=False)   # let the forger turn that noise into fake amounts
    with tf.GradientTape() as tape:   # start recording, so we can work out how to correct the detective
        d_loss = (loss_fn(tf.ones((batch, 1)), discriminator(real))   # score the detective on calling the real ones real and the fakes fake
                  + loss_fn(tf.zeros((batch, 1)), discriminator(fake)))
    d_opt.apply_gradients(   # apply the corrections to the detective
        zip(tape.gradient(d_loss, discriminator.trainable_variables),
            discriminator.trainable_variables))

    #  STEP 2 — train the forger to make the detective say "real"
    noise = tf.random.normal((batch, NOISE_SIZE))   # draw fresh noise, so the forger practises on something new
    with tf.GradientTape() as tape:   # start recording again, this time to correct the forger
        g_loss = loss_fn(tf.ones((batch, 1)),   # score the forger on how nearly it fooled the detective
                         discriminator(generator(noise, training=True)))
    g_opt.apply_gradients(   # apply the corrections to the forger
        zip(tape.gradient(g_loss, generator.trainable_variables),
            generator.trainable_variables))


print("\n3) THE DUEL")   # a heading for the duel
print(f"   {'ROUND':<9}{'FAKE AVG':<12}{'FAKE SPREAD':<14}HOW IT IS DOING")   # column headings for the table below
for r in range(ROUNDS + 1):   # fight for the number of rounds set above
    train_round()   # run one round of the duel
    if r % 600 == 0:   # report progress every six hundred rounds rather than every one
        sample = generator(tf.random.normal((1000, NOISE_SIZE)),   # ask the forger for a thousand fresh forgeries
                           training=False).numpy()
        gap = abs(sample.mean() - REAL_MEAN)   # how far the forger's average is from the truth
        verdict = ("still random" if gap > 2.0   # turn that gap into a plain-English verdict
                   else "getting closer" if gap > 0.5 else "convincing")
        print(f"   {r:<9}{sample.mean():<12.2f}{sample.std():<14.2f}{verdict}")   # print the round, the forgery's average and spread, and the verdict


# ----------------------------------------------------------------------------
#  PART 4 — Forgery vs reality
# ----------------------------------------------------------------------------
fakes = generator(tf.random.normal((2000, NOISE_SIZE)), training=False).numpy()   # ask the trained forger for a big batch of fakes

print("\n4) FORGERY vs REALITY")   # a heading for the comparison
print(f"   {'':<14}{'AVERAGE':<11}{'SPREAD':<11}{'LOWEST':<10}HIGHEST")   # column headings for the table below
for name, data in [("real data", real_batch), ("GAN forgery", fakes)]:   # compare the real data against the forgery, row by row
    print(f"   {name:<14}{data.mean():<11.2f}{data.std():<11.2f}"   # print the average, spread, lowest and highest for this set
          f"{data.min():<10.2f}{data.max():.2f}")

print("\n   the shape of each, side by side:")   # a heading for the two shapes drawn side by side
edges = np.linspace(0, 8, 9)   # split the range 0 to 8 into eight buckets
real_counts, _ = np.histogram(real_batch, bins=edges)   # count how many real amounts fall in each bucket
fake_counts, _ = np.histogram(fakes, bins=edges)   # count how many forged amounts fall in each bucket
for i in range(len(edges) - 1):   # draw one pair of bars per bucket
    print(f"   {edges[i]:.0f}-{edges[i+1]:.0f}k  real |"   # draw the real bar, its length showing how many landed here
          f"{'#' * int(real_counts[i] / 25):<26}|")
    print(f"          fake |{'#' * int(fake_counts[i] / 25):<26}|")   # draw the forged bar underneath it, for comparison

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
print("\n5) WHY LANGUAGE MODELS DO NOT WORK THIS WAY")   # a heading for why language models took a different route
for headline, detail in [   # three reasons, each with a plain-English explanation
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
    print(f"   {headline}")   # print the name of this reason
    print(f"      {detail}")   # print the explanation underneath it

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
