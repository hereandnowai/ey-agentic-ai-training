# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 11 — TRAINING vs INFERENCE
# ============================================================================
#
#  THE DIFFERENCE, IN ONE LINE
#     Training is studying for the exam. Inference is sitting the exam.
#     Studying is slow and expensive and you do it once. Sitting the exam is
#     fast and cheap and you do it thousands of times.
#
#  WHY A BANK CARES
#     They land on different budget lines. Training is a one-off capital cost
#     with an end date. Inference is an operating cost that never stops and
#     grows with every customer who uses the feature. A model that is cheap to
#     train and dear to run becomes your largest cloud line, quietly.
#
#  THE THREE THINGS THAT HAPPEN WHEN A MODEL LEARNS
#     1. FORWARD PASS  feed the input in, get a prediction out
#     2. LOSS          measure how wrong that was, as one number
#     3. BACKWARD PASS work out which weights caused the error, nudge them
#     Inference does step 1 only. Training does all three. That single fact
#     explains every cost difference in this file.
#
#  ABOUT THIS FILE
#     Measure the steps separately rather than assert the difference, then
#     repeat the SAME measurement on a model too small and watch it report a
#     confidently wrong answer. Then the memory cost, and the full lifecycle.
# ============================================================================

import time   # lets us measure how long things take
import torch   # the library that builds and runs the network
import torch.nn as nn   # its ready-made building blocks: layers and ways of scoring wrongness

from lesson_data import LIFECYCLE          # the stages table

torch.manual_seed(7)   # fix the randomness so your numbers match these notes

N_EXAMPLES, N_FEATURES, N_HIDDEN = 512, 64, 256   # how many examples, how many numbers each, and how wide the middle is

X = torch.randn(N_EXAMPLES, N_FEATURES)    # complaints, already as numbers
hidden_rule = torch.randn(N_FEATURES)      # the pattern the model must find
y = (X @ hidden_rule > 0).float().unsqueeze(1)   # 1 = card, 0 = loan

loss_fn = nn.BCEWithLogitsLoss()           # how wrong a yes/no answer is


def build(width=N_HIDDEN):   # a helper that builds a fresh network of the requested width
    return nn.Sequential(   # stack the layers in order and hand the finished network back
        nn.Linear(N_FEATURES, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, 1),
    )


def time_it(fn, repeats=50):   # a stopwatch helper we use twice, so both measurements are fair
    for _ in range(5):                     # WARM-UP: the first runs are slower
        fn()                               # while memory and caches settle
    start = time.perf_counter()   # only now start the stopwatch, once things have settled
    for _ in range(repeats):   # run it many times
        fn()   # so one unlucky run cannot skew the result
    return (time.perf_counter() - start) / repeats   # hand back the average time for a single run


# ----------------------------------------------------------------------------
#  PART 1 — Inference and training, measured
# ----------------------------------------------------------------------------
model = build()   # build the network we will measure
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)   # the rule for nudging its numbers when it is wrong
params = sum(p.numel() for p in model.parameters())   # count every adjustable number in it


def forward_only():                        # what happens when we serve a customer
    with torch.no_grad():                  # no_grad = predicting, not learning
        model(X)   # run the input through the network and get a prediction out


def training_step():                       # what happens when the model learns
    optimiser.zero_grad()                  # clear the previous notes
    loss_fn(model(X), y).backward()        # forward, loss, backward
    optimiser.step()                       # nudge every weight


inference = time_it(forward_only)   # time one forward pass, which is all that serving a customer needs
training = time_it(training_step)   # time one full training step, for comparison

print(f"\n1) MEASURED ({params:,} parameters)")   # a heading showing how many numbers this network holds
print(f"   one forward pass  : {inference * 1000:.3f} ms")   # print how long a single forward pass took
print(f"   one training step : {training * 1000:.3f} ms")   # print how long a single training step took
print(f"   ratio             : {training / inference:.1f}x")   # print how many times bigger the training step is

#  About 3x, and that is not a coincidence. The backward pass costs roughly
#  twice the forward pass, because it walks back through every layer working
#  out who to blame. One forward plus two forward-equivalents is three.


# ----------------------------------------------------------------------------
#  PART 2 — WHERE THE MEASUREMENT LIES TO YOU
# ----------------------------------------------------------------------------
print("\n2) THE SAME MEASUREMENT ON A TINY MODEL")   # a heading for the same measurement done badly
print(f"   {'WIDTH':<9}{'PARAMS':<12}{'FWD ms':<10}{'STEP ms':<10}RATIO")   # column headings for the table below
for width in [8, 32, 256]:   # three widths: far too small, still small, and our real size
    tiny = build(width)   # build a network of this width
    tiny_opt = torch.optim.SGD(tiny.parameters(), lr=0.1)   # give it its own rule for nudging numbers

    def tiny_fwd(m=tiny):   # a forward pass for this particular network
        with torch.no_grad():   # predicting only, so skip the extra learning bookkeeping
            m(X)   # run the input through

    def tiny_step(m=tiny, o=tiny_opt):   # a full training step for this particular network
        o.zero_grad()   # clear the notes from the previous step
        loss_fn(m(X), y).backward()   # forward, score the wrongness, then work out who to blame
        o.step()   # nudge every number

    f, s = time_it(tiny_fwd), time_it(tiny_step)   # time both operations for this width
    n = sum(p.numel() for p in tiny.parameters())   # count how many adjustable numbers this width gives us
    print(f"   {width:<9}{n:<12,}{f * 1000:<10.3f}{s * 1000:<10.3f}{s / f:.1f}x")   # print the width, the count, both timings, and the ratio

#  Read the ratio column. The smallest model reports far more than 3x — not
#  because training got harder, but because at that size Python spends more
#  time on BOOKKEEPING than on arithmetic.
#  THE LESSON IS ABOUT MEASUREMENT, not neural networks: a benchmark on a toy
#  example can be honest, repeatable, and completely misleading. Always check
#  that the thing you are measuring is the thing that dominates.


# ----------------------------------------------------------------------------
#  PART 3 — Memory: why you can run a model you cannot train
# ----------------------------------------------------------------------------
BYTES = 4                                  # a 32-bit number takes 4 bytes
weights = params * BYTES                   # always needed
grads = params * BYTES                     # training only: one per weight
optim = params * BYTES * 2                 # training only: Adam keeps two averages

print("\n3) MEMORY")   # a heading for the memory comparison
print(f"   {'the weights':<26}{weights:>12,}  both")   # the weights themselves, which both serving and training need
print(f"   {'the gradients':<26}{grads:>12,}  training only")   # one gradient per weight, needed only while training
print(f"   {'optimiser state (Adam)':<26}{optim:>12,}  training only")   # two running averages per weight, needed only while training
print(f"   {'INFERENCE needs':<26}{weights:>12,}")   # the total a machine needs just to SERVE the model
print(f"   {'TRAINING needs':<26}{weights + grads + optim:>12,}")   # the total it needs to TRAIN the model
print(f"   >> training needs {(weights + grads + optim) / weights:.0f}x the memory")   # the ratio between them

#  Scale that up. A 7-billion-parameter model needs about 28 GB just to HOLD
#  its weights at this precision, and roughly four times that to train.
#  This is why fine-tuning a model you can already run may still need hardware
#  you do not have — and why file 12's cheaper techniques exist.


# ----------------------------------------------------------------------------
#  PART 4 — The full lifecycle
# ----------------------------------------------------------------------------
print("\n4) WHERE THE MONEY GOES")   # a heading for the lifecycle table
print(f"   {'STAGE':<20}{'WHAT HAPPENS':<36}{'HOW OFTEN':<20}COVERED")   # column headings for the table below
for stage, what, often, where in LIFECYCLE:   # go through the six stages of a model's life
    print(f"   {stage:<20}{what:<36}{often:<20}{where}")   # print the stage, what happens, how often, and where we cover it

#  Read the HOW OFTEN column downwards. Everything above the last line happens
#  a handful of times. The last line happens every time a customer types
#  something, for ever.
#  THAT is why model selection (file 15) is an INFERENCE-cost decision.
#  Training cost is a project. Inference cost is a subscription you can never
#  cancel.


# ============================================================================
#  KEY TAKEAWAY
#     Inference = forward pass only. Training = forward + loss + backward +
#     update, measured here at roughly 3x the time and 4x the memory.
#     You train a few times and run for ever, so inference cost decides your
#     bill — which is what file 15 turns into rupees.
# ============================================================================

# -> a training step measured ~3x a forward pass, as the theory predicts
# -> the SAME benchmark on a tiny model reports far more, because Python
#    overhead swamps the maths: honest, repeatable and completely misleading
# -> training needs 4x the memory: weights, gradients, and two Adam averages
# -> inference is the only stage that runs for ever, so it dominates cost
