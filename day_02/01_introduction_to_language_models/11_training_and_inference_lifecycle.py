# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 11 — TRAINING AND INFERENCE LIFECYCLE
# ==============================================================================
#
#  WHAT IS THE DIFFERENCE BETWEEN TRAINING AND INFERENCE?
#     Training is studying for the exam. Inference is sitting the exam.
#     Studying is slow, expensive, and you do it once. Sitting the exam is fast,
#     cheap, and you do it thousands of times. A model is exactly the same:
#     you train it once and then you run it forever.
#
#  WHY DOES A BANK CARE ABOUT THE DIFFERENCE?
#     Because they land on different budget lines. Training is a one-off capital
#     cost — a project with an end date. Inference is an operating cost that
#     never stops, and it scales with how many customers use the feature.
#     A model that is cheap to train and expensive to run will quietly become
#     the largest line in your cloud bill. Nobody notices until it does.
#
#  THE THREE THINGS THAT HAPPEN WHEN A MODEL LEARNS
#     1. FORWARD PASS  — feed the input in, get a prediction out.
#     2. LOSS          — measure how wrong that prediction was, as one number.
#     3. BACKWARD PASS — work out which weights caused the error, and nudge them.
#     Inference does step 1 only. Training does all three. That single fact
#     explains every cost difference in this file.
#
#  ABOUT THIS FILE
#     We build a small classifier for banking complaints, then MEASURE the three
#     steps separately so the cost difference is a number and not a claim. We
#     then repeat that measurement on a model that is too small, and watch it
#     report a confidently wrong answer. Finally we watch the loss fall, count
#     the memory training needs but inference does not, and lay out the full
#     lifecycle of a real language model.
#
#  NOTE: this file needs no API key and no network. It runs on the CPU.
# ==============================================================================

import time                                          # lets us measure how long things take
import torch                                         # the library that builds and trains neural networks
import torch.nn as nn                                # the ready-made building blocks (layers, loss functions)

torch.manual_seed(7)                                 # fix the randomness so this file prints the same numbers every run


# ------------------------------------------------------------------------------
#  SETUP — a small banking task for the model to learn
# ------------------------------------------------------------------------------
#  Each complaint is already turned into 64 numbers (Day 1 file 07 showed how).
#  The model's job: decide whether a complaint is about a CARD (1) or a LOAN (0).
# ------------------------------------------------------------------------------
n_examples = 512                                     # how many training complaints we have
n_features = 64                                      # how many numbers describe each complaint
n_hidden = 256                                       # how wide the model's middle layer is

X = torch.randn(n_examples, n_features)              # the complaints, as numbers
true_rule = torch.randn(n_features)                  # the hidden pattern the model must discover
y = (X @ true_rule > 0).float().unsqueeze(1)         # the correct answer for each complaint: 1 = card, 0 = loan

print("\n" + "=" * 70)                               # a divider line
print("  TRAINING AND INFERENCE — MEASURED, NOT ASSERTED")   # the title
print("=" * 70)                                      # a divider line
print(f"\n   training examples : {n_examples}")      # how much data we have
print(f"   numbers per example: {n_features}")       # how wide each example is
print(f"   task              : is this complaint about a CARD or a LOAN?")   # what we are predicting


# ------------------------------------------------------------------------------
#  PART 1 — The model, and what "parameters" actually means
# ------------------------------------------------------------------------------
print("\n1) THE MODEL")                              # heading

def build():                                         # a small helper so we can make fresh, identical models
    return nn.Sequential(                            # a stack of layers, run top to bottom
        nn.Linear(n_features, n_hidden),             # layer 1: turn 64 numbers into 256
        nn.ReLU(),                                   # keep the positives, zero the negatives (this is what adds flexibility)
        nn.Linear(n_hidden, n_hidden),               # layer 2: 256 numbers into 256
        nn.ReLU(),                                   # the same trick again
        nn.Linear(n_hidden, 1),                      # layer 3: turn 256 numbers into 1 answer
    )

model = build()                                      # our model for the rest of this file

total_params = sum(p.numel() for p in model.parameters())   # count every single adjustable number
print(f"   layers    : {len([m for m in model if isinstance(m, nn.Linear)])} linear layers")   # how many weight layers
print(f"   parameters: {total_params:,}")              # the count of numbers the model can adjust
for name, p in model.named_parameters():             # go through each group of parameters
    print(f"      {name:<10} shape {tuple(p.shape)!s:<14} = {p.numel():>7,} numbers")   # show its shape and size
print("   >> A 'parameter' is just one adjustable number. Training means")   # demystify the jargon
print("      finding good values for all of them. GPT-scale models have")    # scale it up
print("      billions of these. The idea does not change — only the count.")  # same idea, more of it


# ------------------------------------------------------------------------------
#  PART 2 — Inference: the forward pass, on its own
# ------------------------------------------------------------------------------
print("\n2) INFERENCE — just the forward pass")      # heading

loss_fn = nn.BCEWithLogitsLoss()                     # measures how wrong a yes/no prediction is
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)   # the rule for nudging the weights


def time_it(fn, repeats=50):                         # a small stopwatch helper we use twice
    for _ in range(5):                               # WARM-UP: the first few runs are always slower
        fn()                                         # ...because memory and caches are still settling
    start = time.perf_counter()                      # only now start the stopwatch
    for _ in range(repeats):                         # run it many times
        fn()                                         # ...so one unlucky run cannot skew the result
    return (time.perf_counter() - start) / repeats   # the average time for a single run


def forward_only():                                  # what happens when we serve a customer
    with torch.no_grad():                            # "no_grad" = do not prepare for learning, we are only predicting
        model(X)                                     # THE FORWARD PASS: input in, prediction out


inference_time = time_it(forward_only)               # measure inference

print(f"   one forward pass over {n_examples} examples: {inference_time*1000:.3f} ms")   # how long inference takes
print("   >> That is ALL inference is. One pass through the layers.")   # the key simplification
print("      No learning happens. The weights do not move.")            # inference never changes the model


# ------------------------------------------------------------------------------
#  PART 3 — Training: forward + loss + backward + update
# ------------------------------------------------------------------------------
print("\n3) TRAINING — the same forward pass, plus three more steps")   # heading


def training_step():                                 # what happens when the model learns
    optimiser.zero_grad()                            # clear the notes from the previous step
    prediction = model(X)                            # STEP 1 forward: same as inference above
    loss = loss_fn(prediction, y)                    # STEP 2 loss: how wrong were we, as one number
    loss.backward()                                  # STEP 3 backward: work out which weights caused the error
    optimiser.step()                                 # STEP 4 update: nudge every weight a little


training_time = time_it(training_step)               # measure training, the same way

print(f"   one training step over {n_examples} examples: {training_time*1000:.3f} ms")   # how long training takes
print(f"   ratio: training is {training_time/inference_time:.1f}x the cost of inference")   # the measured multiplier
print("   >> About 3x, and that is not a coincidence. The backward pass")     # explain the number
print("      costs roughly twice the forward pass, because it walks back")    # backward is ~2x forward
print("      through every layer working out who to blame. Forward once")     # 1 forward + 2 forward-equivalents
print("      plus backward twice is three.")         # so the total is about 3x


# ------------------------------------------------------------------------------
#  PART 3b — WHERE THE MEASUREMENT LIES TO YOU
# ------------------------------------------------------------------------------
#  The 3x above only appears once the model is big enough that the actual maths
#  dominates. On a very small model, Python's own bookkeeping costs more than
#  the arithmetic does, and the ratio is wildly wrong. This is worth seeing,
#  because it is how benchmarks mislead people.
# ------------------------------------------------------------------------------
print("\n3b) THE SAME MEASUREMENT ON A TINY MODEL — AND WHY IT LIES")   # heading

print(f"   {'HIDDEN WIDTH':<14} {'PARAMETERS':>12} {'FWD ms':>9} {'STEP ms':>9} {'RATIO':>8}")   # column titles
print("   " + "-" * 56)                              # a divider line
for width in [8, 32, 256]:                           # from far too small, up to our real size
    tiny = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(),   # build a model of this width
                         nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 1))
    tiny_opt = torch.optim.SGD(tiny.parameters(), lr=0.1)   # its own optimiser
    params = sum(p.numel() for p in tiny.parameters())      # how many numbers it has

    def tiny_fwd(m=tiny):                            # inference for this model
        with torch.no_grad():                        # predicting only
            m(X)                                     # one forward pass

    def tiny_step(m=tiny, o=tiny_opt):               # a training step for this model
        o.zero_grad()                                # clear
        loss_fn(m(X), y).backward()                  # forward, loss, backward
        o.step()                                     # update

    f = time_it(tiny_fwd)                            # time the forward pass
    s = time_it(tiny_step)                           # time the training step
    print(f"   {width:<14} {params:>12,} {f*1000:>9.3f} {s*1000:>9.3f} {s/f:>7.1f}x")   # show the row

print("   >> Read the ratio column. The smallest model reports a ratio far")   # what the numbers show
print("      above 3x — not because training got harder, but because at that")  # the cause
print("      size Python spends more time BOOKKEEPING than calculating.")       # overhead, not maths
print("   >> The lesson is about measurement, not about neural networks:")      # generalise it
print("      a benchmark on a toy example can be honest, repeatable, and")      # all three can be true
print("      completely misleading. Always check your test is big enough")      # what to do about it
print("      that the thing you are measuring is the thing that dominates.")    # the rule


# ------------------------------------------------------------------------------
#  PART 4 — Does it actually learn? Watch the loss fall
# ------------------------------------------------------------------------------
print("\n4) IS IT LEARNING? WATCH THE LOSS")         # heading

model = build()                                      # build a fresh, untrained model
optimiser = torch.optim.SGD(model.parameters(), lr=0.1)   # a fresh optimiser to go with it
total_params = sum(p.numel() for p in model.parameters())   # recount, since this is a new model

print(f"   {'STEP':<8} {'LOSS':<10} {'ACCURACY':<10} chart")   # column titles
print("   " + "-" * 52)                              # a divider line
for step in range(0, 301):                           # train for 300 steps
    optimiser.zero_grad()                            # clear the previous step's notes
    prediction = model(X)                            # forward
    loss = loss_fn(prediction, y)                    # how wrong
    if step % 50 == 0:                               # report every 50 steps
        correct = ((prediction > 0).float() == y).float().mean()   # what fraction did we get right
        bar = "#" * int(loss.item() * 40)            # a simple bar chart of the loss
        print(f"   {step:<8} {loss.item():<10.4f} {correct.item():<10.1%} {bar}")   # show the progress
    loss.backward()                                  # backward
    optimiser.step()                                 # update

print("   >> The loss falls and the accuracy rises. Nobody told the model")   # what we just watched
print("      the hidden rule — it found it by being wrong 300 times and")     # learning is repeated correction
print("      adjusting after each one. That is the whole of 'learning'.")     # demystify it


# ------------------------------------------------------------------------------
#  PART 5 — The hidden cost: memory
# ------------------------------------------------------------------------------
#  This is the part that decides whether you can train a model at all, and it is
#  the reason a model you can happily RUN on a laptop cannot be TRAINED on one.
# ------------------------------------------------------------------------------
print("\n5) MEMORY — why you can run a model you cannot train")   # heading

bytes_per_number = 4                                 # a standard 32-bit number takes 4 bytes
weights_mem = total_params * bytes_per_number        # the weights themselves
grads_mem = total_params * bytes_per_number          # one gradient per weight, during training only
optim_mem = total_params * bytes_per_number * 2      # Adam keeps two running averages per weight

print(f"   {'WHAT':<28} {'BYTES':>10}   needed for")   # column titles
print("   " + "-" * 56)                              # a divider line
print(f"   {'the weights':<28} {weights_mem:>10,}   both")           # weights are always needed
print(f"   {'the gradients':<28} {grads_mem:>10,}   training only")  # gradients only during training
print(f"   {'the optimiser state (Adam)':<28} {optim_mem:>10,}   training only")   # optimiser state too
print("   " + "-" * 56)                              # a divider line
print(f"   {'INFERENCE needs':<28} {weights_mem:>10,}")              # inference total
print(f"   {'TRAINING needs':<28} {weights_mem+grads_mem+optim_mem:>10,}")   # training total
print(f"   >> Training needs {(weights_mem+grads_mem+optim_mem)/weights_mem:.0f}x the memory of inference.")   # the measured ratio
print("   >> Scale that up: a 7-billion-parameter model needs about 28 GB")   # apply it to a real size
print("      just to hold its weights at this precision, and roughly four")   # 7e9 * 4 bytes = 28 GB
print("      times that to train. This is why fine-tuning a model you can")   # ~112 GB to train
print("      already run may still need hardware you do not have — and why")  # the practical consequence
print("      the next file's techniques exist.")     # forward reference to file 12


# ------------------------------------------------------------------------------
#  PART 6 — The lifecycle of a real language model
# ------------------------------------------------------------------------------
print("\n6) THE FULL LIFECYCLE — where the money goes")   # heading

stages = [                                           # the stages, in the order they happen
    ("PRETRAINING", "read a large slice of the internet", "once, months", "file 12"),
    ("FINE-TUNING", "specialise on your own documents", "occasionally, hours", "file 12"),
    ("INSTRUCTION TUNING", "learn to follow instructions", "once, by the vendor", "file 13"),
    ("RLHF / DPO", "learn which answers people prefer", "once, by the vendor", "file 13"),
    ("DEPLOYMENT", "put the finished weights on a server", "once per release", "day 10"),
    ("INFERENCE", "answer one customer, then the next", "FOREVER", "every day"),
]
print(f"   {'STAGE':<20} {'WHAT HAPPENS':<36} {'HOW OFTEN':<20} covered in")   # column titles
print("   " + "-" * 92)                              # a divider line
for stage, what, often, where in stages:             # walk through each stage
    print(f"   {stage:<20} {what:<36} {often:<20} {where}")   # print the row

print("\n   >> Read the 'HOW OFTEN' column downwards. Everything above the")   # where to look
print("      last line happens a handful of times. The last line happens")     # the asymmetry
print("      every time a customer types something, forever.")                 # inference never stops
print("   >> That is why model selection (file 15) is an INFERENCE-cost")      # the commercial consequence
print("      decision. Training cost is a project. Inference cost is a")       # capital vs operating
print("      subscription you can never cancel.")    # the memorable phrasing


# ==============================================================================
#  KEY TAKEAWAY
#     Inference = forward pass only. Training = forward + loss + backward +
#     update, which we measured at roughly 3x the time and 4x the memory.
#     You train a model a few times and run it forever, so inference cost is
#     what decides your bill.
#     WHERE THIS GOES NEXT
#       - File 12 splits training into pretraining and fine-tuning, and shows
#         why you almost never do the expensive half yourself.
#       - File 15 turns inference cost into rupees per thousand customers.
# ==============================================================================

# -> a training step measured ~3x the time of a forward pass, as predicted
# -> the SAME measurement on a tiny model reports 6-7x, because Python overhead
#    swamps the maths — an honest, repeatable, completely misleading benchmark
# -> training needs 4x the memory: weights + gradients + two optimiser averages
# -> the loss falls from ~0.7 to near zero and accuracy climbs, with no rules given
# -> inference is the only stage that runs forever, so it dominates lifetime cost
