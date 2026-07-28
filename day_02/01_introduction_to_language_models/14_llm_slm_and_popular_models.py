# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 14 — LLM vs SLM, AND THE ZOO
# ============================================================================
#
#  THE DIFFERENCE BETWEEN AN LLM AND AN SLM
#     Size. That is genuinely the whole distinction. Large Language Model,
#     Small Language Model, and the only thing separating them is how many
#     adjustable numbers — parameters — they contain.
#     There is NO agreed boundary. People say "small" under about 10 billion,
#     but that line has moved twice in two years. Do not quote a threshold to
#     a client. Quote what the model does, what it costs, and where it runs.
#
#  WHY THE SIZE MATTERS TO A BANK
#     It decides three things that appear on three different invoices:
#       where it can RUN     a laptop, one server, or a GPU cluster
#       what it COSTS to run file 15 turns this into rupees
#       whether the data LEAVES your building
#     That last one decides more FS architecture than any benchmark score. A
#     small model you can host beats a better one you may not send data to.
#
#  ABOUT THIS FILE
#     Inspect real models on the Hugging Face Hub, count their parameters,
#     find something surprising about where those parameters go, work out the
#     memory each needs, and lay out the families you will choose between.
#
#  NOTE: reading a model's configuration downloads only a few kilobytes. We
#        load the weights of three small models to count them properly.
# ============================================================================

import os   # lets us set options before the libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # switch off download progress bars, which clutter a classroom screen
os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # tell the libraries to print only real errors, not chatty notices

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")   # keep the classroom output clean

from transformers.utils import logging as hf_logging   # Hugging Face's own message controls
hf_logging.disable_progress_bar()   # switch off its progress bars too
hf_logging.set_verbosity_error()   # and tell it to print only real errors

import torch   # the library the models actually run on
from transformers import AutoConfig, AutoModelForCausalLM   # reads a model's settings file, and loads a model's weights

from lesson_data import HUB_MODELS, MODEL_FAMILIES, MODEL_SIZES, PRECISIONS   # the model lists and reference tables from the shared data file


# ----------------------------------------------------------------------------
#  PART 1 — The Hub, and inspecting models cheaply
# ----------------------------------------------------------------------------
#  huggingface.co is a public library of published models. Every model has an
#  id shaped owner/model-name. Two things sit alongside the weights, and both
#  are worth reading: config.json (the architecture) and the model card (the
#  licence, the training data, the known limits).
#
#  READ THE LICENCE BEFORE THE BENCHMARK. Several popular models forbid
#  commercial use or require you to publish changes. In a bank that is a legal
#  question, not an engineering one.
print("\n1) INSPECTING REAL MODELS (a few KB each, not gigabytes)")   # a heading for the inspection part
print(f"   {'MODEL':<34}{'LAYERS':>7}{'WIDTH':>7}{'VOCAB':>9}{'CONTEXT':>9}")   # column headings for the table below
configs = {}   # somewhere to keep each model's settings for the next part
for model_id, _note in HUB_MODELS:   # go through the five published models
    cfg = AutoConfig.from_pretrained(model_id)   # just the settings file
    configs[model_id] = cfg   # remember these settings so part 2 can reuse them
    print(f"   {model_id:<34}{getattr(cfg, 'num_hidden_layers', 0):>7}"   # print the name, how deep it is, how wide, and how much it can read
          f"{getattr(cfg, 'hidden_size', 0):>7}"
          f"{getattr(cfg, 'vocab_size', 0):>9,}"
          f"{getattr(cfg, 'max_position_embeddings', 0):>9,}")

#  LAYERS  how many times the text is re-processed. Depth.
#  WIDTH   how much information each layer carries. Capacity.
#  VOCAB   how many tokens it knows (file 10).
#  CONTEXT how much it can read at once — and this is the one that stops
#          projects. A 512-token context cannot read a loan agreement.


# ----------------------------------------------------------------------------
#  PART 2 — Counting parameters, and a surprise
# ----------------------------------------------------------------------------
print("\n2) WHERE THE PARAMETERS ACTUALLY GO (loading three models...)")   # a heading warning that this part loads three models
print(f"   {'MODEL':<30}{'TOTAL':>10}{'VOCAB TABLE':>13}{'SHARE':>7}")   # column headings for the table below
for model_id in ["Qwen/Qwen2.5-0.5B-Instruct", "google/gemma-3-270m",   # three small models we can afford to load and count properly
                 "distilgpt2"]:
    mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)   # load this model's actual weights
    total = sum(p.numel() for p in mdl.parameters())   # count every adjustable number in it
    cfg = configs[model_id]   # look up the settings we saved earlier
    table = cfg.vocab_size * cfg.hidden_size   # one row per token it knows
    print(f"   {model_id:<30}{total / 1e6:>9.1f}M{table / 1e6:>12.1f}M"   # print the name, the total, the vocabulary size, and its share
          f"{table / total:>6.1%}")
    del mdl                                # free the memory before the next

#  THE SURPRISE: in a small model most parameters are not "thinking" at all —
#  they are the VOCABULARY TABLE, one row of numbers per token.
#  gemma-3-270m is over 60% vocabulary. It pairs a large vocabulary with a
#  small body deliberately: a bigger vocabulary means fewer tokens per
#  sentence, which means cheaper inference (files 10 and 15).
#  So "how many parameters?" is a weaker question than it sounds. Better
#  questions: how many are doing the reasoning, and how much can it read?


# ----------------------------------------------------------------------------
#  PART 3 — Can you actually run it?
# ----------------------------------------------------------------------------
#  Each parameter is a number, and you choose how many bytes it gets. Using
#  fewer is called QUANTISATION, and it is how a model that needs a server
#  ends up running on a laptop.
print("\n3) PARAMETERS INTO GIGABYTES")   # a heading for the memory table
print(f"   {'MODEL SIZE':<26}" + " ".join(f"{p[0]:>9}" for p in PRECISIONS))   # column headings: one column per way of storing a number
for label, params in MODEL_SIZES:   # go through the three realistic model sizes
    cells = " ".join(f"{params * b / 1e9:>8.1f}G" for _n, b, _d in PRECISIONS)   # work out the gigabytes needed at each precision
    print(f"   {label:<26}{cells}")   # print the size and all four figures
print()   # a blank line, to separate the table from the explanations
for name, per_param, note in PRECISIONS:   # go through the four precisions
    print(f"   {name:<9}{per_param:>4} bytes/parameter   {note}")   # print each one, its cost per number, and when it is used

#  Read the 70B row. At full precision it needs 280 GB just to hold the
#  weights — several large GPUs. At int4 it is 35 GB, which fits on one.
#  Quantisation decides whether a model is available to you at all.
#  And remember file 11: TRAINING needs about four times these numbers.
#  Running a 70B model and fine-tuning one are entirely different hardware
#  conversations.


# ----------------------------------------------------------------------------
#  PART 4 — The families
# ----------------------------------------------------------------------------
print("\n4) THE MODEL FAMILIES")   # a heading for the families table
print(f"   {'FAMILY':<10}{'MAKER':<12}{'WEIGHTS':<14}CHARACTER")   # column headings for the table below
for family, maker, openness, note in MODEL_FAMILIES:   # go through the eight families
    print(f"   {family:<10}{maker:<12}{openness:<14}{note}")   # print the family, its maker, whether you can download it, and its character

#  'CLOSED' vs 'OPEN WEIGHTS' IS THE DECISION THAT MATTERS IN FS.
#    closed       you call an API, the vendor runs it, your text leaves your
#                 network. Best quality, least control.
#    open weights you download the file and run it yourself. The data never
#                 leaves. You own the hardware bill.
#
#  'Open weights' is NOT 'open source'. You get the finished numbers, usually
#  not the training data or the code that produced them. Licences vary and
#  several restrict commercial use.
#
#  Model NAMES and versions change every few months. The FAMILIES are stable;
#  the version numbers are not. Check the Hub before quoting a client.


# ----------------------------------------------------------------------------
#  PART 5 — Why bigger is not automatically better
# ----------------------------------------------------------------------------
print("\n5) WHERE 'JUST USE THE BIGGEST MODEL' GOES WRONG")   # a heading for the counter-arguments
for headline, detail in [   # five reasons bigger is not automatically better
    ("Most tasks do not need it",
     "sorting a complaint into 3 boxes is a Day 1 problem. File 12 did it "
     "with 12 examples."),
    ("Latency is part of quality",
     "a model that answers in 4 seconds may be unusable in a chat window "
     "where a smaller one answers in 400 ms."),
    ("Benchmarks are contaminated",
     "public benchmark questions leak into training data, so scores drift up "
     "without the model improving. Test on YOUR data."),
    ("The data may not be allowed to leave",
     "no benchmark score overrides a regulator. Usually the FIRST constraint."),
    ("You pay per token, for ever",
     "file 11 showed inference never stops. File 15 turns that into money."),
]:
    print(f"   {headline}")   # print the headline of this reason
    print(f"      {detail}")   # print the explanation underneath it


# ============================================================================
#  KEY TAKEAWAY
#     LLM and SLM differ only in parameter count, with no agreed line between
#     them. What decides your choice is where it can run, what it costs per
#     token, how much it can read at once, and whether your data may leave.
#     THE THING NOBODY EXPECTS: in a small model most parameters are the
#     vocabulary table, not the reasoning.
# ============================================================================

# -> config.json is a few KB: inspect any model before downloading gigabytes
# -> BERT's 512-token context cannot read a loan agreement — check that first
# -> in small models the vocabulary table is 27-63% of ALL parameters
# -> a 70B model needs 280 GB at float32 but 35 GB at int4
# -> 'open weights' is not 'open source'; read the licence before the benchmark
