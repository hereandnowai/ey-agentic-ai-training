# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 14 — LLM vs SLM, AND THE MODEL ZOO
# ==============================================================================
#
#  WHAT IS THE DIFFERENCE BETWEEN AN LLM AND AN SLM?
#     Size. That is genuinely the whole distinction. LLM means Large Language
#     Model, SLM means Small Language Model, and the only thing separating them
#     is how many adjustable numbers — parameters — they contain.
#
#     There is NO agreed boundary. Roughly, people say "small" under about 10
#     billion parameters, but that line has moved twice in two years and will
#     move again. Do not quote a threshold to a client. Quote what the model
#     does, what it costs, and where it runs.
#
#  WHY THE SIZE MATTERS TO A BANK
#     Size decides three things that appear on three different invoices:
#         - where it can RUN     (a laptop, one server, or a GPU cluster)
#         - what it COSTS to run (file 15 turns this into rupees)
#         - whether the data ever LEAVES your building
#     That last one decides more architecture in financial services than any
#     benchmark score. A small model you can host beats a better model you are
#     not allowed to send customer data to.
#
#  ABOUT THIS FILE
#     We go to the Hugging Face Hub — the public library of published models —
#     and inspect real ones. We read their configuration, count their actual
#     parameters, discover something surprising about where those parameters
#     go, and work out how much memory each needs. Then we lay out the model
#     families you will actually be choosing between.
#
#  NOTE: no API key needed. Reading a model's configuration downloads only a
#        few kilobytes. We load the weights of three small models to count them.
# ==============================================================================

import os                                            # lets us set options before the AI libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # keep download bars out of a classroom terminal
os.environ["TRANSFORMERS_VERBOSITY"] = "error"       # only show real errors, not chatty notices

import warnings                                      # lets us hide harmless library notices
warnings.filterwarnings("ignore")                    # keep the output clean for teaching

from transformers.utils import logging as hf_logging  # Hugging Face's own message controls
hf_logging.disable_progress_bar()                    # no progress bars
hf_logging.set_verbosity_error()                     # no notices

import torch                                         # the library the models run on
from transformers import AutoConfig, AutoModelForCausalLM   # reads a model's settings, and loads a model

print("\n" + "=" * 78)                               # a divider line
print("  LLM vs SLM — READING REAL MODELS FROM THE HUGGING FACE HUB")   # the title
print("=" * 78)                                      # a divider line


# ------------------------------------------------------------------------------
#  PART 1 — What the Hugging Face Hub is
# ------------------------------------------------------------------------------
print("\n1) THE HUB")                                # heading
print("   huggingface.co is a public library of published models. Anyone can")   # what it is
print("   upload one; anyone can download one. Every model has an id of the")     # how naming works
print("   form  owner/model-name  — for example 'Qwen/Qwen2.5-0.5B-Instruct'.")   # an example
print("   Two things live alongside the weights and both are worth reading:")     # what else is there
print("      config.json  — the architecture: layers, widths, vocabulary size")   # the settings
print("      the model card — the licence, the training data, the known limits")  # the documentation
print("   >> READ THE LICENCE BEFORE THE BENCHMARK. Several popular models")      # the FS warning
print("      forbid commercial use, or require you to publish changes. In a")     # real restrictions exist
print("      bank that is a legal question, not an engineering one.")             # who owns the decision


# ------------------------------------------------------------------------------
#  PART 2 — Inspecting real models without downloading them
# ------------------------------------------------------------------------------
#  A model's config.json is a few kilobytes. You can inspect any published model
#  in seconds, before deciding whether to download several gigabytes of weights.
# ------------------------------------------------------------------------------
print("\n2) INSPECTING REAL MODELS (a few KB each, not gigabytes)")   # heading

MODELS = [                                           # a spread of real, public models
    ("Qwen/Qwen2.5-0.5B-Instruct", "SLM · runs on a laptop"),
    ("google/gemma-3-270m",        "SLM · runs on a phone"),
    ("distilgpt2",                 "SLM · a 2019 model, for scale"),
    ("bert-base-uncased",          "encoder only — no text generation"),
    ("microsoft/Phi-3-mini-4k-instruct", "SLM · tuned to punch above its size"),
]

print(f"   {'MODEL':<36} {'LAYERS':>7} {'WIDTH':>7} {'VOCAB':>9} {'CONTEXT':>9}")   # column titles
print("   " + "-" * 74)                              # a divider line
configs = {}                                         # keep the configs for the next part
for model_id, _note in MODELS:                       # walk through each model
    cfg = AutoConfig.from_pretrained(model_id)       # download just the settings file
    configs[model_id] = cfg                          # remember it
    layers = getattr(cfg, "num_hidden_layers", 0)    # how many transformer blocks are stacked
    width = getattr(cfg, "hidden_size", 0)           # how wide each block is
    vocab = getattr(cfg, "vocab_size", 0)            # how many different tokens it knows
    ctx = getattr(cfg, "max_position_embeddings", 0)  # how much text it can read at once
    print(f"   {model_id:<36} {layers:>7} {width:>7} {vocab:>9,} {ctx:>9,}")   # print the row

print("\n   READING THAT TABLE")                     # how to interpret it
print("      LAYERS  — how many times the text is re-processed. Depth.")   # depth
print("      WIDTH   — how much information each layer carries. Capacity.")  # width
print("      VOCAB   — how many tokens it knows (Day 2 file 10).")           # vocabulary
print("      CONTEXT — how much it can read at once. This is the one that")  # context window
print("                stops a project. A 512-token context cannot read")    # BERT's limit
print("                a loan agreement.")           # a concrete consequence


# ------------------------------------------------------------------------------
#  PART 3 — Counting the parameters, and a surprise
# ------------------------------------------------------------------------------
print("\n3) COUNTING PARAMETERS — AND WHERE THEY ACTUALLY GO")   # heading
print("   loading three small models to count them properly...")   # tell the class what is happening

print(f"\n   {'MODEL':<30} {'TOTAL':>10} {'VOCAB TABLE':>13} {'SHARE':>7}")   # column titles
print("   " + "-" * 64)                              # a divider line
for model_id in ["Qwen/Qwen2.5-0.5B-Instruct", "google/gemma-3-270m", "distilgpt2"]:   # three small models
    mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)   # load the weights
    total = sum(p.numel() for p in mdl.parameters())   # count every adjustable number (file 11)
    cfg = configs[model_id]                          # its settings, from part 2
    embedding = cfg.vocab_size * cfg.hidden_size     # the vocabulary table: one row per token
    print(f"   {model_id:<30} {total/1e6:>9.1f}M {embedding/1e6:>12.1f}M {embedding/total:>6.1%}")   # the row
    del mdl                                          # free the memory before loading the next one

print("\n   >> THE SURPRISE: in a small model, most of the parameters are not")   # the finding
print("      'thinking' at all — they are the VOCABULARY TABLE. One row of")      # what they actually are
print("      numbers for every token the model knows.")   # a lookup table
print("   >> gemma-3-270m is over 60% vocabulary. It has a large vocabulary")     # the extreme case
print("      (262,144 tokens) attached to a small body, because a bigger")        # why they did that
print("      vocabulary means fewer tokens per sentence, which means faster")     # the trade-off
print("      and cheaper inference (file 15).")      # and it shows up in the bill
print("   >> This is why 'how many parameters' is a poor question. Ask instead")  # the practical lesson
print("      how many are doing the reasoning, and how much text it can read.")   # better questions


# ------------------------------------------------------------------------------
#  PART 4 — From parameters to memory: can you actually run it?
# ------------------------------------------------------------------------------
#  Each parameter is a number, and you choose how many bytes each number gets.
#  Using fewer bytes is called QUANTISATION. It is how a model that needs a
#  server ends up running on a laptop.
# ------------------------------------------------------------------------------
print("\n4) CAN YOU RUN IT? PARAMETERS -> GIGABYTES")   # heading

PRECISIONS = [                                       # the common choices, and what they cost
    ("float32", 4, "full precision · training"),
    ("float16", 2, "half precision · the normal way to serve a model"),
    ("int8", 1, "quantised · slight quality loss"),
    ("int4", 0.5, "heavily quantised · noticeable quality loss"),
]
SIZES = [("0.5B (Qwen small)", 0.5e9), ("7B (Llama/Mistral class)", 7e9),
         ("70B (Llama large)", 70e9)]                # three realistic model sizes

print(f"   {'MODEL SIZE':<26} " + " ".join(f"{p[0]:>9}" for p in PRECISIONS))   # column titles
print("   " + "-" * 66)                              # a divider line
for label, params in SIZES:                          # walk through each model size
    cells = []                                       # collect the memory figures
    for _name, bytes_each, _note in PRECISIONS:      # for each precision
        gb = params * bytes_each / 1e9               # parameters x bytes = total bytes, then to GB
        cells.append(f"{gb:>8.1f}G")                 # format it
    print(f"   {label:<26} " + " ".join(cells))      # print the row

print()                                              # a blank line
for name, bytes_each, note in PRECISIONS:            # explain each precision
    print(f"   {name:<9} {bytes_each:>4} bytes/parameter   {note}")   # what it means

print("\n   >> Read the 70B row. At full precision it needs 280 GB just to")   # the headline
print("      hold the weights — several large GPUs. At int4 it is 35 GB,")     # quantisation changes everything
print("      which fits on one. Quantisation is what decides whether a model")  # the practical impact
print("      is available to you at all.")           # availability, not just cost
print("   >> And remember file 11: TRAINING needs about four times these")     # link back
print("      numbers. Running a 70B model and fine-tuning one are completely")  # very different asks
print("      different hardware conversations.")     # do not conflate them


# ------------------------------------------------------------------------------
#  PART 5 — The families you will actually choose between
# ------------------------------------------------------------------------------
print("\n5) THE MODEL FAMILIES")                     # heading

FAMILIES = [                                         # who makes what, and the character of each
    ("GPT",     "OpenAI",     "closed", "the default commercial choice; strong all-rounder"),
    ("Claude",  "Anthropic",  "closed", "long context and careful instruction-following"),
    ("Gemini",  "Google",     "closed", "tight integration with Google Cloud"),
    ("Llama",   "Meta",       "open weights", "the open default; you can self-host it"),
    ("Mistral", "Mistral AI", "open weights", "small and efficient for their size"),
    ("Qwen",    "Alibaba",    "open weights", "strong multilingual; the model used in file 13"),
    ("Gemma",   "Google",     "open weights", "very small models that run on modest hardware"),
    ("Phi",     "Microsoft",  "open weights", "trained on curated data to punch above its size"),
]
print(f"   {'FAMILY':<10} {'MAKER':<12} {'WEIGHTS':<14} character")   # column titles
print("   " + "-" * 78)                              # a divider line
for fam, maker, openness, note in FAMILIES:          # walk through the families
    print(f"   {fam:<10} {maker:<12} {openness:<14} {note}")   # print the row

print("\n   'CLOSED' vs 'OPEN WEIGHTS' IS THE DECISION THAT MATTERS IN FS")   # the FS-critical distinction
print("      closed        — you call an API. The vendor runs it. Your text")   # what closed means
print("                      leaves your network. Best quality, least control.")  # the trade-off
print("      open weights  — you download the file and run it yourself. The")     # what open means
print("                      data never leaves. You own the hardware bill.")      # the trade-off
print("   >> Note 'open weights' is NOT the same as 'open source'. You get the")   # an important correction
print("      finished numbers, usually not the training data or the code that")   # what you actually get
print("      produced them. Licences vary and several restrict commercial use.")   # so read the licence

print("\n   >> Model names and versions in this table change every few months.")   # honest about volatility
print("      The FAMILIES are stable; the version numbers are not. Always")        # what to trust
print("      check the Hub for what is current before quoting a client.")          # what to do


# ------------------------------------------------------------------------------
#  PART 6 — Why bigger is not automatically better
# ------------------------------------------------------------------------------
print("\n6) WHERE 'JUST USE THE BIGGEST MODEL' GOES WRONG")   # heading

for headline, detail in [                            # the honest counter-arguments
    ("Most tasks do not need it",
     "classifying a complaint into 3 categories is a Day 1 problem, not a "
     "frontier-model problem. We solved it in file 12 with 12 examples."),
    ("Latency is part of quality",
     "a model that answers in 4 seconds may be unusable in a chat window "
     "where a smaller one answers in 400 ms."),
    ("Benchmarks are contaminated",
     "public benchmark questions leak into training data, so scores drift "
     "upward without the model improving. Test on YOUR data."),
    ("The data may not be allowed to leave",
     "no benchmark score overrides a regulator. This is usually the first "
     "constraint, not the last."),
    ("You pay per token, forever",
     "file 11 showed inference never stops. File 15 turns that into money."),
]:
    print(f"   {headline}")                          # the claim
    print(f"      {detail}")                         # the explanation


# ==============================================================================
#  KEY TAKEAWAY
#     LLM and SLM differ only in parameter count, and there is no agreed line
#     between them. What actually decides your choice is: where it can run,
#     what it costs per token, how much text it can read at once, and whether
#     your data is allowed to leave the building.
#     THE THING NOBODY EXPECTS
#       In a small model most parameters are the vocabulary table, not the
#       reasoning. gemma-3-270m is over 60% vocabulary. "How many parameters"
#       is a much weaker question than it sounds.
# ==============================================================================

# -> config.json is a few KB: inspect any published model before downloading it
# -> BERT's 512-token context cannot read a loan agreement — check context first
# -> in small models the vocabulary table is 27-63% of all parameters
# -> a 70B model needs 280 GB at float32 but 35 GB at int4 — quantisation decides
#    whether you can run it at all
# -> 'open weights' is not 'open source'; read the licence before the benchmark
