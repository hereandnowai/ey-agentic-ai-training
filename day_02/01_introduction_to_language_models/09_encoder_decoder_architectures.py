# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 09 — ENCODER vs DECODER
# ============================================================================
#
#  ONE MECHANISM, THREE FAMILIES
#     Files 06 to 08 built attention. Now a design question: how do you
#     ARRANGE the blocks? There are three answers, and they became three
#     families that behave completely differently.
#       ENCODER-ONLY     (BERT)        reads in BOTH directions
#       DECODER-ONLY     (GPT, Claude) reads LEFT TO RIGHT only
#       ENCODER-DECODER  (T5, BART)    reads one thing, writes another
#
#  THE ONE DIFFERENCE THAT CAUSES ALL THE OTHERS: MASKING
#     Every family uses IDENTICAL attention maths. The only change is which
#     positions each word is allowed to look at.
#       Encoder: every word sees every word, before and after.
#       Decoder: every word sees only itself and the words BEFORE it.
#     That single restriction is the entire difference between BERT and GPT.
#
#  WHY THE RESTRICTION EXISTS
#     A decoder's job is to predict the next word. If it could see the next
#     word while predicting it, training would be cheating — the model would
#     learn nothing and score perfectly. The mask makes the task honest.
#
#  ABOUT THIS FILE
#     The mask drawn as a grid, BERT filling in a blank using both sides,
#     GPT continuing text, and which family to pick for which job.
# ============================================================================

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import warnings
warnings.filterwarnings("ignore")

from transformers import pipeline          # the easiest way to run a model

WORDS = ["the", "bank", "approved", "the", "loan"]


# ----------------------------------------------------------------------------
#  PART 1 — The mask
# ----------------------------------------------------------------------------
print("\n1) WHO MAY LOOK AT WHOM")
for name, decoder in [("ENCODER (BERT)", False), ("DECODER (GPT)", True)]:
    print(f"\n   {name}")
    print(f"   {'':<11}" + "".join(f"{w:>10}" for w in WORDS))
    for i, word in enumerate(WORDS):
        cells = ["   HIDDEN" if decoder and j > i else "  allowed"
                 for j in range(len(WORDS))]
        print(f"   {word:<11}" + "".join(f"{c:>10}" for c in cells))

#  That triangle of HIDDEN cells is the whole difference. Same maths, one
#  restriction — and it produces two model families with different jobs.


# ----------------------------------------------------------------------------
#  PART 2 — An encoder uses BOTH sides
# ----------------------------------------------------------------------------
print("\n2) BERT FILLS IN A BLANK (first run downloads ~250 MB)")
filler = pipeline("fill-mask", model="bert-base-uncased")

for sentence in [
    "The customer went to the [MASK] to deposit money.",
    "The [MASK] approved the housing loan application.",
]:
    print(f"\n   {sentence}")
    for guess in filler(sentence, top_k=3):
        print(f"      {guess['token_str']:<14}{guess['score']:.0%}")

#  It used the words on BOTH sides of the blank. "deposit money" comes AFTER
#  the gap, and it is the strongest clue for "bank".
#  A decoder physically cannot do this — the mask hides everything after.
#  That is why BERT is excellent at understanding and cannot write for you.


# ----------------------------------------------------------------------------
#  PART 3 — A decoder continues text
# ----------------------------------------------------------------------------
print("\n3) GPT CONTINUES TEXT (first run downloads ~350 MB)")
writer = pipeline("text-generation", model="distilgpt2")

for prompt in ["The bank approved the loan because",
               "To apply for a home loan, the customer must"]:
    out = writer(prompt, max_new_tokens=14, do_sample=False,
                 pad_token_id=50256)
    print(f"\n   prompt   : {prompt}")
    print(f"   continued: {out[0]['generated_text']}")

#  This is Day 1 file 15's n-gram idea done properly: predict the next token,
#  append it, repeat. What changed is that the prediction now comes from
#  attention over the whole context instead of counting word pairs.
#  distilgpt2 is tiny and old, so the text is clumsy. The MECHANISM is
#  identical to the models we use from Day 3 onwards.


# ----------------------------------------------------------------------------
#  PART 4 — Which family for which job
# ----------------------------------------------------------------------------
print("\n4) CHOOSING A FAMILY")
for family, examples, does, use_for in [
    ("ENCODER-ONLY", "BERT, RoBERTa", "understands text",
     "classification, search, embeddings, NER"),
    ("DECODER-ONLY", "GPT, Claude, Llama", "generates text",
     "chat, agents, writing, code"),
    ("ENCODER-DECODER", "T5, BART", "transforms text",
     "translation, summarisation, rewriting"),
]:
    print(f"\n   {family}")
    print(f"      examples: {examples}")
    print(f"      it      : {does}")
    print(f"      use for : {use_for}")

#  THE PRACTICAL POINT FOR A BANK. If your job is "sort these complaints" or
#  "find the matching document", an ENCODER is the right tool: smaller,
#  faster, cheaper, and it produces the embeddings that Day 5's retrieval
#  needs. Reaching for a chat model there is paying generation prices for a
#  job that does not need generation.
#
#  WHY DECODER-ONLY WON ANYWAY. Encoder-decoder was the 2017 design, but a
#  decoder can be told to do almost anything through the prompt alone —
#  "translate this", "summarise this" — so one general model replaced a
#  family of specialised ones. That flexibility, not raw quality, is why
#  almost every model you hear about today is decoder-only.


# ============================================================================
#  KEY TAKEAWAY
#     One mechanism, three arrangements, and the only real difference is which
#     positions the mask allows each word to see.
#     Encoder = understand (both directions). Decoder = generate (left to
#     right only). Encoder-decoder = transform one text into another.
#     Match the family to the job before you compare models inside it.
# ============================================================================

# -> the triangle of hidden cells is the entire difference between BERT and GPT
# -> BERT fills a blank using words that come AFTER it; a decoder cannot
# -> GPT continues text by predicting one token at a time — Day 1 file 15 again
# -> for classification or search, an encoder is smaller, faster and cheaper
