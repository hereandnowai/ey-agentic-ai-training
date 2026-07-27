# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 09 — ENCODER vs DECODER
# ==============================================================================
#
#  ONE MECHANISM, THREE FAMILIES
#     Files 06 to 08 built attention. Now we ask a design question: how do you
#     ARRANGE attention blocks? There are three answers, and they became three
#     families of model that behave completely differently.
#
#     ENCODER-ONLY      (BERT)        reads in BOTH directions
#     DECODER-ONLY      (GPT, Claude) reads LEFT TO RIGHT only
#     ENCODER-DECODER   (T5, BART)    reads one thing, writes another
#
#  THE ONE DIFFERENCE THAT CAUSES ALL THE OTHERS: MASKING
#     Every family uses identical attention maths. The only change is WHICH
#     positions each word is permitted to look at.
#       Encoder : every word sees every word, before and after it.
#       Decoder : every word sees only itself and the words BEFORE it.
#                 The future is hidden — "masked" — so it cannot cheat.
#     That single restriction is the whole architectural difference.
#
#  WHY THE RESTRICTION EXISTS
#     A decoder's job is to predict the next word. If it could see the next word
#     while predicting it, training would be meaningless — like an exam where the
#     answers are printed on the question paper. Masking forces genuine prediction.
#     An encoder is not predicting the next word; it is building an understanding
#     of a complete text. So it has no reason to hide anything.
#
#  WHY THIS MATTERS FOR YOUR PROJECTS
#     It decides which model you should reach for:
#       classifying, searching, embedding a document  -> encoder
#       generating text, chat, agents                 -> decoder
#       translating, summarising, rewriting           -> encoder-decoder
#     Choosing the wrong family means fighting the model all the way.
#
#  ABOUT THIS FILE
#     We demonstrate masking as a grid of numbers, then run two REAL models to
#     prove the difference: an encoder filling a gap in the middle of a sentence
#     (which a decoder simply cannot do), and a decoder continuing text.
#
#  NOTE: the first run downloads about 600MB of models. Later runs are instant.
# ==============================================================================

import os                                              # lets us set options before the libraries load
os.environ["TRANSFORMERS_VERBOSITY"] = "error"         # only show real errors
os.environ["TOKENIZERS_PARALLELISM"] = "false"         # avoid a noisy threading warning
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"       # keep the classroom output clean

import warnings                                        # lets us silence library warnings
warnings.filterwarnings("ignore")                      # keep the output tidy

import numpy as np                                     # for working with grids of numbers
from transformers import pipeline                      # the easiest way to run a pre-trained model
from observability import observe            # our one-line tracing helper (from Day 1)

np.set_printoptions(precision=2, suppress=True)        # print numbers readably


# ------------------------------------------------------------------------------
#  PART 1 — Masking, shown as a grid
# ------------------------------------------------------------------------------
print("\n1) THE MASK — WHO IS ALLOWED TO LOOK AT WHOM")   # heading

words = ["the", "bank", "approved", "the", "loan"]     # our sentence
n = len(words)                                         # how many tokens

print("   ENCODER (BERT): every word sees every word")   # the first arrangement
print(f"   {'':<11}" + "".join(f"{w:>10}" for w in words))   # column headings
for i, word in enumerate(words):                       # one row per word
    row = "".join(f"{'  allowed':>10}" for _ in range(n))   # everything is permitted
    print(f"   {word:<11}{row}")                       # print the row

print("\n   DECODER (GPT): every word sees only itself and what came before")   # the second arrangement
print(f"   {'':<11}" + "".join(f"{w:>10}" for w in words))   # column headings
for i, word in enumerate(words):                       # one row per word
    cells = []                                         # build the row cell by cell
    for j in range(n):                                 # for every position it might look at
        cells.append(f"{'  allowed':>10}" if j <= i else f"{'   HIDDEN':>10}")   # future is hidden
    print(f"   {word:<11}{''.join(cells)}")            # print the row

print("\n   >> That triangle of HIDDEN cells is the entire difference between")   # the key point
print("      BERT and GPT. Same attention maths, one restriction.")               # stated plainly


# ------------------------------------------------------------------------------
#  PART 2 — The mask in actual numbers
# ------------------------------------------------------------------------------
print("\n2) HOW THE MASK IS APPLIED")                  # heading

scores = np.random.RandomState(0).randn(n, n)          # pretend attention scores
causal_mask = np.triu(np.ones((n, n)), k=1) * -1e9     # a huge negative number above the diagonal
masked_scores = scores + causal_mask                   # add it to the scores


def softmax(x):                                        # turn scores into percentages
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))  # exponentiate safely
    return e / e.sum(axis=-1, keepdims=True)           # normalise each row


weights = softmax(masked_scores)                       # the resulting attention weights

print("   We add a huge negative number to every 'future' position, so that")   # the trick
print("   softmax turns it into exactly zero attention.\n")                     # the effect

print(f"   {'':<11}" + "".join(f"{w:>10}" for w in words))   # column headings
for i, word in enumerate(words):                       # one row per word
    row = "".join(f"{weights[i][j]:>9.0%} " for j in range(n))   # its attention percentages
    print(f"   {word:<11}{row}")                       # print the row

print("\n   >> Look at the first row: 'the' can only attend to itself, so it")   # reading the grid
print("      spends 100% there. Each later row has one more option available.")   # the widening pattern
print("   >> The upper triangle is exactly 0%. The future is unreachable.")       # confirm the masking


# ------------------------------------------------------------------------------
#  PART 3 — A REAL encoder: filling a gap in the middle
# ------------------------------------------------------------------------------
print("\n3) A REAL ENCODER (BERT-family)")             # heading
print("   loading the model... first run downloads about 250MB\n")   # set expectations

with observe("load encoder model", model="distilbert-base-uncased") as step:   # record the load
    fill_mask = pipeline("fill-mask", model="distilbert-base-uncased")   # an encoder that fills gaps
    step.result(loaded=True)                         # record that it arrived

sentences = [                                          # gaps in the MIDDLE of each sentence
    "The bank approved the [MASK] for the customer.",
    "The customer was worried about credit card [MASK].",
]

for sentence in sentences:                             # try each one
    print(f"   sentence: {sentence}")                  # show it with the gap
    for result in fill_mask(sentence)[:3]:             # the model's top three guesses
        print(f"      {result['token_str']:<14}{result['score']:.1%}")   # the word and its confidence
    print()                                            # a blank line between examples

print("   >> To fill that gap the model MUST read the words after it.")   # why this needs an encoder
print("      'for the customer' is what makes 'loan' a sensible answer.")   # concrete reasoning
print("   >> A decoder physically cannot do this. It never sees the future.")   # the hard limit


# ------------------------------------------------------------------------------
#  PART 4 — A REAL decoder: continuing text
# ------------------------------------------------------------------------------
print("\n4) A REAL DECODER (GPT-family)")              # heading
print("   loading the model... first run downloads about 350MB\n")   # set expectations

generator = pipeline("text-generation", model="distilgpt2")   # a decoder that continues text

prompts = [                                            # openings for it to continue
    "The bank approved the loan because",
    "To reduce credit card fraud, banks should",
]

for prompt in prompts:                                 # try each one
    output = generator(                                # ask it to continue
        prompt,                                        # the opening text
        max_new_tokens=14,                             # keep the continuation short
        do_sample=False,                               # always pick the most likely word, so runs match
        pad_token_id=50256,                            # silences a harmless warning
    )
    print(f"   prompt    : {prompt}")                  # what we gave it
    print(f"   continued : {output[0]['generated_text']}\n")   # what it produced

print("   >> This is Day 1 file 15's n-gram idea, done properly: predict the")   # the through-line
print("      next token, append it, repeat. The prediction is now made by")       # what changed
print("      attention over the whole context instead of counting word pairs.")   # the improvement
print("   >> distilgpt2 is tiny and old, so the text is clumsy. The MECHANISM")   # honest about quality
print("      is identical to the models we use from Day 3 onwards.")              # reassurance


# ------------------------------------------------------------------------------
#  PART 5 — Choosing a family
# ------------------------------------------------------------------------------
print("\n5) WHICH FAMILY FOR WHICH JOB")               # heading

families = [
    ("ENCODER-ONLY", "BERT, RoBERTa", "understands text",
     "classification, search, embeddings, NER"),
    ("DECODER-ONLY", "GPT, Claude, Llama", "generates text",
     "chat, agents, writing, code"),
    ("ENCODER-DECODER", "T5, BART", "transforms text",
     "translation, summarisation, rewriting"),
]

for family, examples, does, use_for in families:       # go through each family
    print(f"\n   {family}")                            # the family name
    print(f"      examples : {examples}")              # well-known models
    print(f"      it       : {does}")                  # what it fundamentally does
    print(f"      use for  : {use_for}")               # when to reach for it

print("\n   A PRACTICAL NOTE FOR THIS COURSE")         # tie it to what we build
print("     Days 3 to 10 use DECODER models, because agents generate text.")   # what our agents use
print("     But Day 5's vector database is built on ENCODER embeddings — the")   # where encoders return
print("     retrieval half of RAG is an encoder job, the generation half is a")   # the split
print("     decoder job. A RAG system uses both families together.")             # the combination

print("\n   WHY DECODER-ONLY WON THE HEADLINES")       # explain the industry trend
print("     Around 2020 it became clear that a big enough decoder can do")   # the discovery
print("     encoder tasks too, just by being asked in words: 'Classify this")   # how
print("     message as loan, card or fraud.' One model, every task, no")        # the appeal
print("     retraining. That realisation is what produced ChatGPT.")            # the outcome
print("     >> Encoders are still preferred when you need speed and cheapness")   # but not obsolete
print("        at scale — which is exactly the case for RAG embeddings.")         # the practical caveat


# ==============================================================================
#  KEY TAKEAWAY
#     All three families use identical attention. The only difference is masking:
#     a decoder hides future positions so it must genuinely predict; an encoder
#     hides nothing so it can build full understanding.
#     ENCODER (BERT)         both directions  -> classify, search, embed
#     DECODER (GPT, Claude)  left to right    -> generate, chat, agents
#     ENCODER-DECODER (T5)   read then write  -> translate, summarise
#     We proved it live: an encoder filled a gap using the words AFTER it, which
#     a decoder cannot do by construction.
#     RAG uses both — encoder embeddings for retrieval, a decoder for the answer.
# ==============================================================================

# -> the causal mask is shown as a triangle of HIDDEN cells
# -> after softmax the future positions get exactly 0% attention
# -> distilbert fills "[MASK]" with "loan", using the words after the gap
# -> distilgpt2 continues text forwards only, the n-gram idea done properly
