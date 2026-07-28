# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 18 — SENTENCEPIECE
# ============================================================================
#
#  WHAT IS IT?
#     Google's library for TRAINING your own tokenizer. Files 16 and 17 used
#     tokenizers other people built. This one you build yourself, on your own
#     text. Llama, T5 and Gemma all use tokenizers made this way.
#
#  WHAT MAKES IT DIFFERENT
#     It treats the SPACE as an ordinary character, written "_". So it never
#     needs language-specific rules about where words begin — which is why it
#     works on Hindi, Tamil, Chinese and Japanese, where spaces are used
#     differently or not at all. It also means decoding is exactly lossless.
#
#  WHY DOES A BANK CARE?
#     A tokenizer trained on your documents spends fewer tokens on your
#     vocabulary, and tokens are money. But there is a catch, and part 4 is
#     honest about it: at small scale, a general tokenizer usually wins.
#
#  ABOUT THIS FILE
#     Build a banking corpus, train two tokenizers on it, compare BPE against
#     Unigram, race ours against GPT-2's, and prove the round trip is lossless.
# ============================================================================

import itertools                          # builds the corpus by combining parts
import os                                 # for file paths
import tempfile                           # a scratch folder for the model
import warnings   # lets us silence harmless library warnings

warnings.filterwarnings("ignore")   # keep the classroom output clean

import sentencepiece as spm               # Google's tokenizer-training library
from transformers import AutoTokenizer    # to compare against GPT-2

os.environ["TOKENIZERS_PARALLELISM"] = "false"   # avoid a noisy threading warning from the tokenizer library


# ----------------------------------------------------------------------------
#  PART 1 — A banking corpus, built by combination
# ----------------------------------------------------------------------------
SUBJECTS = ["the bank", "the branch", "the customer", "the borrower",   # who is doing the action, in banking language
            "the credit committee", "the underwriter", "the fraud team",
            "the relationship manager", "the risk analyst"]
VERBS = ["approved", "rejected", "reviewed", "sanctioned", "processed",   # what they did
         "investigated", "escalated", "restructured", "disbursed", "verified"]
OBJECTS = ["the housing loan", "the mortgage application", "the EMI schedule",   # what they did it to
           "the overdraft facility", "the unauthorised transaction",
           "the creditworthiness assessment", "the collateral valuation",
           "the loan agreement", "the savings account", "the debit card"]
ENDINGS = ["at the Mumbai branch", "after the credit check",   # when or where it happened
           "before the disbursement", "within seven working days",
           "under the new policy", "pending regulatory approval"]

corpus = [f"{s} {v} {o} {e}" for s, v, o, e   # combine all four lists every possible way to build our training text
          in itertools.product(SUBJECTS, VERBS, OBJECTS, ENDINGS)]

print("\n1) OUR TRAINING TEXT")   # a heading for the training text
print(f"   {len(corpus):,} sentences")   # how many sentences that combining produced
print(f"   example: \"{corpus[0]}\"")   # show one of them, so you can see what the text looks like

#  A real tokenizer is trained on billions of words. Ours is tiny, which is
#  exactly what makes the effect visible in a few seconds.

workdir = tempfile.mkdtemp()   # make a temporary folder that cleans itself up afterwards
corpus_file = os.path.join(workdir, "banking.txt")   # decide where inside it the training text will live
with open(corpus_file, "w", encoding="utf-8") as f:   # open that file for writing
    f.write("\n".join(corpus))   # write the sentences into it, one per line, as the trainer expects


# ----------------------------------------------------------------------------
#  PART 2 — Train two tokenizers, with two different algorithms
# ----------------------------------------------------------------------------
#  BPE merges the most FREQUENT adjacent pair, over and over.
#  UNIGRAM starts with many candidate pieces and prunes the least useful.
#  They need different vocabulary sizes, and that is itself the lesson: on
#  this corpus BPE reaches 500 pieces but Unigram refuses to go above 96.
#  Ask for more and it raises an error rather than silently giving you fewer.
SIZES = {"bpe": 500, "unigram": 96}       # real tokenizers use 32,000+

models = {}   # an empty place to keep the two tokenizers we are about to train
for algorithm, size in SIZES.items():   # train one tokenizer per algorithm, at the size chosen above
    prefix = os.path.join(workdir, algorithm)   # where to save this particular tokenizer
    spm.SentencePieceTrainer.train(   # do the actual training, using the settings below
        input=corpus_file, model_prefix=prefix, vocab_size=size,
        model_type=algorithm, minloglevel=2,   # minloglevel keeps it silent
    )
    models[algorithm] = spm.SentencePieceProcessor(   # load the tokenizer we just trained, ready to use
        model_file=f"{prefix}.model")

print("\n2) TRAINED")   # a heading for what was trained
for name, model in models.items():   # go through both tokenizers
    print(f"   {name:<9}{model.get_piece_size()} pieces")   # print its name and how many pieces it ended up with


# ----------------------------------------------------------------------------
#  PART 3 — BPE vs Unigram on the same text
# ----------------------------------------------------------------------------
SAMPLES = ["the bank approved the housing loan",   # two sentences: one ordinary for us, one full of rare words
           "the underwriter flagged an unaffordable mortgage prepayment"]

print("\n3) THE SAME TEXT, TWO ALGORITHMS")   # a heading for the comparison between the two algorithms
for text in SAMPLES:   # take each sample sentence in turn
    print(f"   \"{text}\"")   # show the sentence we are cutting up
    for name, model in models.items():   # cut it with each of our two tokenizers
        pieces = model.encode(text, out_type=str)   # cut this sentence into pieces, asking for readable text back
        print(f"      {name:<9}{len(pieces):>3} pieces  {pieces[:8]}")   # print the algorithm, how many pieces it used, and the first eight

#  Note the "_" marking every word start. That is the space, encoded as an
#  ordinary symbol — which is what makes this work on scripts that do not use
#  spaces the way English does.
#  Familiar banking phrases collapse into very few pieces, because our
#  tokenizer saw them thousands of times while training.


# ----------------------------------------------------------------------------
#  PART 4 — Ours vs GPT-2, and the honest result
# ----------------------------------------------------------------------------
gpt2 = AutoTokenizer.from_pretrained("gpt2")   # fetch GPT-2's tokenizer, so we can race ours against it
bpe = models["bpe"]   # our own BPE tokenizer, trained a moment ago

print("\n4) OURS vs GPT-2")   # a heading for the race
print(f"   {'TEXT':<44}{'OURS':<7}{'GPT-2':<7}WINNER")   # column headings for the table below
for text in ["the bank approved the housing loan",   # three sentences: two about banking, one about a holiday
             "the fraud team investigated the transaction",
             "the customer bought a guitar on holiday"]:
    ours = len(bpe.encode(text))   # how many pieces OUR tokenizer needs for this sentence
    theirs = len(gpt2.encode(text))   # how many pieces GPT-2 needs for the same sentence
    winner = "ours" if ours < theirs else "GPT-2" if theirs < ours else "tie"   # decide which one used fewer pieces, or call it a tie
    print(f"   {text[:42]:<44}{ours:<7}{theirs:<7}{winner}")   # print the sentence, both counts, and the winner

#  WHY WE MOSTLY LOSE — and this is the real lesson.
#  Our vocabulary is 500 pieces learned from our own sentences. GPT-2's is
#  50,257 learned from the open internet — a hundred times more room to store
#  whole words.
#  A custom tokenizer is a SPECIALIST, and a specialist trained on a small
#  corpus is a NARROW one. On familiar banking phrases we only manage to DRAW
#  with GPT-2. On the guitar sentence — ordinary English our corpus never
#  contained — we lose badly, spending 19 tokens where GPT-2 spends 7.
#  To genuinely beat GPT-2 across your domain you need a domain corpus at real
#  scale: millions of words, not thousands. This is the same conclusion file
#  09 reached about embeddings. At small scale, general beats custom.


# ----------------------------------------------------------------------------
#  PART 5 — The round trip is exactly lossless
# ----------------------------------------------------------------------------
ORIGINAL = "the EMI was debited from the customer account this month"   # one ordinary banking sentence to encode and then decode again
ids = bpe.encode(ORIGINAL)   # turn the sentence into ID numbers

print("\n5) LOSSLESS ROUND TRIP")   # a heading for the round-trip test
print(f"   original : {ORIGINAL}")   # show the sentence that went in
print(f"   as ids   : {ids[:8]} ... ({len(ids)} numbers)")   # show the first eight numbers, and how many there are in total
print(f"   restored : {bpe.decode(ids)}")   # turn those numbers back into text
print(f"   identical? {ORIGINAL == bpe.decode(ids)}")   # check whether what came back is character-for-character the original

#  Exact, because the space is encoded as an ordinary symbol — there is no
#  guesswork about where spaces went. That matters for translation and
#  generation, where you must rebuild real text rather than approximate it.


# ============================================================================
#  KEY TAKEAWAY
#     SentencePiece trains a tokenizer on YOUR text and treats the space as a
#     character, so it is language-independent and losslessly reversible.
#     THE HONEST FINDING: our specialist lost to GPT-2 on most samples,
#     because 500 pieces from a small corpus cannot compete with 50,257 from
#     the internet. Train your own only when you have domain text at real
#     scale — otherwise use the tokenizer that came with your model.
# ============================================================================

# -> "_" marks a word start; the space is just another character
# -> BPE reached 500 pieces where Unigram refused to go above 96 on the same
#    text — the algorithms genuinely differ, and it errors rather than fudging
# -> our specialist only TIES with GPT-2 on banking phrases, and spends 19
#    tokens against its 7 on a sentence about a guitar
# -> encode then decode returns the original string exactly
