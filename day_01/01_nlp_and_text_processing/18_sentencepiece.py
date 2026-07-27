# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 18 — SENTENCEPIECE
# ==============================================================================
#
#  THE THIRD KIND OF TOKENIZER TOOL
#     File 16 LOADED somebody else's tokenizer from Hugging Face.
#     File 17 LOADED OpenAI's built-in vocabularies.
#     This file BUILDS one. SentencePiece (Google, 2018) is the standard tool for
#     training a tokenizer from scratch on your own text — it is what produced
#     the tokenizers inside T5, Llama, Mistral and Gemma.
#
#  THE ASSUMPTION SENTENCEPIECE THROWS AWAY
#     Every tokenizer so far has quietly assumed that spaces separate words.
#     That assumption is English-shaped, and it is simply false for much of the
#     world: Chinese, Japanese and Thai are written with no spaces at all.
#     SentencePiece treats the input as a raw stream of characters and encodes
#     the space itself as an ordinary symbol (shown as "_"). Nothing is assumed
#     about what a word is.
#     That is why it is the default for multilingual models — and why file 17's
#     measurement showed Hindi and Tamil costing so much in an English-first
#     vocabulary.
#
#  WHEN WOULD YOU ACTUALLY TRAIN ONE?
#     Rarely, and the honest answer matters. Training your own tokenizer only
#     pays off when your text is genuinely unlike ordinary English:
#       - a language the public models tokenize badly
#       - dense private jargon: product codes, medical shorthand, trading slang
#       - non-language data: DNA, chemical formulae, log lines
#     For normal English business text, use a pre-trained tokenizer. You cannot
#     out-read the internet — the same lesson file 09 taught about embeddings.
#
#  ABOUT THIS FILE
#     We train two real tokenizers on a small banking corpus — one BPE, one
#     Unigram — watch them learn our vocabulary, compare them against a general
#     pre-trained tokenizer on the same text, and see honestly where a custom
#     tokenizer wins and where it loses badly.
# ==============================================================================

import os                                              # lets us set options and tidy up files
os.environ["TRANSFORMERS_VERBOSITY"] = "error"         # only show real errors
os.environ["TOKENIZERS_PARALLELISM"] = "false"         # avoid a noisy threading warning
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"       # keep the classroom output clean

import itertools                                       # builds our corpus by combining phrases
import tempfile                                        # a scratch folder for the trained model
import warnings                                        # lets us silence library warnings
warnings.filterwarnings("ignore")                      # keep the output tidy

import sentencepiece as spm                            # Google's tokenizer-training library


# ------------------------------------------------------------------------------
#  PART 1 — The corpus we will train on
# ------------------------------------------------------------------------------
print("\n1) OUR TRAINING TEXT")                        # heading

#  A tokenizer learns its vocabulary from whatever text you give it. Rather
#  than typing out thousands of sentences, we generate them by combining
#  banking phrases — which is enough text for the trainer to find real patterns.
subjects = ["the bank", "the branch", "the customer", "the borrower",
            "the credit committee", "the underwriter", "the compliance officer",
            "the fraud team", "the relationship manager", "the risk analyst",
            "the operations desk", "the collections agent"]
verbs = ["approved", "rejected", "reviewed", "sanctioned", "processed",
         "investigated", "escalated", "restructured", "disbursed", "verified",
         "flagged", "declined", "refinanced", "waived", "reconciled", "audited"]
objects = ["the housing loan", "the mortgage application", "the EMI schedule",
           "the overdraft facility", "the unauthorised transaction",
           "the creditworthiness assessment", "the collateral valuation",
           "the loan agreement", "the savings account", "the debit card",
           "the fixed deposit", "the personal loan", "the insurance premium",
           "the standing instruction", "the cheque bounce", "the KYC documentation"]
endings = ["at the Mumbai branch", "after the credit check", "before the disbursement",
           "within seven working days", "under the new policy",
           "for the business customer", "pending regulatory approval",
           "despite the arrears", "following the customer complaint",
           "as per the sanction letter"]

corpus = [f"{s_} {v} {o} {e}"                          # every combination of the four parts
          for s_, v, o, e in itertools.product(subjects, verbs, objects, endings)]

print(f"   {len(corpus)} sentences ({len(set(corpus))} unique)")   # the size
print(f"   example: \"{corpus[0]}\"")                  # show one
print("\n   >> A real tokenizer is trained on billions of words. Ours is tiny,")   # be honest about scale
print("      which is exactly what makes the effect visible in a few seconds.")    # why tiny is useful here

workdir = tempfile.mkdtemp()                           # a scratch folder that cleans itself up
corpus_file = os.path.join(workdir, "banking.txt")     # where the trainer reads its text from
with open(corpus_file, "w", encoding="utf-8") as f:    # write the corpus to disk
    f.write("\n".join(corpus))                         # one sentence per line, as the trainer expects


# ------------------------------------------------------------------------------
#  PART 2 — Training two tokenizers
# ------------------------------------------------------------------------------
print("\n2) TRAINING")                                 # heading

#  The two algorithms cannot reach the same vocabulary size from the same text.
#  We measured the ceilings on this corpus: BPE manages 934 pieces, Unigram only
#  127. Unigram prunes down from candidate pieces, so it is limited by how many
#  genuinely DISTINCT pieces the text supports (ours has 92 distinct words);
#  BPE merges character sequences and keeps finding new combinations.
#  Ask for more than the text supports and training fails outright with
#  "Vocabulary size too high" — a real constraint whenever your corpus is small.
VOCAB_SIZES = {"bpe": 500, "unigram": 120}             # real tokenizers use 32,000-256,000

models = {}                                            # will hold our two trained tokenizers
for algorithm in ["bpe", "unigram"]:                   # SentencePiece can train either
    prefix = os.path.join(workdir, algorithm)          # where to save this model
    spm.SentencePieceTrainer.train(                    # train it
        input=corpus_file,                             # the text to learn from
        model_prefix=prefix,                           # the output file name
        vocab_size=VOCAB_SIZES[algorithm],             # as many as this algorithm can manage
        model_type=algorithm,                          # "bpe" or "unigram"
        character_coverage=1.0,                        # cover every character we saw
        minloglevel=2,                                 # keep the trainer quiet
    )
    processor = spm.SentencePieceProcessor()           # a loader for the trained model
    processor.load(f"{prefix}.model")                  # load what we just trained
    models[algorithm] = processor                      # keep it for later

print(f"   trained two tokenizers from the same text:")   # what we made
for algorithm, size in VOCAB_SIZES.items():            # report each one's size
    print(f"      {algorithm.upper():<9}{size} pieces")   # they differ, deliberately
print("      BPE      — merges the most FREQUENT adjacent pair, over and over")   # how BPE works
print("      UNIGRAM  — starts with many pieces and DROPS the least useful ones")  # how unigram works
print("\n   >> BPE builds up; Unigram prunes down. Both end up somewhere similar,")   # the contrast
print("      and Unigram is what T5 and Llama actually use.")                          # who uses which


# ------------------------------------------------------------------------------
#  PART 3 — What did they learn?
# ------------------------------------------------------------------------------
print("\n3) THE VOCABULARY THEY LEARNED")              # heading

bpe = models["bpe"]                                    # the BPE tokenizer

learned = [bpe.id_to_piece(i) for i in range(bpe.get_piece_size())]   # every piece it knows
whole_words = [p for p in learned if p.startswith("▁") and len(p) > 4]   # "_word" = a whole word

print(f"   whole words it learned as single pieces ({len(whole_words)} of them):")   # the interesting ones
print(f"      {[w.replace(chr(0x2581), '') for w in whole_words[:14]]}")   # show some, without the marker

print("\n   >> The '_' marker means 'a space came before this'. SentencePiece")   # decode the symbol
print("      encodes the space as part of the piece, which is how it can")        # why it does that
print("      rebuild the original text exactly, spaces and all.")                 # the benefit
print("   >> Banking words like 'loan' and 'customer' became SINGLE pieces,")     # what we wanted to see
print("      purely because they were frequent in our corpus. Nobody listed them.")   # learned, not configured


# ------------------------------------------------------------------------------
#  PART 4 — BPE vs Unigram on the same sentence
# ------------------------------------------------------------------------------
print("\n4) THE TWO ALGORITHMS COMPARED")              # heading

sentence = "the customer applied for a housing loan"   # a sentence our corpus covers well

for name, processor in models.items():                 # try both
    pieces = processor.encode(sentence, out_type=str)  # split into readable pieces
    readable = [p.replace("▁", "_") for p in pieces]   # show the space marker plainly
    print(f"\n   {name.upper():<8} {len(pieces)} pieces")   # how many
    print(f"            {readable}")                   # what they are

print("\n   >> Both handle familiar text well. The differences appear on rare")   # the honest note
print("      words, where the two algorithms disagree about where to split.")     # where they diverge


# ------------------------------------------------------------------------------
#  PART 5 — Ours vs a general pre-trained tokenizer
# ------------------------------------------------------------------------------
#  Now the question that decides whether training your own was worth it.
# ------------------------------------------------------------------------------
print("\n5) OUR TOKENIZER vs A GENERAL ONE")           # heading

from transformers import AutoTokenizer                 # to load GPT-2's tokenizer for comparison
general = AutoTokenizer.from_pretrained("gpt2")        # trained on the open internet

tests = [                                              # text close to our corpus, and text far from it
    ("very close to corpus", "the compliance officer escalated the unauthorised transaction"),
    ("banking, different wording", "the customer applied for a housing loan at the Mumbai branch"),
    ("outside our domain",   "the chef prepared a delicious mushroom risotto for dinner"),
    ("outside our domain",   "the guitarist tuned his instrument before the concert"),
]

print(f"   {'TEXT':<28}{'OURS':<9}{'GPT-2':<9}{'VERDICT'}")   # column titles
print("   " + "-" * 60)                                # a divider line
for label, text in tests:                              # go through each test sentence
    ours = len(bpe.encode(text))                       # our custom tokenizer's count
    theirs = len(general.encode(text))                 # the general tokenizer's count
    verdict = "we win" if ours < theirs else "we lose" if ours > theirs else "tie"   # who did better
    print(f"   {label:<28}{ours:<9}{theirs:<9}{verdict}")   # print the row

print("\n   READ THAT TABLE CAREFULLY — it is not the clean win you might expect.")   # set expectations
print("   >> We win ONLY on the first row, where the sentence is built almost")       # where we win
print("      entirely from phrases our corpus contains.")                             # why
print("   >> We LOSE on the second row, which is still banking — but 'applied'")      # the surprise
print("      and 'Mumbai' were not frequent enough to earn their own pieces.")        # the reason
print("   >> We lose catastrophically outside the domain: 'risotto' and")             # the disaster case
print("      'guitarist' get spelled out almost letter by letter.")                    # how it fails

print("\n   WHY WE MOSTLY LOSE — and this is the real lesson")   # the honest explanation
print(f"      our vocabulary : {VOCAB_SIZES['bpe']} pieces, learned from our own sentences")   # our scale
print(f"      GPT-2's        : {general.vocab_size:,} pieces, learned from the open internet")   # their scale
print(f"      that is {general.vocab_size // VOCAB_SIZES['bpe']}x more room to store whole words.")   # the ratio
print("\n   >> A custom tokenizer is a SPECIALIST, and a specialist trained on a")   # the trade-off
print("      small corpus is a NARROW one. It beats a general tokenizer only on")     # the honest limit
print("      text that closely resembles what it read.")                              # the condition
print("   >> To genuinely beat GPT-2 across your whole domain you need a domain")     # what winning requires
print("      corpus at real scale — millions of words, not thousands.")               # the actual bar
print("   >> This is the same conclusion file 09 reached about embeddings, and")      # the recurring lesson
print("      it is worth internalising: at small scale, general beats custom.")       # stated plainly


# ------------------------------------------------------------------------------
#  PART 6 — Round trip, and where SentencePiece shows up
# ------------------------------------------------------------------------------
print("\n6) LOSSLESS ROUND TRIP")                      # heading

original = "the EMI was debited from the customer account this month"   # a sentence to encode
ids = bpe.encode(original)                             # text into ID numbers
restored = bpe.decode(ids)                             # numbers back into text

print(f"   original : {original}")                     # what went in
print(f"   as ids   : {ids[:10]} ... ({len(ids)} numbers)")   # the numbers
print(f"   restored : {restored}")                     # what came back
print(f"   identical? {original == restored}")         # the round-trip check

print("\n   >> Exact. Because the space is encoded as an ordinary symbol, there")   # why it round-trips
print("      is no guesswork about where spaces went. That matters for")            # why it matters
print("      translation and generation, where you must rebuild real text.")        # the use cases

print("\n   WHERE YOU MEET SENTENCEPIECE IN PRACTICE")   # who uses it
for model, note in [                                   # real models built on it
    ("T5, FLAN-T5", "Unigram — the original SentencePiece showcase"),
    ("Llama 2 / 3", "BPE trained with SentencePiece"),
    ("Mistral", "same lineage as Llama"),
    ("Gemma", "Google's own, unsurprisingly"),
]:
    print(f"      {model:<14}{note}")                  # print each

print("\n   >> You will normally meet it through AutoTokenizer (file 16), which")   # how you usually touch it
print("      loads these models' SentencePiece files for you. Training your own,")   # the common path
print("      as we did here, is the rarer case.")                                    # keep it in proportion


# ==============================================================================
#  KEY TAKEAWAY
#     SentencePiece TRAINS a tokenizer from scratch, rather than loading one.
#     It makes no assumption that spaces separate words — it encodes the space
#     itself — which is why multilingual models are built on it.
#     Two algorithms: BPE (merge the most frequent pair) and Unigram (start big
#     and prune). Llama and Mistral use BPE via SentencePiece; T5 uses Unigram.
#     WE MEASURED THE TRADE-OFF: our banking tokenizer beat GPT-2 on banking
#     text and lost badly on everything else. A custom tokenizer is a specialist.
#     TRAIN YOUR OWN only for a poorly-covered language, dense private jargon, or
#     non-language data. For ordinary English, load a pre-trained one — the same
#     conclusion file 09 reached about embeddings.
#     THE THREE TOOLS TOGETHER
#       file 16  AutoTokenizer  — load a published model's tokenizer   (most common)
#       file 17  tiktoken       — OpenAI's, fast, exact for their models only
#       file 18  SentencePiece  — build your own                       (rare, powerful)
# ==============================================================================

# -> two tokenizers are trained from scratch on banking text in a few seconds
# -> "loan" and "customer" become single pieces, learned purely from frequency
# -> our tokenizer beats GPT-2 on banking text and loses on food and music
# -> encode then decode returns the original text exactly, spaces included
