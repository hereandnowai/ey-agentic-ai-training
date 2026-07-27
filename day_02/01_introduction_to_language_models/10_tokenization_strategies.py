# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 10 — TOKENIZATION STRATEGIES
# ==============================================================================
#
#  WE ALREADY DID TOKENIZATION — SO WHY AGAIN?
#     Day 1 file 01 split text into whole words. That was the right place to
#     start, but it has a fatal flaw for a language model.
#
#  THE FLAW: YOU CANNOT HAVE A SLOT FOR EVERY WORD
#     English has millions of word forms, and new ones appear constantly:
#     brand names, typos, product codes, "unfundable", "de-risking". A model
#     with one slot per word would need a vocabulary of millions — enormously
#     expensive — and would STILL meet an unknown word on its first day in
#     production. Every unknown word becomes [UNK] and its meaning is lost.
#
#  THE SOLUTION: SPLIT INTO SUB-WORDS
#     Keep common words whole, and break rare words into meaningful pieces.
#         "loan"           -> ["loan"]                 common, kept whole
#         "unaffordable"   -> ["una", "ff", "ord", "able"]   rare, split up
#     Now a vocabulary of about 50,000 pieces can spell ANY word, including ones
#     it has never seen. Nothing is ever [UNK] again.
#     This is why ChatGPT can handle your surname and your internal product codes.
#
#  THE TWO MAIN RECIPES
#     BPE (Byte Pair Encoding) — used by GPT, Claude, Llama.
#         Start with characters. Repeatedly merge the most FREQUENT adjacent
#         pair. Do that 50,000 times. Common sequences become single tokens.
#     WORDPIECE — used by BERT.
#         Very similar, but it merges the pair that most improves the model's
#         ability to predict text, rather than simply the most frequent pair.
#         It marks continuations with "##".
#
#  WHY YOU SHOULD CARE COMMERCIALLY
#     You are billed per TOKEN, not per word. Token count decides your cost, your
#     latency, and whether your prompt fits the context window. A prompt that
#     tokenizes badly costs more for the same meaning. We measure that below.
#
#  ABOUT THIS FILE
#     We build BPE by hand so the merging is not mysterious, then compare real
#     GPT and BERT tokenizers on banking text, look at what happens to domain
#     jargon and numbers, and finish by converting tokens into money.
#
#  NOTE: the first run downloads a few MB of tokenizer files. No API key needed.
# ==============================================================================

import os                                              # lets us set options before the libraries load
os.environ["TRANSFORMERS_VERBOSITY"] = "error"         # only show real errors
os.environ["TOKENIZERS_PARALLELISM"] = "false"         # avoid a noisy threading warning
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"       # keep the classroom output clean

import warnings                                        # lets us silence library warnings
warnings.filterwarnings("ignore")                      # keep the output tidy

from collections import Counter                        # counts how often things appear
from transformers import AutoTokenizer                 # loads a real tokenizer by name
from observability import observe            # our one-line tracing helper (from Day 1)


# ------------------------------------------------------------------------------
#  PART 1 — Building BPE by hand
# ------------------------------------------------------------------------------
#  BPE has one rule, applied over and over: find the most common adjacent pair
#  of symbols and glue it into a single new symbol. That is the entire algorithm.
# ------------------------------------------------------------------------------
print("\n1) BUILDING BPE BY HAND")                     # heading

corpus = ["loan"] * 8 + ["loans"] * 5 + ["loaned"] * 3 + ["low"] * 4 + ["lower"] * 2   # a tiny word list

words = [list(word) + ["</w>"] for word in corpus]     # split every word into characters; </w> marks the end
print(f"   our tiny corpus: {dict(Counter(corpus))}")  # show the words and their counts
print(f"   starting point (characters): {' '.join(words[0])}")   # how "loan" begins

print(f"\n   {'MERGE':<8}{'MOST COMMON PAIR':<22}{'SEEN':<7}{'\"loan\" NOW LOOKS LIKE'}")   # column titles
print("   " + "-" * 66)                                # a divider line

for merge_number in range(1, 7):                       # perform six merges
    pairs = Counter()                                  # count every adjacent pair in the corpus
    for word in words:                                 # look at each word
        for i in range(len(word) - 1):                 # and each neighbouring pair inside it
            pairs[(word[i], word[i + 1])] += 1         # record that we saw this pair

    if not pairs:                                      # nothing left to merge
        break                                          # stop early

    best_pair, count = pairs.most_common(1)[0]         # the most frequent adjacent pair
    merged = best_pair[0] + best_pair[1]               # glue the two symbols together

    new_words = []                                     # rebuild the corpus with that pair merged
    for word in words:                                 # for each word
        new_word, i = [], 0                            # build it symbol by symbol
        while i < len(word):                           # walk along the word
            if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:   # found the pair
                new_word.append(merged)                # add the merged symbol
                i += 2                                 # and skip both originals
            else:                                      # not the pair
                new_word.append(word[i])               # keep the symbol as it is
                i += 1                                 # move on
        new_words.append(new_word)                     # store the rebuilt word
    words = new_words                                  # the corpus is now one merge further along

    example = " ".join(words[0])                       # how "loan" looks after this merge
    print(f"   {merge_number:<8}{str(best_pair):<22}{count:<7}{example}")   # print the row

print("\n   >> 'loan' started as 4 separate characters and became a SINGLE token,")   # what happened
print("      purely because it appeared often. Nobody added it to a list.")            # the key insight
print("   >> Do this 50,000 times on the whole internet and you get the")              # scaling up
print("      vocabulary that GPT and Claude actually use.")                            # the real thing


# ------------------------------------------------------------------------------
#  PART 2 — Real tokenizers on banking text
# ------------------------------------------------------------------------------
print("\n2) REAL TOKENIZERS COMPARED")                 # heading
print("   loading GPT-2 (BPE) and BERT (WordPiece)...\n")   # what we are loading

bpe = AutoTokenizer.from_pretrained("gpt2")            # BPE, as used by GPT-family models
wordpiece = AutoTokenizer.from_pretrained("bert-base-uncased")   # WordPiece, as used by BERT

samples = [                                            # words chosen to show different behaviours
    "loan",
    "unaffordable",
    "restructuring",
    "creditworthiness",
    "EMI",
]

print(f"   {'WORD':<20}{'BPE (GPT-2)':<38}{'WORDPIECE (BERT)'}")   # column titles
print("   " + "-" * 82)                                # a divider line
for word in samples:                                   # go through each word
    b = bpe.tokenize(" " + word)                       # BPE: include the leading space (see the note below)
    w = wordpiece.tokenize(word)                       # how WordPiece splits it
    print(f"   {word:<20}{str(b):<38}{w}")             # show both

print("\n   >> Common words stay whole. Rare and compound words get split.")   # the pattern
print("   >> The two recipes disagree about WHERE to split, because they were")  # why they differ
print("      trained on different text with different merge rules.")             # the reason
print("   >> The 'Ġ' in GPT-2 output means 'a space came before this token'.")   # decode the symbol
print("      The '##' in BERT output means 'this continues the previous token'.")  # decode the other

# ---- a gotcha worth knowing about ----------------------------------------------
print("\n   THE LEADING-SPACE TRAP (this catches everyone once)")   # a genuine practical gotcha
print(f"      'loan'  without a leading space -> {bpe.tokenize('loan')}")   # two tokens
print(f"      ' loan' WITH a leading space    -> {bpe.tokenize(' loan')}")   # one token
print("      >> The SAME word costs 2 tokens or 1, depending on whether a space")   # the cost impact
print("         precedes it. To GPT-2 these are genuinely different tokens.")       # why it happens
print("      >> That is why the table above uses the leading-space form: it is")    # our choice explained
print("         how words actually appear in a real sentence.")                     # the realistic case
print("      >> It also explains a classic bug: prompts assembled by gluing")       # a real-world failure
print("         strings together without spaces tokenize worse and cost more.")     # the practical damage


# ------------------------------------------------------------------------------
#  PART 3 — A whole sentence
# ------------------------------------------------------------------------------
print("\n3) TOKENIZING A FULL SENTENCE")               # heading

sentence = "The bank approved a Rs.45,00,000 housing loan at 8.5% interest."   # realistic banking text

print(f"   sentence: {sentence}")                      # show it
print(f"   words (just splitting on spaces): {len(sentence.split())}")   # the human count

for name, tokenizer in [("BPE (GPT-2)", bpe), ("WordPiece (BERT)", wordpiece)]:   # try both
    tokens = tokenizer.tokenize(sentence)              # tokenize it
    print(f"\n   {name}: {len(tokens)} tokens")        # how many tokens it produced
    print(f"      {tokens}")                           # show them

print("\n   >> Far more tokens than words. Numbers and punctuation are expensive.")   # the observation
print("   >> 'Rs.45,00,000' shatters into many tokens because the tokenizer was")     # why
print("      trained mostly on Western text and has never seen that format.")         # the cause
print("   >> THIS IS A REAL COST for an Indian bank: the same information costs")     # the FS consequence
print("      more tokens, and therefore more money, than it would in dollars.")       # made concrete


# ------------------------------------------------------------------------------
#  PART 4 — Tokens are money
# ------------------------------------------------------------------------------
print("\n4) TURNING TOKENS INTO MONEY")               # heading

document = (                                           # a short policy paragraph
    "This agreement is made between the Bank and the Borrower. The Bank sanctions "
    "a housing loan of Rs.85,00,000 at an interest rate of 8.5 percent per annum "
    "for a term of 20 years, effective from 1st August 2026. The Borrower shall "
    "repay the loan in equated monthly instalments as per the schedule attached."
)

with observe("cost a document in tokens", characters=len(document)) as step:   # record this step
    token_count = len(bpe.tokenize(document))          # how many tokens this paragraph costs
    step.result(tokens=token_count, words=len(document.split()))   # record both counts
word_count = len(document.split())                     # how many words a human would count

print(f"   the paragraph has {word_count} words and {token_count} tokens")   # both counts
print(f"   ratio: {token_count / word_count:.2f} tokens per word")           # the multiplier

PRICE_PER_MILLION = 3.00                               # a typical input price in dollars per million tokens

print(f"\n   at ${PRICE_PER_MILLION:.2f} per million input tokens:")   # the pricing assumption
print(f"   {'DOCUMENTS PROCESSED':<24}{'TOKENS':<16}{'COST'}")   # column titles
print("   " + "-" * 50)                                # a divider line
for count in [1, 1_000, 100_000, 1_000_000]:           # increasing volumes
    total_tokens = token_count * count                 # total tokens used
    cost = total_tokens / 1_000_000 * PRICE_PER_MILLION   # what that costs
    print(f"   {count:<24,}{total_tokens:<16,}${cost:,.2f}")   # print the row

print("\n   >> A bank processing a million agreements pays real money for this.")   # the business reality
print("   >> A 20% worse tokenizer means a 20% larger bill, forever.")              # why it compounds
print("   >> It also decides what FITS. A 200,000-token context window holds")      # the other constraint
print(f"      about {200_000 // token_count:,} paragraphs like the one above, not an unlimited number.")   # made concrete


# ------------------------------------------------------------------------------
#  PART 5 — Special tokens
# ------------------------------------------------------------------------------
print("\n5) SPECIAL TOKENS")                           # heading

encoded = wordpiece("The loan was approved.")          # run the full tokenizer, not just the splitter
decoded = wordpiece.convert_ids_to_tokens(encoded["input_ids"])   # turn the numbers back into readable tokens

print("   BERT adds control tokens around your text:")   # what to notice
print(f"      {decoded}")                              # show them
print("\n      [CLS] marks the start — its output is used for classification")   # what CLS is for
print("      [SEP] marks the end, or a boundary between two texts")               # what SEP is for
print("\n   >> These are not words. They are instructions to the model, sharing")   # important distinction
print("      the same vocabulary as ordinary tokens.")                              # how they work
print("   >> Chat models use the same trick for roles. When you send a system")     # the modern equivalent
print("      prompt and a user message, special tokens mark where each begins.")    # what happens under the hood
print("      That is how the model knows who said what — a fact worth remembering")  # why it matters
print("      when we start writing prompts tomorrow on Day 3.")                      # forward link


# ==============================================================================
#  KEY TAKEAWAY
#     Sub-word tokenization solves the impossible-vocabulary problem: keep common
#     words whole, split rare ones into pieces, and you can spell anything with
#     about 50,000 tokens. Nothing is ever unknown.
#     BPE merges the most FREQUENT pair (GPT, Claude, Llama).
#     WordPiece merges the pair that best helps prediction (BERT), marking
#     continuations with "##".
#     TOKENS ARE THE UNIT OF COST, LATENCY AND CONTEXT. Text that tokenizes badly
#     — Indian number formats, code, rare jargon — costs more for the same meaning.
#     Special tokens like [CLS] and [SEP] are instructions sharing the vocabulary,
#     and chat roles work the same way.
#     From Day 3 you will be paying per token for real, so this file is the one
#     to remember when a bill looks larger than expected.
# ==============================================================================

# -> BPE merges characters into "loan" as a single token, learned from frequency
# -> BPE and WordPiece split the same rare words in different places
# -> a banking sentence produces far more tokens than words
# -> "Rs.45,00,000" shatters into many tokens, a real cost for an Indian bank
# -> [CLS] and [SEP] are shown as instructions inside the vocabulary
