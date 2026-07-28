# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 10 — TOKENIZATION STRATEGIES
# ============================================================================
#
#  WE DID TOKENIZATION ON DAY 1 — SO WHY AGAIN?
#     Day 1 file 01 split text into whole words. Right place to start, fatal
#     flaw for a language model: English has millions of word forms and new
#     ones appear daily — brand names, typos, product codes, "de-risking".
#     A slot per word would need millions of slots and would STILL meet an
#     unknown word on its first day in production.
#
#  THE FIX: SUB-WORDS
#     Keep common words whole, break rare ones into pieces.
#         "loan"         -> ["loan"]                    common, kept whole
#         "unaffordable" -> ["una","ff","ord","able"]   rare, split up
#     Now ~50,000 pieces can spell ANY word, including ones never seen.
#     Nothing is ever unknown again. This is why ChatGPT can handle your
#     surname and your internal product codes.
#
#  THE TWO RECIPES
#     BPE       used by GPT, Claude, Llama. Start from characters and
#               repeatedly merge the most FREQUENT adjacent pair.
#     WORDPIECE used by BERT. Nearly the same, but merges the pair that most
#               improves prediction rather than the most frequent one. Marks
#               continuations with "##".
#
#  WHY A BANK CARES
#     You are billed per TOKEN, not per word. Token count decides your cost,
#     your latency, and whether a prompt fits at all. We measure that below.
#
#  ABOUT THIS FILE
#     Build BPE by hand so the merging is not mysterious, compare real GPT and
#     BERT tokenizers, watch what happens to jargon and to other languages,
#     then convert tokens into money.
# ============================================================================

import os   # lets us set options before the libraries load
os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # tell the libraries to print only real errors, not chatty notices
os.environ["TOKENIZERS_PARALLELISM"] = "false"   # avoid a noisy threading warning from the tokenizer library
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # switch off download progress bars, which clutter a classroom screen

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")   # keep the classroom output clean

from collections import Counter   # a handy tool for counting how often things appear
from transformers import AutoTokenizer   # fetches the exact tokenizer any published model was trained with

from lesson_data import TOKENIZER_SAMPLES   # text in five styles and languages


# ----------------------------------------------------------------------------
#  PART 1 — Building BPE by hand
# ----------------------------------------------------------------------------
#  A tiny corpus where "loan" is common and its variants are rarer.
corpus = ["loan"] * 8 + ["loans"] * 5 + ["loaned"] * 3 + ["low"] * 4   # a tiny word list where 'loan' is common and its variants are rarer
words = [list(w) + ["</w>"] for w in corpus]   # start from characters

print("\n1) BPE BY HAND")   # a heading for the by-hand version
print(f"   corpus: {dict(Counter(corpus))}")   # show the word list and how often each word appears
print(f"   'loan' starts as: {' '.join(words[0])}")   # show 'loan' as it starts out, split into single characters
print(f"\n   {'MERGE':<7}{'PAIR':<20}{'SEEN':<7}'loan' NOW")   # column headings for the table below
for step in range(1, 7):   # do six rounds of merging
    pairs = Counter()   # start a fresh count of every neighbouring pair
    for word in words:                     # count every adjacent pair
        for i in range(len(word) - 1):   # look at each neighbouring pair inside this word
            pairs[(word[i], word[i + 1])] += 1   # record that we saw this pair once more
    if not pairs:   # nothing left to merge
        break   # so stop early
    best, count = pairs.most_common(1)[0]  # the most frequent pair wins
    merged = best[0] + best[1]   # glue the two winning symbols into one new symbol

    rebuilt = []   # somewhere to rebuild the word list with that pair merged
    for word in words:                     # glue that pair together everywhere
        new_word, i = [], 0   # build this word up again, symbol by symbol
        while i < len(word):   # walk along the word
            if i < len(word) - 1 and (word[i], word[i + 1]) == best:   # we have found the winning pair right here
                new_word.append(merged)   # add the merged symbol instead of the two originals
                i += 2   # and skip past both of them
            else:   # this is not the winning pair
                new_word.append(word[i])   # so keep the symbol exactly as it is
                i += 1   # and move along one
        rebuilt.append(new_word)   # store the rebuilt word
    words = rebuilt   # the word list is now one merge further along
    print(f"   {step:<7}{str(best):<20}{count:<7}{' '.join(words[0])}")   # print the round, the winning pair, its count, and how 'loan' looks now

#  "loan" started as four separate characters and became a SINGLE token,
#  purely because it appeared often. Nobody added it to a list.
#  Real tokenizers do exactly this, tens of thousands of times, over a corpus
#  of billions of words. That is the entire algorithm.


# ----------------------------------------------------------------------------
#  PART 2 — Real tokenizers on banking text
# ----------------------------------------------------------------------------
gpt2 = AutoTokenizer.from_pretrained("gpt2")           # BPE
bert = AutoTokenizer.from_pretrained("bert-base-uncased")   # WordPiece

print("\n2) GPT-2 (BPE) vs BERT (WordPiece)")   # a heading for the comparison between two real tokenizers
for label in ["plain English", "rare words"]:   # two of the sample styles from the shared data file
    text = TOKENIZER_SAMPLES[label]   # look this sample up
    print(f"\n   {label}: {text[:56]}")   # print which style it is and the first part of the text
    print(f"      gpt2: {gpt2.tokenize(text)[:10]}")   # show the first ten pieces GPT-2 cut this text into
    print(f"      bert: {bert.tokenize(text)[:10]}")   # show the first ten pieces BERT cut the same text into

#  BERT marks continuations with "##"; GPT-2 marks word starts with a leading
#  space. Different conventions, identical idea.
#  Notice the rare banking words shatter into several pieces each, while
#  everyday words survive whole.


# ----------------------------------------------------------------------------
#  PART 3 — Token count is your bill
# ----------------------------------------------------------------------------
print("\n3) WHAT DIFFERENT TEXT COSTS")   # a heading for the cost-per-style table
print(f"   {'STYLE':<17}{'WORDS':<8}{'TOKENS':<9}TOKENS PER WORD")   # column headings for the table below
for label, text in TOKENIZER_SAMPLES.items():   # go through all five styles and languages
    n_words = max(1, len(text.split()))   # count the words, with a floor so we never divide by zero
    n_tokens = len(gpt2.encode(text))   # count the pieces GPT-2 would charge for
    print(f"   {label:<17}{n_words:<8}{n_tokens:<9}{n_tokens / n_words:.1f}")   # print the style, both counts, and the pieces used per word

#  READ THE LAST COLUMN. Plain English costs a little over one token per word.
#  Code costs more. Hindi costs FAR more, because GPT-2's vocabulary was built
#  mostly from English text and has to spell other scripts out almost
#  character by character.
#
#  WHY THIS MATTERS FOR AN INDIAN BANK: the same message costs several times
#  more to process in Hindi than in English. That is a real line in a real
#  budget, and it is invisible until you measure it.


# ----------------------------------------------------------------------------
#  PART 4 — Turning tokens into money
# ----------------------------------------------------------------------------
COMPLAINT = ("Dear customer, your housing loan application has been approved. "   # one realistic customer letter, written across two lines
             "The EMI of Rs.45,000 will be debited on the 5th of each month.")
tokens = len(gpt2.encode(COMPLAINT))   # count how many pieces that letter costs
PRICE = 3.00                               # dollars per million tokens, example

print("\n4) TOKENS INTO MONEY")   # a heading for the money part
print(f"   one message = {tokens} tokens")   # print the piece count for one letter
for volume in [1_000, 100_000, 1_000_000]:   # three increasing volumes of letters
    total = tokens * volume   # total pieces at this volume
    print(f"   {volume:>9,} messages = {total:>12,} tokens"   # print the volume, the total pieces, and what they would cost
          f" = ${total / 1_000_000 * PRICE:,.2f}")

#  That is an ESTIMATE using GPT-2's tokenizer. If your model is not GPT-2 the
#  real number differs — Day 1 file 17 measured tiktoken undercounting Claude
#  by a third, always in the same direction.
#  THE RULE: use the tokenizer that belongs to your model, or read the token
#  count back from the API response. File 15 turns this into a real decision.


# ============================================================================
#  KEY TAKEAWAY
#     Sub-word tokenization means no word is ever unknown, at the cost of rare
#     words consuming several tokens each.
#     BPE and WordPiece both learn their vocabulary from data — nobody writes
#     the list. And the token count IS your bill, so measuring it before you
#     spend is the cheapest optimisation available.
#     WATCH NON-ENGLISH TEXT. It costs multiples of the same message in
#     English, and nothing warns you.
# ============================================================================

# -> "loan" became a single token by being merged, not by being listed
# -> BERT marks continuations "##"; GPT-2 marks word starts with a space
# -> Hindi costs several times more tokens than the same meaning in English
# -> token count decides cost, latency and whether the prompt fits at all
