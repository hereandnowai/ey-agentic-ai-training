# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 15 — TEXT GENERATION WITH N-GRAMS
# ============================================================================
#
#  WHAT IS AN N-GRAM?
#     A sliding window over words. "the bank approved" contains the bigrams
#     (the, bank) and (bank, approved). That is the whole idea.
#
#  THE ENTIRE ALGORITHM
#     Read a lot of text. Every time you see two words in a row, write down
#     what came next. To generate: look at your last two words, look up the
#     table, pick a next word by those counts, add it, repeat.
#     Predict the next word. Repeat. That is all it is.
#
#  WHY THIS MATTERS ON DAY 1
#     "Predict the next word, repeat" is ALSO an accurate description of GPT
#     and Claude. The objective is identical. What changed is how much the
#     model may look at when it predicts — and you are about to see exactly
#     why that mattered.
#
#  ABOUT THIS FILE
#     N-grams by hand, learning from real financial news, inside the table,
#     generating text, memory of 1 word vs 2, and the drift that killed this
#     approach and created the transformer.
# ============================================================================

import random                             # for weighted random choices
from collections import Counter, defaultdict   # containers for counting
import nltk                               # the classic toolkit for text
from nltk.corpus import reuters           # the financial news from file 09
from nltk.util import ngrams              # builds the sliding windows for us

nltk.download("reuters", quiet=True)
random.seed(42)                           # so your output matches these notes


# ----------------------------------------------------------------------------
#  PART 1 — N-grams by hand
# ----------------------------------------------------------------------------
DEMO = "the bank approved the housing loan today".split()

print("\n1) N-GRAMS BY HAND")
print("   sentence:", " ".join(DEMO))
for n, label in [(2, "bigrams"), (3, "trigrams")]:
    print(f"   {label}:", [" ".join(g) for g in ngrams(DEMO, n)][:4], "...")

#  That is all an n-gram is: a window of n words, slid along one step at a time.


# ----------------------------------------------------------------------------
#  PART 2 — Learning from real financial news
# ----------------------------------------------------------------------------
#  `followers` maps a word PAIR to a count of everything that followed it.
#  That table is the model's entire knowledge. There is nothing else.
followers = defaultdict(Counter)
words_read = 0

for sent in reuters.sents()[:8000]:       # 8,000 sentences is plenty to learn
    clean = [w.lower() for w in sent if w.isalpha() and len(w) > 1]
    marked = ["<START>"] + clean + ["<END>"]   # mark where sentences begin/end
    words_read += len(marked)
    for a, b, c in ngrams(marked, 3):     # slide a 3-word window
        followers[(a, b)][c] += 1         # after the pair (a,b) we saw c

print("\n2) LEARNING FROM REUTERS")
print(f"   {words_read:,} words read, {len(followers):,} word pairs learned")


# ----------------------------------------------------------------------------
#  PART 3 — Inside the table
# ----------------------------------------------------------------------------
print("\n3) WHAT THE MODEL KNOWS")
for pair in [("the", "bank"), ("interest", "rates")]:
    options = followers[pair]
    total = sum(options.values())
    print(f"   after '{pair[0]} {pair[1]}':")
    for word, count in options.most_common(4):
        share = count / total
        print(f"      {word:<12}{count:>4}  {share:>4.0%}  {'#' * int(share * 40)}")

#  This is the model's ENTIRE knowledge: counts of what follows what. There is
#  no understanding here whatsoever. Only arithmetic.


# ----------------------------------------------------------------------------
#  PART 4 — Generating text, with 1 word of memory and with 2
# ----------------------------------------------------------------------------
def pick(options):
    #  choose a next word at random, favouring the ones seen more often
    return random.choices(list(options), weights=list(options.values()))[0]


def generate(pair, length=22):
    #  MEMORY OF TWO WORDS: the next word depends on the previous two
    a, b = pair
    out = [a, b]
    for _ in range(length):
        options = followers.get((a, b))
        if not options:                   # a pair we have never seen — stop
            break
        nxt = pick(options)
        if nxt == "<END>":
            break
        out.append(nxt)
        a, b = b, nxt                     # slide the window and repeat
    return " ".join(out)


#  MEMORY OF ONE WORD, for comparison: collapse the pairs down to single words
single = defaultdict(Counter)
for (a, _b), options in followers.items():
    single[a].update(options)


def generate_single(word, length=22):
    out = [word]
    for _ in range(length):
        options = single.get(word)
        if not options:
            break
        nxt = pick(options)
        if nxt == "<END>":
            break
        out.append(nxt)
        word = nxt
    return " ".join(out)


print("\n4) MEMORY OF 1 WORD vs 2 WORDS")
print("   1 word :", generate_single("the"))
print("   2 words:", generate(("the", "bank")))

#  The 2-word model is noticeably more coherent.
#  MORE CONTEXT = BETTER PREDICTIONS. Remember that sentence; it is the reason
#  the entire field moved towards transformers.


# ----------------------------------------------------------------------------
#  PART 5 — THE WALL: why n-grams could never become ChatGPT
# ----------------------------------------------------------------------------
#  A single sentence stops when the model picks "<END>", so to watch it drift
#  we need a longer passage. When one sentence finishes we start another —
#  exactly what a chatbot does when asked for several paragraphs.
starts = [p for p in followers if p[0] == "<START>"]


def passage(total=60):
    a, b = random.choice(starts)
    out = [b]
    while len(out) < total:
        options = followers.get((a, b))
        if not options:                   # dead end — begin a fresh sentence
            a, b = random.choice(starts)
            continue
        nxt = pick(options)
        if nxt == "<END>":                # sentence finished — start another
            out.append(".")
            a, b = random.choice(starts)
            out.append(b)
            continue
        out.append(nxt)
        a, b = b, nxt
    return " ".join(out)


print("\n5) A LONGER PASSAGE — WATCH IT DRIFT")
print("  ", passage())

#  Read it. Every individual phrase is grammatical — you could believe any
#  fragment came from real financial news. But the passage as a whole is
#  nonsense: it starts on one company, wanders into an unrelated industry,
#  and ends somewhere else entirely.
#
#  HERE IS EXACTLY WHY, and it is the most important sentence in this file.
#  When this model chooses word 40, it can see words 38 and 39. That is all.
#  Everything before that is gone. It has a memory of TWO WORDS.
#  So it cannot stay on topic, because it does not know what the topic is.
#
#  FIXING THAT MEMORY IS WHAT ATTENTION WAS INVENTED FOR — Day 2. The
#  objective does not change at all; the model simply gets to look at the
#  whole passage instead of the last two words. That one change is the
#  difference between this output and ChatGPT.


# ============================================================================
#  KEY TAKEAWAY
#     An n-gram model is a counting table and a random choice. No neural
#     network, no GPU, no training — and it still produces grammatical text,
#     because grammar is largely local.
#     ITS CEILING is memory: two words of context, so long text drifts.
#     Tomorrow we replace the counting with attention, keep the objective
#     identical, and the same idea scales all the way to a modern LLM.
# ============================================================================

# -> an n-gram is just a sliding window over words
# -> the model's whole knowledge is "after these two words, here is what came
#    next" — after "the bank", the commonest follower is "of" at 52%
# -> two words of memory produce more coherent text than one
# -> a long passage stays locally grammatical and drifts globally off topic
