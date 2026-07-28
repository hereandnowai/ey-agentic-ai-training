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

nltk.download("reuters", quiet=True)   # the financial news corpus we also used in file 09
random.seed(42)                           # so your output matches these notes


# ----------------------------------------------------------------------------
#  PART 1 — N-grams by hand
# ----------------------------------------------------------------------------
DEMO = "the bank approved the housing loan today".split()   # one short sentence, already cut into separate words

print("\n1) N-GRAMS BY HAND")   # a heading for this first part
print("   sentence:", " ".join(DEMO))   # show the sentence glued back together so it is readable
for n, label in [(2, "bigrams"), (3, "trigrams")]:   # do it twice: windows of two words, then windows of three
    print(f"   {label}:", [" ".join(g) for g in ngrams(DEMO, n)][:4], "...")   # print the first four windows of this size

#  That is all an n-gram is: a window of n words, slid along one step at a time.


# ----------------------------------------------------------------------------
#  PART 2 — Learning from real financial news
# ----------------------------------------------------------------------------
#  `followers` maps a word PAIR to a count of everything that followed it.
#  That table is the model's entire knowledge. There is nothing else.
followers = defaultdict(Counter)   # an empty table: for each word pair, what words came next and how often
words_read = 0   # a running total of how much text we have read

for sent in reuters.sents()[:8000]:       # 8,000 sentences is plenty to learn
    clean = [w.lower() for w in sent if w.isalpha() and len(w) > 1]   # keep real words only, dropping punctuation and stray single letters
    marked = ["<START>"] + clean + ["<END>"]   # mark where sentences begin/end
    words_read += len(marked)   # add this sentence's length to the running total
    for a, b, c in ngrams(marked, 3):     # slide a 3-word window
        followers[(a, b)][c] += 1         # after the pair (a,b) we saw c

print("\n2) LEARNING FROM REUTERS")   # a heading for the learning part
print(f"   {words_read:,} words read, {len(followers):,} word pairs learned")   # show how much text we read and how many word pairs we now know


# ----------------------------------------------------------------------------
#  PART 3 — Inside the table
# ----------------------------------------------------------------------------
print("\n3) WHAT THE MODEL KNOWS")   # a heading for looking inside the table
for pair in [("the", "bank"), ("interest", "rates")]:   # two interesting two-word starting points
    options = followers[pair]   # look up everything that followed this pair, with counts
    total = sum(options.values())   # add those counts up, so we can work out percentages
    print(f"   after '{pair[0]} {pair[1]}':")   # print the pair we are asking about
    for word, count in options.most_common(4):   # take the four commonest continuations
        share = count / total   # what fraction of the time this word came next
        print(f"      {word:<12}{count:>4}  {share:>4.0%}  {'#' * int(share * 40)}")   # print the word, its count, its share, and a bar you can eyeball

#  This is the model's ENTIRE knowledge: counts of what follows what. There is
#  no understanding here whatsoever. Only arithmetic.


# ----------------------------------------------------------------------------
#  PART 4 — Generating text, with 1 word of memory and with 2
# ----------------------------------------------------------------------------
def pick(options):   # a helper that picks a next word at random, favouring common ones
    #  choose a next word at random, favouring the ones seen more often
    return random.choices(list(options), weights=list(options.values()))[0]   # make the weighted random choice and hand back the single word


def generate(pair, length=22):   # generate text with a memory of TWO words
    #  MEMORY OF TWO WORDS: the next word depends on the previous two
    a, b = pair   # start from the two words we were given
    out = [a, b]   # the sentence we are building up
    for _ in range(length):   # keep adding words until we reach the length asked for
        options = followers.get((a, b))   # look up what usually follows this pair of words
        if not options:                   # a pair we have never seen — stop
            break   # we have never seen this pair, so we have nothing to go on
        nxt = pick(options)   # otherwise pick a next word, favouring the common ones
        if nxt == "<END>":   # the model has decided the sentence is finished
            break   # so stop building
        out.append(nxt)   # add the chosen word to the sentence
        a, b = b, nxt                     # slide the window and repeat
    return " ".join(out)   # glue the words together into readable text


#  MEMORY OF ONE WORD, for comparison: collapse the pairs down to single words
single = defaultdict(Counter)   # a second table, this time keyed on ONE word instead of a pair
for (a, _b), options in followers.items():   # go through every pair we learned
    single[a].update(options)   # fold its followers into the single-word table, forgetting the pair


def generate_single(word, length=22):   # generate text with a memory of only ONE word, for comparison
    out = [word]   # start from the single word we were given
    for _ in range(length):   # keep adding words until we reach the length asked for
        options = single.get(word)   # look up what usually follows this one word
        if not options:   # we have never seen this word, so there is nothing to add
            break   # stop building
        nxt = pick(options)   # otherwise pick a next word, favouring the common ones
        if nxt == "<END>":   # the model has decided the sentence is finished
            break   # so stop here
        out.append(nxt)   # add the chosen word to the sentence
        word = nxt   # slide along: this word becomes the starting point for the next one
    return " ".join(out)   # glue the words together into readable text


print("\n4) MEMORY OF 1 WORD vs 2 WORDS")   # a heading for the comparison between one and two words of memory
print("   1 word :", generate_single("the"))   # generate a sentence using only one word of memory
print("   2 words:", generate(("the", "bank")))   # generate a sentence using two words of memory — compare them

#  The 2-word model is noticeably more coherent.
#  MORE CONTEXT = BETTER PREDICTIONS. Remember that sentence; it is the reason
#  the entire field moved towards transformers.


# ----------------------------------------------------------------------------
#  PART 5 — THE WALL: why n-grams could never become ChatGPT
# ----------------------------------------------------------------------------
#  A single sentence stops when the model picks "<END>", so to watch it drift
#  we need a longer passage. When one sentence finishes we start another —
#  exactly what a chatbot does when asked for several paragraphs.
starts = [p for p in followers if p[0] == "<START>"]   # collect every pair that a real news sentence actually began with


def passage(total=60):   # build a longer passage made of several sentences
    a, b = random.choice(starts)   # begin the way some real news sentence began
    out = [b]   # the passage so far, skipping the invisible start marker
    while len(out) < total:   # keep going until the passage is long enough
        options = followers.get((a, b))   # look up what usually follows this pair
        if not options:                   # dead end — begin a fresh sentence
            a, b = random.choice(starts)   # a dead end we have never seen, so begin a fresh sentence
            continue   # and carry on building from there
        nxt = pick(options)   # otherwise pick the next word, favouring common ones
        if nxt == "<END>":                # sentence finished — start another
            out.append(".")   # mark the full stop where the sentence finished
            a, b = random.choice(starts)   # choose a fresh sentence opening
            out.append(b)   # and start the new sentence with its first word
            continue   # carry on building the passage
        out.append(nxt)   # add the chosen word to the passage
        a, b = b, nxt   # slide the two-word window along and repeat
    return " ".join(out)   # glue the whole passage together into readable text


print("\n5) A LONGER PASSAGE — WATCH IT DRIFT")   # a heading for the long passage
print("  ", passage())   # print the passage — read it and watch the topic wander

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
