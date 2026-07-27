# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 15 — TEXT GENERATION USING N-GRAMS
# ==============================================================================
#
#  THE BIG IDEA — AND WHY THIS FILE MATTERS MOST
#     Everything on Day 1 has been about UNDERSTANDING text. This file is about
#     PRODUCING it. And it is the most important file of the day, because the
#     method we build here is the direct ancestor of ChatGPT.
#     Strip away the mathematics and a Large Language Model does exactly one
#     thing: it looks at the words so far and predicts the next one. Then it
#     does it again. And again.
#     That is precisely what we are about to build — in about 40 lines, with no
#     neural network, no training and no GPU.
#
#  WHAT IS AN N-GRAM?
#     An n-gram is simply a run of N words that appear next to each other.
#     Take the sentence "the bank approved the loan":
#       1-grams (unigrams) : "the", "bank", "approved", "the", "loan"
#       2-grams (bigrams)  : "the bank", "bank approved", "approved the", "the loan"
#       3-grams (trigrams) : "the bank approved", "bank approved the", ...
#
#  HOW DOES THAT LET US GENERATE TEXT?
#     We read a large amount of text and simply COUNT what follows what.
#     If "the bank" is followed by "approved" 40 times, by "rejected" 25 times
#     and by "said" 5 times, then we have learned a little probability table.
#     To generate: start with some words, look up what usually comes next, pick
#     one at random weighted by those counts, add it, and repeat.
#     No understanding is involved anywhere. It is pure counting.
#
#  THE LIMITATION THAT KILLED IT (and created the Transformer)
#     An n-gram model has a memory of exactly N-1 words. A trigram model, when
#     choosing word 50, has completely forgotten words 1 to 47.
#     So it cannot keep track of who the sentence is about, or stay on topic, or
#     close a bracket it opened. Watch this happen in Part 5 below.
#     Fixing that memory problem is the entire reason ATTENTION was invented —
#     which is the first thing we study on Day 2.
#
#  ABOUT THIS FILE
#     We build n-grams by hand, count what follows what in real financial news,
#     inspect the probability table, generate text, compare the quality of
#     unigram, bigram and trigram models, and then deliberately expose the memory
#     limitation that transformers were created to solve.
# ==============================================================================

import random                                        # lets us make weighted random choices
from collections import defaultdict, Counter         # handy containers for counting things
import nltk                                          # the classic Python toolkit for working with text
from nltk.corpus import reuters                      # the financial news corpus from file 09
from nltk.util import ngrams                         # a helper that builds n-grams for us

nltk.download("reuters", quiet=True)                 # download the financial news corpus
nltk.download("punkt", quiet=True)                   # rules for finding word edges

random.seed(42)                                      # a fixed starting point so your results match these notes
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — What n-grams actually look like
# ------------------------------------------------------------------------------
print("\n1) BUILDING N-GRAMS BY HAND")               # heading

demo = "the bank approved the housing loan today".split()   # a short sentence, already cut into words
print("   our sentence:", " ".join(demo))            # show the sentence

for n in (1, 2, 3):                                  # build unigrams, then bigrams, then trigrams
    grams = list(ngrams(demo, n))                    # slide a window of size n along the sentence
    label = {1: "unigrams", 2: "bigrams", 3: "trigrams"}[n]   # a readable name for this size
    print(f"\n   {label} (windows of {n} word(s)):")   # heading for this size
    for g in grams:                                  # show every window we found
        print("      ", " ".join(g))                 # print the words in that window

print("\n   >> That is all an n-gram is: a sliding window over the words.")   # the whole concept


# ------------------------------------------------------------------------------
#  PART 2 — Learning "what usually follows what" from real news
# ------------------------------------------------------------------------------
print("\n2) LEARNING FROM REAL FINANCIAL NEWS")      # heading

print("   reading the Reuters corpus...")            # tell the user something is happening

sentences = reuters.sents()[:8000]                   # take 8,000 sentences; enough to learn from, quick to process

followers = defaultdict(Counter)                     # for each word pair, count what words come next
word_count = 0                                       # keep track of how much text we read

with observe("build n-gram table", sentences=len(sentences)) as step:   # record the table building
    for sent in sentences:                           # go through each sentence
        clean = [w.lower() for w in sent if w.isalpha() and len(w) > 1]   # keep real words, drop stray letters like the "s" from "bank's"
        words = ["<START>"] + clean + ["<END>"]      # mark where the sentence begins and ends
        word_count += len(words)                     # add to our running total
        for a, b, c in ngrams(words, 3):             # slide a 3-word window along the sentence
            followers[(a, b)][c] += 1                # record that after the pair (a, b) we saw the word c
    step.result(words_read=word_count, word_pairs_learned=len(followers))   # record what we built

print("   sentences read     :", len(sentences))     # how many sentences we used
print("   words read         :", word_count)         # how many words that was
print("   word pairs learned :", len(followers))     # how many different two-word starting points we now know
print("   >> We now have a table of 'after these two words, here is what comes next'.")   # what we built


# ------------------------------------------------------------------------------
#  PART 3 — Looking inside the probability table
# ------------------------------------------------------------------------------
print("\n3) INSIDE THE TABLE — what the model actually knows")   # heading

for pair in [("the", "bank"), ("interest", "rates"), ("the", "company")]:   # three interesting starting points
    if pair in followers:                            # only if we actually saw this pair in the news
        options = followers[pair]                    # the words that followed it, with their counts
        total = sum(options.values())                # how many times we saw this pair overall
        print(f"\n   after '{pair[0]} {pair[1]}' the next word was:")   # heading for this pair
        for word, count in options.most_common(5):   # show the five most common continuations
            share = count / total                    # what fraction of the time this word appeared
            bar = "#" * int(share * 40)              # a bar so the proportion is easy to feel
            print(f"      {word:<14} {count:>4} times  {share:>5.0%}  {bar}")   # print the details

print("\n   >> This is the model's entire knowledge: counts of what follows what.")   # the whole model
print("   >> There is no understanding here whatsoever. Only arithmetic.")            # be very clear about that


# ------------------------------------------------------------------------------
#  PART 4 — Generating new text
# ------------------------------------------------------------------------------
def generate(start_pair, length=25):                 # produce a new sentence, one word at a time
    a, b = start_pair                                # the two words we are starting from
    output = [a, b]                                  # the sentence we are building up

    for _ in range(length):                          # add words until we reach the length we asked for
        options = followers.get((a, b))              # look up what usually follows this pair
        if not options:                              # if we have never seen this pair before
            break                                    # we have nothing to go on, so stop

        words = list(options.keys())                 # the possible next words
        weights = list(options.values())             # how often each one appeared
        nxt = random.choices(words, weights=weights)[0]   # pick one at random, favouring the common ones

        if nxt == "<END>":                           # if the model decided the sentence is finished
            break                                    # then stop here
        output.append(nxt)                           # otherwise add the chosen word
        a, b = b, nxt                                # slide the window along and repeat

    return " ".join(output)                          # join the words into a readable sentence


def generate_decent(start_pair, min_words=12, tries=20):   # keep trying until we get a reasonably long sentence
    best = ""                                        # remember the longest attempt so far
    for _ in range(tries):                           # give it several attempts
        candidate = generate(start_pair)             # generate one sentence
        if len(candidate.split()) > len(best.split()):   # is this attempt longer than our best?
            best = candidate                         # then keep it
        if len(best.split()) >= min_words:           # once it is long enough
            break                                    # stop trying
    return best                                      # hand back the best one we found
# Why is this needed? Sometimes the model picks "<END>" on its very first step
# and the sentence stops after two words. That is a normal, honest part of how
# random sampling behaves — we simply retry to get a sentence worth reading.


print("\n4) GENERATING BRAND-NEW SENTENCES")         # heading
print("   (each one is invented word by word, never copied whole)")   # clarify what is happening

for start in [("the", "bank"), ("the", "company"), ("interest", "rates"), ("the", "government")]:   # four starting points
    if start in followers:                           # only if we know this starting pair
        print(f"\n   starting from '{start[0]} {start[1]}':")   # show the seed
        print("     ", generate_decent(start))       # generate and print a sentence

print("\n   >> Notice the text is grammatical and sounds like financial news.")   # what works well
print("   >> Pure counting got us this far. No neural network was involved.")     # the surprising part


# ------------------------------------------------------------------------------
#  PART 5 — How much context matters: 1 word vs 2 words of memory
# ------------------------------------------------------------------------------
#  Our model above remembers 2 words. What if it only remembered 1? Let us build
#  that weaker model and compare, so the value of context becomes visible.
# ------------------------------------------------------------------------------
print("\n5) DOES MORE MEMORY HELP? (1 word vs 2 words)")   # heading

single = defaultdict(Counter)                        # a weaker model that remembers only ONE word
for sent in sentences:                               # read the same news again
    words = ["<START>"] + [w.lower() for w in sent if w.isalpha()] + ["<END>"]   # tidy it the same way
    for a, b in ngrams(words, 2):                    # slide a 2-word window
        single[a][b] += 1                            # record that after word a we saw word b


def generate_single(start, length=25):               # generate using only one word of memory
    a = start                                        # the word we are starting from
    output = [a]                                     # the sentence being built
    for _ in range(length):                          # add the requested number of words
        options = single.get(a)                      # what usually follows this single word
        if not options:                              # nothing known
            break                                    # so stop
        nxt = random.choices(list(options.keys()), weights=list(options.values()))[0]   # weighted random pick
        if nxt == "<END>":                           # sentence finished
            break                                    # stop here
        output.append(nxt)                           # add the word
        a = nxt                                      # move along
    return " ".join(output)                          # join into a sentence


print("\n   MEMORY OF 1 WORD:")                      # heading
for _ in range(2):                                   # generate two examples
    print("     ", generate_single("the"))           # show each one

print("\n   MEMORY OF 2 WORDS:")                     # heading
for _ in range(2):                                   # generate two examples
    print("     ", generate(("the", "bank")))        # show each one

print("\n   >> The 2-word model is noticeably more coherent.")   # the comparison result
print("   >> MORE CONTEXT = BETTER PREDICTIONS. Remember that sentence;")   # the central principle
print("      it is the reason the entire field moved towards transformers.")   # where it leads


# ------------------------------------------------------------------------------
#  PART 6 — THE WALL: why n-grams could never become ChatGPT
# ------------------------------------------------------------------------------
print("\n6) THE LIMITATION THAT CREATED THE TRANSFORMER")   # heading

#  A single generated sentence stops when the model picks "<END>". To watch the
#  model drift we need a longer passage, so when a sentence finishes we simply
#  start a new one — exactly as a chatbot does when asked for several paragraphs.

sentence_starts = [pair for pair in followers if pair[0] == "<START>"]   # every way a real news sentence began


def generate_passage(total_words=70):                # produce a multi-sentence passage
    a, b = random.choice(sentence_starts)            # begin the way some real news sentence began
    passage = [b]                                    # the words so far (we skip the "<START>" marker itself)

    while len(passage) < total_words:                # keep going until the passage is long enough
        options = followers.get((a, b))              # what usually follows this pair
        if not options:                              # a dead end we have never seen
            a, b = random.choice(sentence_starts)    # so begin a fresh sentence
            continue                                 # and carry on

        nxt = random.choices(list(options.keys()), weights=list(options.values()))[0]   # weighted random pick

        if nxt == "<END>":                           # the model finished this sentence
            passage.append(".")                      # mark the full stop
            a, b = random.choice(sentence_starts)    # start a new sentence
            passage.append(b)                        # and begin it with its first word
            continue                                 # carry on building the passage

        passage.append(nxt)                          # add the chosen word
        a, b = b, nxt                                # slide the window along

    return " ".join(passage).replace(" .", ".")      # join it up and tidy the spacing before full stops


print("   a longer generated passage:\n")            # heading
passage_text = generate_passage()                    # generate roughly 70 words of text

words_out = passage_text.split()                     # split it up so we can wrap it neatly
for i in range(0, len(words_out), 12):               # print 12 words per line
    print("     ", " ".join(words_out[i:i + 12]))    # so the passage is comfortable to read

print("\n   READ IT CAREFULLY AND YOU WILL SEE THREE PROBLEMS:")   # what to look for
print("     1. It drifts. Each sentence wanders somewhere new, because when")   # problem one
print("        choosing any word the model sees only the previous TWO words.")   # why it drifts
print("        It has no idea what the passage as a whole is supposed to be about.")   # the consequence
print("     2. It cannot answer a question or follow an instruction — it only")   # problem two
print("        continues patterns it has counted.")                              # what it can do instead
print("     3. It has no idea what any of the words MEAN.")                       # problem three

print("\n   WHY NOT JUST USE BIGGER N? Say 10 words of memory?")   # the obvious idea
print("   Because the table explodes. With a 10,000-word vocabulary:")   # the reason it fails
print("     2-word memory -> 10,000 ^ 2  = 100 million combinations")   # already large
print("     5-word memory -> 10,000 ^ 5  = 100,000,000,000,000,000,000")   # astronomically large
print("   You could never see enough text to fill a table that size. This is")   # the fundamental barrier
print("   called the CURSE OF DIMENSIONALITY, and it is a brick wall.")           # its name

print("\n   >> THE BREAKTHROUGH: instead of counting every combination, LEARN a")   # the way around the wall
print("      compressed representation of meaning, and let the model decide which")   # what transformers do
print("      earlier words matter for the word being predicted right now.")           # that decision is attention
print("      That mechanism is called ATTENTION, and it is the first thing we")       # naming it
print("      study tomorrow on Day 2.")                                               # the handover


# ==============================================================================
#  KEY TAKEAWAY
#     An n-gram model counts what word usually follows what, then generates text
#     by repeatedly sampling the next word. That "predict the next word" loop is
#     EXACTLY what a Large Language Model does — the difference is entirely in
#     how the prediction is made.
#       n-gram model : counts combinations           memory of N-1 words
#       transformer  : learns compressed meaning     memory of thousands of words
#     THE THROUGH-LINE OF DAY 1
#       file 01  we cut text into tokens             -> LLMs still tokenize
#       file 08  we placed meaning on a map          -> LLMs still use embeddings
#       file 15  we predicted the next word          -> LLMs still predict next tokens
#     You now understand the three foundations every LLM is built on.
#     Tomorrow we replace the counting with attention, and those same three ideas
#     scale all the way up to ChatGPT.
# ==============================================================================

# -> n-grams are just sliding windows of words
# -> counting 8,000 news sentences builds a real next-word probability table
# -> the model generates grammatical, news-sounding sentences from pure counting
# -> two words of memory beats one word, proving context improves prediction
# -> long passages drift off topic, exposing the limit attention was built to fix
