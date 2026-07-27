# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 09 — WORD2VEC
# ==============================================================================
#
#  WHERE WE LEFT OFF
#     File 08 used embeddings that somebody else had already trained for us. We
#     treated them as magic coordinates on a map of meaning.
#     This file removes the magic. We train our OWN embeddings from scratch and
#     watch the map build itself out of nothing but example sentences.
#
#  WHAT IS WORD2VEC?
#     Word2Vec is the famous 2013 method (from Google) that first made this
#     practical. Its central idea is one sentence long, and it is beautiful:
#
#         "You shall know a word by the company it keeps."
#
#     In plain terms: words that appear in the SAME SURROUNDINGS probably MEAN
#     something similar. If your data keeps saying "the price of oil rose" and
#     "the price of crude rose", then oil and crude keep the same company — so
#     they must be related. Nobody tells the model what oil is. It works that out
#     purely from the neighbours.
#
#  HOW DOES THE TRAINING ACTUALLY WORK?
#     The model plays a fill-in-the-blank game, millions of times over:
#       SKIP-GRAM : given the word "oil", guess the words around it
#       CBOW      : given the words around a gap, guess the missing word
#     Every guess nudges the numbers to be slightly less wrong. After enough
#     rounds, words used in similar contexts drift together on the map.
#     The embeddings are a SIDE EFFECT of getting good at the guessing game.
#
#  WHAT WE TRAIN ON
#     Word2Vec needs a lot of reading material — a handful of sentences will not
#     do. So we use the REUTERS news corpus that ships with NLTK: about 10,000
#     genuine financial news articles, roughly 1.7 million words. Perfect for a
#     banking course, and it still trains in a few seconds.
#
#  ABOUT THIS FILE
#     We load the Reuters financial news, clean it, train a Word2Vec model on it,
#     inspect the vectors it invented, ask it which words are related, try the
#     famous word-arithmetic trick, and finally compare it against the general
#     English model from file 08 to show what specialised training buys you.
# ==============================================================================

import time                                          # so we can measure how long training takes
import nltk                                          # the classic Python toolkit for working with text
from nltk.corpus import reuters, stopwords           # the financial news corpus, and the glue-word list
from gensim.models import Word2Vec                   # the library that trains Word2Vec models

nltk.download("reuters", quiet=True)                 # download the Reuters financial news corpus (about 10,000 articles)
nltk.download("stopwords", quiet=True)               # download the glue-word lists

stops = set(stopwords.words("english"))              # keep the glue words handy so we can drop them
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — Loading and cleaning real financial news
# ------------------------------------------------------------------------------
print("\n1) LOADING REAL FINANCIAL NEWS (Reuters)")   # heading

raw_sentences = reuters.sents()                      # every sentence from every article, already split into words
print("   articles in the corpus :", len(reuters.fileids()))   # how many news articles we have
print("   sentences in the corpus:", len(raw_sentences))       # how many sentences that gives us
print("   a real sentence from the data:")            # heading for the sample
print("     ", " ".join(raw_sentences[0][:20]), "...")   # show the first 20 words of the first sentence

sentences = []                                       # this will hold our cleaned sentences
for sent in raw_sentences:                           # go through every sentence in the corpus
    cleaned = [                                      # build a tidied-up version of it
        word.lower()                                 # make everything lowercase so "Bank" and "bank" match
        for word in sent                             # look at each word in the sentence
        if word.isalpha()                            # keep only real words (drops numbers and punctuation)
        and word.lower() not in stops                # drop the glue words (remember file 04)
        and len(word) > 2                            # drop very short leftovers like "mr" and "us"
    ]
    if len(cleaned) > 3:                             # only keep sentences with something left in them
        sentences.append(cleaned)                    # add it to our training data

print("\n   after cleaning:")                        # heading
print("   usable sentences:", len(sentences))        # how many sentences survived
print("   the first one, cleaned:", sentences[0][:12], "...")   # show what the model will actually read
# Word2Vec needs a LIST OF LISTS: each inner list is one sentence, already tokenized.


# ------------------------------------------------------------------------------
#  PART 2 — Training the model
# ------------------------------------------------------------------------------
print("\n2) TRAINING THE MODEL")                     # heading
print("   training on", len(sentences), "sentences... please wait a few seconds")   # set expectations

start = time.time()                                  # note the time before we start

with observe("train word2vec on reuters", sentences=len(sentences)) as step:   # record this step
    model = Word2Vec(                                # build and train the model in one step
        sentences=sentences,                         # our cleaned, tokenized sentences
        vector_size=100,                             # how many numbers describe each word (its map coordinates)
        window=5,                                    # how many words either side count as "the company it keeps"
        min_count=5,                                 # ignore words appearing fewer than 5 times (too rare to learn)
        sg=1,                                        # 1 = use skip-gram; 0 would use CBOW
        epochs=5,                                    # how many times to read the whole corpus
        seed=42,                                     # a fixed starting point so your results match these notes
        workers=4,                                   # use 4 CPU cores to speed the training up
    )
    step.result(vocabulary=len(model.wv.index_to_key),   # record what the model learned
                seconds=round(time.time() - start, 1))   # and how long it took

print(f"   done in {time.time() - start:.1f} seconds")   # how long the training took
print("   words the model learned:", len(model.wv.index_to_key))   # the size of its vocabulary
print("   numbers describing each word:", model.wv.vector_size)    # the length of each embedding
print("   the 10 most common words it saw:", model.wv.index_to_key[:10])   # a peek at the vocabulary


# ------------------------------------------------------------------------------
#  PART 3 — The embeddings it invented
# ------------------------------------------------------------------------------
print("\n3) THE EMBEDDING IT CREATED FOR 'bank'")    # heading
bank_vector = model.wv["bank"]                       # look up the embedding the model built for "bank"
print("   how many numbers:", len(bank_vector))      # confirm the size
print("   the first 8 of them:", [round(float(n), 3) for n in bank_vector[:8]])   # show a few, rounded
print("   These numbers did not exist a few seconds ago.")   # emphasise that the model made them
print("   The model invented them by playing fill-in-the-blank on the news.")   # how they came about


# ------------------------------------------------------------------------------
#  PART 4 — Which words did it decide are related?
# ------------------------------------------------------------------------------
print("\n4) WHICH WORDS ARE RELATED? (the model's own opinion)")   # heading

for target in ["oil", "bank", "loan", "dollar"]:     # ask about four financial words
    print(f"\n   words most similar to '{target}':")  # heading for this word
    for word, score in model.wv.most_similar(target, topn=5):   # get its 5 nearest neighbours on the map
        bar = "#" * int(score * 30)                  # a bar so the score is easy to feel
        print(f"      {word:<14} {score:.2f}  {bar}")   # print the neighbour and how close it is

print("\n   Look at 'oil': crude, petroleum and gas should appear near the top.")   # what to expect
print("   Nobody wrote a rule saying oil and crude are the same commodity.")   # the important part
print("   The model worked it out because they appear in the same sentences.")   # the Word2Vec idea in action


# ------------------------------------------------------------------------------
#  PART 5 — Direct comparisons
# ------------------------------------------------------------------------------
print("\n5) COMPARING PAIRS OF WORDS")               # heading
pairs = [                                            # pairs we expect to score high, then low
    ("dollar", "yen"),
    ("oil", "crude"),
    ("bank", "banking"),
    ("trade", "exports"),
    ("loan", "oil"),
    ("bank", "wheat"),
]
print(f"   {'WORD 1':<10}{'WORD 2':<12}{'CLOSENESS'}")   # column titles
print("   " + "-" * 45)                              # a divider line
for w1, w2 in pairs:                                 # go through each pair
    score = model.wv.similarity(w1, w2)              # ask the model how close they are
    bar = "#" * int(max(score, 0) * 30)              # a bar for the score
    print(f"   {w1:<10}{w2:<12}{score:>5.2f}  {bar}")   # print the pair and its score
print("\n   >> Currencies score together. Commodities score together.")   # the pattern
print("   >> Words from different corners of finance score low.")        # the contrast


# ------------------------------------------------------------------------------
#  PART 6 — THE FAMOUS TRICK: doing arithmetic with words
# ------------------------------------------------------------------------------
#  The result that made Word2Vec famous in 2013:
#       king - man + woman = queen
#  Directions on the meaning map turn out to carry meaning of their own, so you
#  can literally add and subtract words. Let us try it on finance.
# ------------------------------------------------------------------------------
print("\n6) WORD ARITHMETIC")                        # heading

sums = [                                             # each entry is: words to add, words to subtract, and a description
    (["japan", "dollar"], ["america"], "japan + dollar - america = ?"),
    (["oil", "mining"], ["drilling"], "oil + mining - drilling = ?"),
]

for positive, negative, description in sums:         # work through each sum
    print(f"\n   asking: {description}")             # show what we are asking
    try:                                             # the words might not all be in the vocabulary
        for word, score in model.wv.most_similar(positive=positive, negative=negative, topn=3):   # do the arithmetic
            print(f"      {word:<14} {score:.2f}")   # print each candidate answer
    except KeyError as e:                            # runs if one of the words was never learned
        print("      (a word in this sum is not in the vocabulary:", e, ")")   # explain why it failed

print("\n   The answers are suggestive rather than perfect — 1.7 million words")   # be honest about quality
print("   is a small corpus. Real models read billions and do this far better.")   # what more scale buys


# ------------------------------------------------------------------------------
#  PART 7 — Our specialist model vs a general English model
# ------------------------------------------------------------------------------
#  It is tempting to put the two models' similarity scores side by side and
#  declare a winner. That would be misleading: they read different material and
#  their scores are on different scales, so the numbers are not comparable.
#  The fair and far more useful question is: WHICH WORDS DOES EACH ONE KNOW?
# ------------------------------------------------------------------------------
print("\n7) OUR FINANCE MODEL vs A GENERAL ENGLISH MODEL")   # heading
try:                                                 # the general model may not be installed, so guard it
    import spacy                                     # the library holding the pre-trained embeddings
    general = spacy.load("en_core_web_md")           # the general English model we used back in file 08

    print("\n   7a) SPECIALIST FINANCE JARGON")      # sub-heading
    print(f"      {'WORD':<14}{'OUR MODEL':<15}{'GENERAL ENGLISH MODEL'}")   # column titles
    print("      " + "-" * 50)                       # a divider line
    for w in ["fhlbb", "offtake", "chargeoffs", "debentures"]:   # words that only appear in financial writing
        ours = "knows it" if w in model.wv else "never saw it"   # did our finance model learn this word?
        theirs = "never saw it" if general.vocab[w].is_oov else "knows it"   # does the general model know it?
        print(f"      {w:<14}{ours:<15}{theirs}")    # show both verdicts side by side

    print("\n   7b) EVERYDAY WORDS FROM OUTSIDE FINANCE")   # sub-heading
    print(f"      {'WORD':<14}{'OUR MODEL':<15}{'GENERAL ENGLISH MODEL'}")   # column titles
    print("      " + "-" * 50)                       # a divider line
    for w in ["elephant", "guitar", "football"]:     # ordinary words that financial news never discusses
        ours = "knows it" if w in model.wv else "never saw it"   # our model almost certainly missed these
        theirs = "never saw it" if general.vocab[w].is_oov else "knows it"   # the general model should know them
        print(f"      {w:<14}{ours:<15}{theirs}")    # show both verdicts side by side

    print("\n   7c) WHAT OUR MODEL LEARNED ABOUT THE JARGON")   # sub-heading
    for w in ["debentures", "chargeoffs"]:           # two pieces of genuine banking vocabulary
        if w in model.wv:                            # only ask if the model actually learned the word
            near = [x for x, _ in model.wv.most_similar(w, topn=3)]   # its three nearest neighbours
            print(f"      '{w}' sits near: {near}")  # show the company it keeps

    print("\n   Ours read only financial news. It picked up specialist terms the")   # our model's strength
    print("   general model never met — but it has never heard of a guitar.")        # and its blind spot
    print("   The general model knows a little about everything, and the deep")      # their strength
    print("   jargon of nothing.")                                                    # and their blind spot
    print("   >> THE LESSON: train your own when your field has its own private")     # the practical takeaway
    print("      language. Otherwise start from a pre-trained model.")                # the other half of the rule
except OSError:                                      # runs only if the md model is missing
    print("   (skipped: run 'python -m spacy download en_core_web_md' to see this)")   # how to enable it


# ==============================================================================
#  KEY TAKEAWAY
#     Word2Vec learns word meanings from CONTEXT — the company a word keeps.
#     It plays fill-in-the-blank over a corpus; the embeddings are the by-product.
#     Two flavours: skip-gram (guess the neighbours) and CBOW (guess the gap).
#     WHEN WOULD YOU TRAIN YOUR OWN?
#       When your field has its own private language a general model never saw:
#       internal product codes, trading desk jargon, medical shorthand.
#     WHEN WOULD YOU NOT?
#       For ordinary English, start with a pre-trained model. You cannot
#       out-read the internet.
#     Word2Vec is the direct ancestor of the embeddings behind every RAG system
#     we build from Day 5 onwards. Same idea, much bigger models.
# ==============================================================================

# -> about 54,000 cleaned sentences train a 10,000-word model in a few seconds
# -> "crude", "petroleum" and "gas" surface as the nearest words to "oil"
# -> nobody told it they were related; it learned that from shared context
# -> japan + dollar - america points at "tokyo" and "yen"
# -> our model knows "fhlbb" and "offtake"; the general model knows "guitar"
