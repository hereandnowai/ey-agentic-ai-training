# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 09 — WORD2VEC
# ============================================================================
#
#  WHO MADE THE MAP IN FILE 08?
#     Nobody. That is the beautiful part, and this file proves it by building
#     one from scratch on real financial news.
#
#  THE IDEA, FROM A LINGUIST IN 1957
#     J.R. Firth: "You shall know a word by the company it keeps."
#     A word's meaning is decided by the words that appear around it. Word2Vec
#     turns that claim into an algorithm: slide a window along the text, hide
#     the middle word, try to guess it from its neighbours, and nudge the
#     numbers when you are wrong. Repeat a few million times.
#
#  WHY DOES A BANK CARE?
#     No labels are needed. Nobody annotates anything — the text is its own
#     answer key. So you can train on your own documents, and the model picks
#     up jargon no general model has ever seen.
#
#  ABOUT THIS FILE
#     Train on Reuters financial news, look at what it invented, ask it which
#     words are related, do arithmetic with words, and finish by comparing our
#     specialist against a general English model — fairly.
# ============================================================================

import time                               # so we can measure the training
import nltk                               # the classic toolkit for text
from gensim.models import Word2Vec        # trains Word2Vec models
from nltk.corpus import reuters, stopwords   # financial news, and glue words

nltk.download("reuters", quiet=True)      # ~10,000 financial news articles
nltk.download("stopwords", quiet=True)    # the glue-word lists

STOPS = set(stopwords.words("english"))   # the list of glue words, so we can drop them from the news text


# ----------------------------------------------------------------------------
#  PART 1 — Load and clean real financial news
# ----------------------------------------------------------------------------
print("\n1) LOADING REUTERS FINANCIAL NEWS")   # a heading for the loading part
raw = reuters.sents()                     # every sentence, already split into words
print("   articles :", len(reuters.fileids()))   # count how many news articles the corpus holds
print("   sentences:", len(raw))   # count how many sentences that gives us

#  Word2Vec needs a LIST OF LISTS — each inner list is one tokenized sentence.
sentences = [[w.lower() for w in sent   # clean every sentence: lower-case, letters only, no glue, nothing tiny
              if w.isalpha() and w.lower() not in STOPS and len(w) > 2]
             for sent in raw]
sentences = [s for s in sentences if len(s) > 3]   # drop sentences left empty

print("   usable after cleaning:", len(sentences))   # count how many sentences survived the cleaning
print("   the first one:", sentences[0][:10], "...")   # show the first ten words of the first cleaned sentence


# ----------------------------------------------------------------------------
#  PART 2 — Train it
# ----------------------------------------------------------------------------
print("\n2) TRAINING")   # a heading for the training part
start = time.time()   # note the time before we start, so we can measure how long it takes
model = Word2Vec(   # build and train the model in one go, using the settings below
    sentences=sentences,                  # our cleaned sentences
    vector_size=100,                      # how many numbers describe each word
    window=5,                             # how many neighbours count as "company"
    min_count=5,                          # ignore words seen fewer than 5 times
    sg=1,                                 # 1 = skip-gram, 0 = CBOW
    epochs=5,                             # how many times to read the corpus
    seed=42,                              # so your numbers match these notes
    workers=4,                            # use 4 CPU cores
)
print(f"   done in {time.time() - start:.1f}s")   # print how many seconds the training took
print("   words learned:", len(model.wv.index_to_key))   # count how many different words the model ended up knowing
print("   most common  :", model.wv.index_to_key[:8])   # show the eight words it saw most often

#  Those embeddings did not exist a few seconds ago. The model invented them
#  by playing fill-in-the-blank on financial news, with no labels at all.


# ----------------------------------------------------------------------------
#  PART 3 — Which words did it decide are related?
# ----------------------------------------------------------------------------
print("\n3) THE MODEL'S OWN OPINION")   # a heading for the model's own opinions
for target in ["oil", "bank", "dollar"]:   # three financial words to ask about
    near = model.wv.most_similar(target, topn=4)   # ask the model for the four words closest to this one
    print(f"   {target:<8} ->", ", ".join(f"{w} {s:.2f}" for w, s in near))   # print the word and its four nearest neighbours with their scores

#  Look at "oil": crude, gas and petroleum sit near the top. Nobody wrote a
#  rule saying oil and crude are the same commodity. It was inferred purely
#  from the fact that they appear in the same sentences.


# ----------------------------------------------------------------------------
#  PART 4 — Comparing pairs directly
# ----------------------------------------------------------------------------
print("\n4) PAIRS")   # a heading for the pair comparisons
for w1, w2 in [("dollar", "yen"), ("oil", "crude"), ("bank", "banking"),   # five pairs, running from closely related to unrelated
               ("loan", "oil"), ("bank", "wheat")]:
    score = model.wv.similarity(w1, w2)   # ask the model how close these two words are
    print(f"   {w1:<8}{w2:<10}{score:>5.2f}  {'#' * int(max(score, 0) * 30)}")   # print the pair, the score, and a bar you can eyeball

#  Currencies score together. Commodities score together. Words from
#  different corners of finance score low.


# ----------------------------------------------------------------------------
#  PART 5 — THE FAMOUS TRICK: arithmetic with words
# ----------------------------------------------------------------------------
#  The 2013 result that made Word2Vec famous: king - man + woman = queen.
#  Directions on the map carry meaning of their own, so you can add and
#  subtract words. Let us try it on finance.
print("\n5) WORD ARITHMETIC — japan + dollar - america = ?")   # a heading showing the sum we are about to ask the model to do
for word, score in model.wv.most_similar(positive=["japan", "dollar"],   # add japan and dollar together, then subtract america
                                         negative=["america"], topn=3):
    print(f"   {word:<12}{score:.2f}")   # print each suggested answer and how strongly it scored

#  Sit with that. With no supervision at all, the model separated "country"
#  from "that country's capital and currency" cleanly enough that you can
#  subtract one and add the other.
#  The answers are suggestive rather than perfect — 1.7 million words is a
#  SMALL corpus. Real models read billions and do this far better.


# ----------------------------------------------------------------------------
#  PART 6 — Our specialist vs a general English model
# ----------------------------------------------------------------------------
#  It is tempting to put the two models' similarity scores side by side and
#  declare a winner. That would be misleading — they read different material,
#  so their scores are on different scales and are not comparable.
#  The fair question is: WHICH WORDS DOES EACH ONE KNOW?
print("\n6) SPECIALIST vs GENERAL")   # a heading for the comparison against a general model
import spacy                              # holds the general pre-trained model

general = spacy.load("en_core_web_md")    # the general model from file 08
print(f"   {'WORD':<13}{'OUR MODEL':<15}GENERAL ENGLISH")   # column headings for the table below
for w in ["fhlbb", "offtake", "debentures", "elephant", "guitar"]:   # five words: three banking terms, then two everyday ones
    ours = "knows it" if w in model.wv else "never saw it"   # check whether OUR model learned this word
    theirs = "never saw it" if general.vocab[w].is_oov else "knows it"   # check whether the general English model knows it
    print(f"   {w:<13}{ours:<15}{theirs}")   # print the word and both verdicts side by side

print("\n   what ours learned about the jargon:")   # a heading for what our model learned about the jargon
for w in ["debentures", "chargeoffs"]:   # two genuine pieces of banking vocabulary
    if w in model.wv:   # only continue if our model actually learned this word
        near = [x for x, _ in model.wv.most_similar(w, topn=3)]   # ask for the three words it considers closest
        print(f"   {w} sits near {near}")   # print the word and the company it keeps

#  Ours read only financial news, so it picked up specialist terms the general
#  model never met — and it has never heard of a guitar. The general model
#  knows a little about everything and the deep jargon of nothing.
#  THE LESSON: train your own when your field has its own private language.
#  Otherwise start from a pre-trained model.


# ============================================================================
#  KEY TAKEAWAY
#     Word2Vec learns meaning from raw text with NO labels, because the text
#     is its own answer key. That is why it scaled, and the same trick powers
#     every model in this course.
#     THE LIMIT: one fixed vector per word, so a river bank and a high-street
#     bank must share a position. Fixing that is what attention does — Day 2.
# ============================================================================

# -> the model learns a map of finance from raw news, with no labels at all
# -> "oil" lands next to crude, gas and petroleum, inferred from context alone
# -> japan + dollar - america points at tokyo and yen
# -> ours knows fhlbb and offtake; the general model has never met either,
#    and ours has never heard of a guitar
