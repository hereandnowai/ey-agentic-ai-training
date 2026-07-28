# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 19 — ALL EIGHTEEN CONCEPTS IN ONE FILE
# ==============================================================================
#
#  WHAT THIS FILE IS
#     A recap. Files 01 to 18 teach one idea each, slowly, with the failures
#     shown in full. This file shows all eighteen in one run, with at most five
#     lines of code each, so you can see the whole day in about a minute.
#
#  WHAT THIS FILE IS NOT
#     A replacement for files 01-18. The long files exist because the FAILURES
#     are where the learning is, and a failure needs room to be demonstrated
#     properly. Here each one is compressed to a single line of warning after
#     the result. When a line surprises you, go and open that numbered file.
#
#  HOW TO READ THE OUTPUT
#     Every block prints three things:
#         WHAT   the concept produced
#         WHY    the reason a bank cares, in one line
#         BREAKS the way it fails, in one line — this is the important one
#
#  THE LADDER (the shape of the whole day)
#     characters -> tokens -> structure -> numbers -> meaning
#     Files 01-04 clean.  05 and 14 find structure.  06, 07 and 10 make numbers.
#     08 and 09 reach meaning.  11, 12, 13 and 15 are the jobs that meaning
#     unlocks.  16, 17 and 18 are the tokenizers real language models use.
#
#  RUNTIME
#     About 15 seconds on a laptop once the data is cached — most of that is
#     loading spaCy and training a Word2Vec model on 54,000 news sentences.
#     No API key needed. The first run downloads NLTK corpora and a tokenizer.
# ==============================================================================

import os                              # set options before the libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # switch off download progress bars, which clutter a classroom screen
os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # tell the libraries to print only real errors, not chatty notices

import tempfile                          # scratch folder for SentencePiece
import warnings   # lets us silence harmless library warnings
from collections import Counter, defaultdict   # for counting words and pairs

warnings.filterwarnings("ignore")        # keep the output clean for teaching

import nltk                              # the classic toolkit for text
import sentencepiece as spm              # the trainer Llama and T5 use
import spacy                             # the modern toolkit for grammar
import tiktoken                          # what your API bill is counted in
from gensim.models import Word2Vec       # trains embeddings from raw text
from nltk.corpus import reuters, stopwords   # financial news, and glue words
from nltk.sentiment import SentimentIntensityAnalyzer   # VADER
from nltk.stem import PorterStemmer      # the ending-chopper
from nltk.tokenize import word_tokenize  # the word splitter
from scipy.sparse import csr_matrix      # the sparse type sklearn returns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer   # two counting tools: one plain, one that also weighs words by rarity
from sklearn.linear_model import LogisticRegression   # the simple classifier
from transformers import AutoTokenizer   # loads any published tokenizer

DATA = ["punkt_tab", "stopwords", "wordnet", "reuters", "vader_lexicon"]   # the five NLTK data files every tool in this file needs
for corpus in DATA:                      # the NLTK data these tools need
    nltk.download(corpus, quiet=True)   # download each one quietly, only if it is not already there

nlp = spacy.load("en_core_web_md")       # the MEDIUM model — sm has no vectors


# ------------------------------------------------------------------------------
#  SHARED SETUP — one running example, and a printing helper
# ------------------------------------------------------------------------------
#  Defining these once keeps every concept below down to a few lines.
# ------------------------------------------------------------------------------
# our running example
SENTENCE = "Priya didn't pay the EMI of Rs.45,000 on 3rd May; interest applies."   # the one sentence most of the concepts below work on
# a complaint, for stop words
COMPLAINT = "I did not receive my refund and I am not happy with this service"   # an angry complaint, used for the stop-word demonstration
#  54,000 financial news sentences, cleaned
REUTERS_SENTS = [[w.lower() for w in s if w.isalpha() and len(w) > 1]   # clean 54,000 news sentences: lower-case, letters only, nothing tiny
                 for s in reuters.sents()]
STOPS = set(stopwords.words("english"))              # the standard list of common words


# print one concept in a fixed, readable shape
def show(number, name, what, why, breaks):   # a small helper that prints one concept in a fixed, readable shape
    # the file number and the concept name
    print(f"\n{number} {name}")   # print the file number and the concept name
    print(f"   WHAT   {what}")                        # what the code just produced
    print(f"   WHY    {why}")                         # the reason a bank cares
    # how it fails — the line that matters
    print(f"   BREAKS {breaks}")   # print how it fails, which is the line that matters most


print("\n" + "=" * 78)                               # a divider line
print("  DAY 1 IN ONE FILE — EIGHTEEN CONCEPTS, FIVE LINES OF CODE EACH")   # the title
print("=" * 78)                                      # a divider line
print(f"\n  running example: {SENTENCE}")            # the sentence most concepts use


# ------------------------------------------------------------------------------
#  RUNG ONE — CLEANING (files 01 to 04)
# ------------------------------------------------------------------------------
# split into words the proper way, not on spaces
tokens = word_tokenize(SENTENCE)   # cut the sentence into words the proper way, not on spaces
show("01", "TOKENIZATION", tokens[:9],   # show the first nine pieces, with why it matters and how it breaks
     "you are billed per token, and every later step counts tokens",
     "splitting on spaces glues \"didn't\" together and hides the negation")

#  chop the endings off four words
stems = [PorterStemmer().stem(w)   # chop the endings off four awkward words
         for w in ["business", "policies", "universe", "university"]]
show("02", "STEMMING", stems,   # show the stubs, with why it matters and how it breaks
     "collapses invested/investing/invests so a search finds all three",
     "universe and university both become 'univers' — two ideas silently merged")

# look each word up in a dictionary
lemmas = [(t.text, t.lemma_) for t in nlp("policies was banking better")]   # look four words up in a dictionary, keeping each word and its lemma
show("03", "LEMMATIZATION", lemmas,   # show the pairs, with why it matters and how it breaks
     "same job as stemming but always returns a real word",
     "needs the word's job: 'banking' is 'banking' as a noun, 'bank' as a verb")

# drop the common glue words
kept = [w for w in COMPLAINT.split() if w.lower() not in STOPS]   # drop the common glue words from the complaint
show("04", "STOP WORD REMOVAL", " ".join(kept),   # show what survived, with why it matters and how it breaks
     f"{len(COMPLAINT.split())} words became {len(kept)} — a smaller, faster index",
     "'not' is on the standard list, so a complaint just became praise")


# ------------------------------------------------------------------------------
#  RUNG TWO — STRUCTURE (files 05 and 14)
# ------------------------------------------------------------------------------
doc = nlp("The bank rejected the customer")          # let spaCy read the grammar
# who did what to whom
links = [(t.text, t.dep_, t.head.text) for t in doc if t.dep_ in ("nsubj", "dobj")]   # find who did the action and who it was done to
show("05", "LINGUISTIC ANALYSIS", links,   # show that link, with why it matters and how it breaks
     "'bank rejected customer' and 'customer rejected bank' go to different teams",
     "costs more than counting, and needs a model per language")

# label each word's job
tags = [(t.text, t.pos_) for t in nlp("The angry customer rejected our expensive loan")]   # label every word in the sentence with the job it does
show("14", "POS TAGGING", tags,   # show the labels, with why it matters and how it breaks
     "nouns = what it is about, verbs = what happened, adjectives = what they think",
     "one wrong tag feeds a wrong lemma into everything downstream")


# ------------------------------------------------------------------------------
#  THE WALL — why counting is not enough (file 06)
# ------------------------------------------------------------------------------
a = "I want to apply for a home loan"   # what the customer typed
b = "I need to request a housing mortgage"   # our help article, which means the same but shares no words
c = "I want to close my savings account"   # a completely unrelated request, for contrast
# what fraction of the meaningful words do two sentences share
def shared(x, y):   # a helper scoring what fraction of meaningful words two sentences share
    # drop stop words from BOTH sides first
    X, Y = {*x.lower().split()} - STOPS, {*y.lower().split()} - STOPS   # drop the glue words from BOTH sentences before comparing
    return len(X & Y) / max(1, len(X | Y))           # shared words divided by all words
show("06", "SEMANTIC SIMILARITY",   # show both scores together — the unrelated pair scores higher
     {"same A~B": round(shared(a, b), 2), "unrelated A~C": round(shared(a, c), 2)},
     "a customer never uses your help centre's vocabulary",
     "word overlap rates the UNRELATED pair higher — spelling is not meaning")


# ------------------------------------------------------------------------------
#  RUNG THREE — NUMBERS (files 07 and 10)
# ------------------------------------------------------------------------------
# two opposite sentences
pair = ["the bank rejected the customer", "the customer rejected the bank"]   # two sentences with identical words but opposite meanings
# turn them into rows of word counts
grid = csr_matrix(CountVectorizer().fit_transform(pair)).toarray()   # count the words in both and lay the result out as a plain grid
show("07", "VECTORIZATION", grid.tolist(),   # show the two rows, which are identical, and why that is a problem
     "text becomes a grid of numbers, so mathematics becomes possible",
     "the two rows are IDENTICAL — bag of words throws word order away")

DOCS = ["the card was stolen", "the loan was approved", "the card was blocked",   # five tiny complaint documents, written across two lines
        "fraud on the account", "the loan was repaid"]   # five tiny complaint documents
# learn how rare each word is across the five documents
rarity = TfidfVectorizer().fit(DOCS)   # learn how rare each word is across those five documents
# lowest score first
idf = sorted(zip(rarity.get_feature_names_out(), rarity.idf_), key=lambda p: p[1])   # sort the words by rarity score, least rare first
show("10", "TF-IDF", [(w, round(s, 2)) for w, s in idf[:2] + idf[-2:]],   # show the two commonest and the two rarest words with their scores
     "rare words carry the signal; 'the' is in every document so it scores lowest",
     "still matches spelling — 'car loan' and 'vehicle finance' score zero together")


# ------------------------------------------------------------------------------
#  RUNG FOUR — MEANING (files 08 and 09)
# ------------------------------------------------------------------------------
# three words as positions on a map
loan, mortgage, banana = nlp("loan"), nlp("mortgage"), nlp("banana")   # turn three words into positions on the meaning map
show("08", "EMBEDDINGS",   # show how close each pair is, with why it matters and how it breaks
     {"loan~mortgage": round(loan.similarity(mortgage), 2),
      "loan~banana": round(loan.similarity(banana), 2)},
     "meaning became distance: 'card got blocked' finds 'unblock your card'",
     "one fixed vector per word — a river bank and a high-street bank share it")

# learn a map from raw text
w2v = Word2Vec(REUTERS_SENTS, vector_size=80, min_count=5, workers=4, epochs=6, seed=1)   # train a fresh meaning map on 54,000 sentences of financial news
show("09", "WORD2VEC", [w for w, _ in w2v.wv.most_similar("oil", topn=4)],   # show the four words it decided are closest to 'oil'
     "nobody labelled anything — it learned from 1.7M words of financial news alone",
     "it has never heard of a guitar; trained narrow, it knows only its own field")


# ------------------------------------------------------------------------------
#  THE JOBS THIS UNLOCKS (files 11, 12, 13, 15)
# ------------------------------------------------------------------------------
TRAIN = [("my card is blocked", "card"), ("atm ate my card", "card"),   # nine labelled example messages, written across the lines below
         ("reset my pin", "card"), ("I need a home loan", "loan"),
         ("what is the emi", "loan"), ("housing loan rate", "loan"),
         ("someone stole my money", "fraud"), ("a phishing email", "fraud"),
         ("unauthorised transaction", "fraud")]
# the counting tool, fitted on our training text
vec = CountVectorizer().fit([t for t, _ in TRAIN])   # learn the vocabulary from those nine training messages
#  fit the classifier on those nine examples
clf = LogisticRegression(max_iter=1000).fit(   # fit a simple classifier on the counted training messages
    vec.transform([t for t, _ in TRAIN]), [l for _, l in TRAIN])
NEW_MSGS = ["my card was declined at the shop", "I want a housing loan"]   # two brand-new messages the classifier has never seen
show("11", "CLASSIFICATION", clf.predict(vec.transform(NEW_MSGS)).tolist(),   # show what it predicted for each, and how it can go wrong
     "routes a message to the right team without anyone writing rules",
     "it learned CLUES from 9 examples; unseen wording defaults to one label")

sia = SentimentIntensityAnalyzer()                   # the rule-based scorer
#  score the same sentence with and without "not"
scores = {t: sia.polarity_scores(t)["compound"]   # score the same sentence with and without the word 'not'
          for t in ["the service is good", "the service is not good"]}
show("12", "SENTIMENT ANALYSIS", scores,   # show both scores, with why it matters and how it breaks
     "find the angriest customer first, before a human reads anything",
     "'my money has vanished' scores -0.22, below a 40-minute wait complaint")

# a sentence full of facts
KYC = "Priya Sharma of HDFC Bank in Mumbai owes Rs.12,500 on 12th June 2026."   # one sentence packed with names, places, amounts and dates
show("13", "NAMED ENTITY RECOGNITION", [(e.text, e.label_) for e in nlp(KYC).ents],   # show every fact found — and notice which one is missing
     "turns prose into database rows — ten thousand agreements become a table",
     "look at what is MISSING: Rs.12,500 was never tagged. It fails silently")

# remember what word follows each pair of words
after = defaultdict(Counter)   # an empty table: for each word pair, what came next and how often
for s in REUTERS_SENTS[:20000]:                      # read twenty thousand sentences
    # slide a three-word window along each one
    for x, y, z in zip(s, s[1:], s[2:]):   # slide a three-word window along this sentence
        after[(x, y)][z] += 1                        # count what came third
show("15", "TEXT GENERATION (N-GRAMS)", after[("the", "bank")].most_common(3),   # show the three commonest words after 'the bank'
     "predict the next word, repeat — the same objective as GPT and Claude",
     "it sees only the previous TWO words, so long text drifts off topic")


# ------------------------------------------------------------------------------
#  THE TOKENIZERS REAL MODELS USE (files 16, 17, 18)
# ------------------------------------------------------------------------------
# deliberately awkward banking words
RARE = "unaffordable mortgage prepayment"   # three deliberately awkward banking words

bert = AutoTokenizer.from_pretrained("bert-base-uncased")   # BERT's WordPiece tokenizer
show("16", "HUGGING FACE TOKENIZERS", bert.tokenize(RARE),   # cut them with BERT's tokenizer and show the pieces
     "one line loads the exact tokenizer any published model was trained with",
     "'##' marks a continuation — use the wrong tokenizer and the model reads nonsense")

# the encoding used by GPT-4 class models
enc = tiktoken.get_encoding("cl100k_base")   # load the vocabulary that GPT-4 class models use
show("17", "TIKTOKEN", [enc.decode([i]) for i in enc.encode(RARE)],   # cut the same words and turn each number back into readable text
     "count tokens BEFORE you call the API, so cost and context limits are predictable",
     "this is OpenAI's counter only — it is not valid for costing Claude or Llama")

# a scratch folder for the model we are about to train
folder = tempfile.mkdtemp()   # make a temporary folder that cleans itself up afterwards
# where we will write the training text
corpus_path = os.path.join(folder, "corpus.txt")   # decide where inside it the training text will live
# 400 news articles
open(corpus_path, "w").write(" ".join(reuters.raw(f) for f in reuters.fileids()[:400]))   # write 400 news articles into that file as our training text
#  train our own tokenizer; minloglevel keeps the trainer silent
spm.SentencePieceTrainer.train(input=corpus_path, vocab_size=800,   # train our own tokenizer on it, quietly
                               model_prefix=os.path.join(folder, "m"),
                               model_type="bpe", minloglevel=2)
sp = spm.SentencePieceProcessor(model_file=os.path.join(folder, "m.model"))   # load the tokenizer we just trained, ready to use
show("18", "SENTENCEPIECE", sp.encode(RARE, out_type=str),   # cut the same awkward words with our own tokenizer
     "trains a tokenizer on YOUR corpus — used by Llama, T5 and Gemma",
     "'_' marks a word start; a small vocabulary shatters rare words")


# ------------------------------------------------------------------------------
#  THE MAP — where every concept sits, and where it reappears
# ------------------------------------------------------------------------------
print("\n" + "=" * 78)                               # a divider line
print("  THE MAP")                                   # heading
print("=" * 78)                                      # a divider line

# every concept, its rung, and where the course uses it again
MAP = [   # every concept, its rung on the ladder, and where it returns later
    ("01 Tokenization",   "clean",   "Day 2 — sub-word tokenizers; every bill"),
    ("02 Stemming",       "clean",   "keyword search indexes"),
    ("03 Lemmatization",  "clean",   "anything a human will read"),
    ("04 Stop words",     "clean",   "search indexing; the warning about 'not'"),
    ("05 Linguistic analysis", "structure", "Day 7 — extracting terms from agreements"),
    ("14 POS tagging",    "structure", "correct lemmas; aspect sentiment"),
    ("06 Similarity",     "the wall", "Day 5 — the reason vector databases exist"),
    ("07 Vectorization",  "numbers", "Day 6 — the keyword half of hybrid search"),
    ("10 TF-IDF",         "numbers", "Day 6 — hybrid retrieval, alongside embeddings"),
    ("08 Embeddings",     "meaning", "Day 5 and 6 — this IS retrieval in RAG"),
    ("09 Word2Vec",       "meaning", "Day 2 — rebuilt with attention"),
    ("11 Classification", "task",    "Day 8 — routing inside an agent"),
    ("12 Sentiment",      "task",    "Day 8 — prioritising a queue"),
    ("13 NER",            "task",    "Day 6 — metadata filters for retrieval"),
    ("15 N-grams",        "task",    "Day 2 — replaced by attention, same objective"),
    ("16 HF tokenizers",  "tooling", "Day 2 onwards — every open-weight model"),
    ("17 tiktoken",       "tooling", "Day 3 — predicting cost before you spend"),
    ("18 SentencePiece",  "tooling", "Day 2 — how Llama, T5 and Gemma read text"),
]
print(f"\n   {'CONCEPT':<24} {'RUNG':<11} where it comes back")   # column titles
print("   " + "-" * 74)                              # a divider line
for concept, rung, later in MAP:                     # walk through every concept
    print(f"   {concept:<24} {rung:<11} {later}")    # print the row

# the closing argument
print("\n   >> Nothing on this list is historical trivia. Every single row")   # the closing argument, printed across the next few lines
# two concrete examples
print("      reappears between Day 2 and Day 10. TF-IDF and NER are still")   # continue that argument
# they are not replaced
print("      load-bearing inside a modern RAG system, which is why we spent")   # continue it
# and why Day 1 came first
print("      a day on them before touching a language model.")   # and finish it

# what to do next
print("\n   >> If any BREAKS line above surprised you, open that numbered file.")   # tell the reader what to do if a BREAKS line surprised them
# the long version
print("      That is where the failure is demonstrated properly rather than")   # continue that instruction
print("      summarised in one sentence.\n")         # the point of files 01-18


# ==============================================================================
#  KEY TAKEAWAY
#     characters -> tokens -> structure -> numbers -> meaning. Every rung needs
#     the one below it, and every technique on the ladder has a failure mode you
#     can name. Knowing the failure modes is the part clients pay for; the code
#     is four lines each.
#     THE THREE IDEAS THAT SURVIVE INTO EVERYTHING ELSE
#       Tokenize. Embed. Predict the next token. Those are files 01, 08 and 15,
#       and together they are still the whole of a modern language model.
# ==============================================================================

# -> eighteen concepts, each in five lines of code or fewer
# -> every block prints WHAT it produced, WHY a bank cares, and how it BREAKS
# -> the BREAKS lines are the summary of Day 1; the wins are the easy part
# -> word overlap rates an unrelated sentence above a perfect match — the wall
# -> bag of words gives two opposite sentences identical rows
# -> embeddings clear the wall, and that is exactly what RAG uses on Day 5
