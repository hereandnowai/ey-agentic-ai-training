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

import os                                            # lets us set options before the AI libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # keep download bars out of a classroom terminal
os.environ["TRANSFORMERS_VERBOSITY"] = "error"       # only show real errors, not chatty notices

import tempfile                                      # a scratch folder for the SentencePiece model
import warnings                                      # lets us hide harmless library notices
from collections import Counter, defaultdict         # for counting words and word pairs

warnings.filterwarnings("ignore")                    # keep the output clean for teaching

import nltk                                          # the classic toolkit for working with text
import spacy                                         # the modern toolkit that understands grammar
import tiktoken                                      # OpenAI's tokenizer — what your API bill is counted in
import sentencepiece as spm                          # the tokenizer trainer used by Llama, T5 and Gemma
from gensim.models import Word2Vec                   # trains word embeddings from raw text
from nltk.corpus import reuters, stopwords          # financial news, and the list of common words
from nltk.sentiment import SentimentIntensityAnalyzer  # the rule-based sentiment scorer
from nltk.stem import PorterStemmer                  # the "chop the ending off" tool
from nltk.tokenize import word_tokenize              # the proper word splitter
from scipy.sparse import csr_matrix                  # the concrete sparse type our matrices really are
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer   # text -> numbers
from sklearn.linear_model import LogisticRegression  # the simple classifier
from transformers import AutoTokenizer               # loads any published tokenizer

for corpus in ["punkt_tab", "stopwords", "wordnet", "reuters", "vader_lexicon", "omw-1.4"]:   # the data we need
    nltk.download(corpus, quiet=True)                # download it once, silently

nlp = spacy.load("en_core_web_md")                   # the medium model — it has word vectors, sm does not


# ------------------------------------------------------------------------------
#  SHARED SETUP — one running example, and a printing helper
# ------------------------------------------------------------------------------
#  Defining these once keeps every concept below down to a few lines.
# ------------------------------------------------------------------------------
SENTENCE = "Priya didn't pay the EMI of Rs.45,000 on 3rd May; interest applies."   # our running example
COMPLAINT = "I did not receive my refund and I am not happy with this service"     # a complaint, for stop words
REUTERS_SENTS = [[w.lower() for w in s if w.isalpha() and len(w) > 1] for s in reuters.sents()]   # 54k news sentences
STOPS = set(stopwords.words("english"))              # the standard list of common words


def show(number, name, what, why, breaks):           # print one concept in a fixed, readable shape
    print(f"\n{number} {name}")                      # the file number and the concept name
    print(f"   WHAT   {what}")                        # what the code just produced
    print(f"   WHY    {why}")                         # the reason a bank cares
    print(f"   BREAKS {breaks}")                      # how it fails — the line that matters


print("\n" + "=" * 78)                               # a divider line
print("  DAY 1 IN ONE FILE — EIGHTEEN CONCEPTS, FIVE LINES OF CODE EACH")   # the title
print("=" * 78)                                      # a divider line
print(f"\n  running example: {SENTENCE}")            # the sentence most concepts use


# ------------------------------------------------------------------------------
#  RUNG ONE — CLEANING (files 01 to 04)
# ------------------------------------------------------------------------------
tokens = word_tokenize(SENTENCE)                     # split into words the proper way, not on spaces
show("01", "TOKENIZATION", tokens[:9],
     "you are billed per token, and every later step counts tokens",
     "splitting on spaces glues \"didn't\" together and hides the negation")

stems = [PorterStemmer().stem(w) for w in ["business", "policies", "universe", "university"]]   # chop endings
show("02", "STEMMING", stems,
     "collapses invested/investing/invests so a search finds all three",
     "universe and university both become 'univers' — two ideas silently merged")

lemmas = [(t.text, t.lemma_) for t in nlp("policies was banking better")]   # look each word up in a dictionary
show("03", "LEMMATIZATION", lemmas,
     "same job as stemming but always returns a real word",
     "needs the word's job: 'banking' is 'banking' as a noun, 'bank' as a verb")

kept = [w for w in COMPLAINT.split() if w.lower() not in STOPS]   # drop the common glue words
show("04", "STOP WORD REMOVAL", " ".join(kept),
     f"{len(COMPLAINT.split())} words became {len(kept)} — a smaller, faster index",
     "'not' is on the standard list, so a complaint just became praise")


# ------------------------------------------------------------------------------
#  RUNG TWO — STRUCTURE (files 05 and 14)
# ------------------------------------------------------------------------------
doc = nlp("The bank rejected the customer")          # let spaCy read the grammar
links = [(t.text, t.dep_, t.head.text) for t in doc if t.dep_ in ("nsubj", "dobj")]   # who did what to whom
show("05", "LINGUISTIC ANALYSIS", links,
     "'bank rejected customer' and 'customer rejected bank' go to different teams",
     "costs more than counting, and needs a model per language")

tags = [(t.text, t.pos_) for t in nlp("The angry customer rejected our expensive loan")]   # label each word's job
show("14", "POS TAGGING", tags,
     "nouns = what it is about, verbs = what happened, adjectives = what they think",
     "one wrong tag feeds a wrong lemma into everything downstream")


# ------------------------------------------------------------------------------
#  THE WALL — why counting is not enough (file 06)
# ------------------------------------------------------------------------------
a, b, c = "I want to apply for a home loan", "I need to request a housing mortgage", "I want to close my savings account"
def shared(x, y):                                    # what fraction of the meaningful words do two sentences share
    X, Y = {*x.lower().split()} - STOPS, {*y.lower().split()} - STOPS   # drop stop words from BOTH sides first
    return len(X & Y) / max(1, len(X | Y))           # shared words divided by all words
show("06", "SEMANTIC SIMILARITY", {"same meaning A~B": round(shared(a, b), 2), "unrelated A~C": round(shared(a, c), 2)},
     "a customer never uses your help centre's vocabulary",
     "word overlap scores the UNRELATED pair higher — matching spelling is not matching meaning")


# ------------------------------------------------------------------------------
#  RUNG THREE — NUMBERS (files 07 and 10)
# ------------------------------------------------------------------------------
pair = ["the bank rejected the customer", "the customer rejected the bank"]   # two opposite sentences
grid = csr_matrix(CountVectorizer().fit_transform(pair)).toarray()   # turn them into rows of word counts
show("07", "VECTORIZATION", grid.tolist(),
     "text becomes a grid of numbers, so mathematics becomes possible",
     "the two rows are IDENTICAL — bag of words throws word order away")

DOCS = ["the card was stolen", "the loan was approved", "the card was blocked",
        "fraud on the account", "the loan was repaid"]   # five tiny complaint documents
rarity = TfidfVectorizer().fit(DOCS)                 # learn how rare each word is across the five documents
idf = sorted(zip(rarity.get_feature_names_out(), rarity.idf_), key=lambda p: p[1])   # lowest score first
show("10", "TF-IDF", [(w, round(s, 2)) for w, s in idf[:2] + idf[-2:]],
     "rare words carry the signal; 'the' is in every document so it scores lowest",
     "still matches spelling — 'car loan' and 'vehicle finance' score zero together")


# ------------------------------------------------------------------------------
#  RUNG FOUR — MEANING (files 08 and 09)
# ------------------------------------------------------------------------------
loan, mortgage, banana = nlp("loan"), nlp("mortgage"), nlp("banana")   # three words as positions on a map
show("08", "EMBEDDINGS", {"loan~mortgage": round(loan.similarity(mortgage), 2), "loan~banana": round(loan.similarity(banana), 2)},
     "meaning became distance, so 'my card got blocked' can find 'unblock your debit card'",
     "one fixed vector per word — a river bank and a high-street bank share it")

w2v = Word2Vec(REUTERS_SENTS, vector_size=80, min_count=5, workers=4, epochs=6, seed=1)   # learn a map from raw text
show("09", "WORD2VEC", [w for w, _ in w2v.wv.most_similar("oil", topn=4)],
     "nobody labelled anything — it learned from 1.7M words of financial news alone",
     "it has never heard of a guitar; trained narrow, it knows only its own field")


# ------------------------------------------------------------------------------
#  THE JOBS THIS UNLOCKS (files 11, 12, 13, 15)
# ------------------------------------------------------------------------------
TRAIN = [("my card is blocked", "card"), ("atm ate my card", "card"), ("reset my pin", "card"),
         ("I need a home loan", "loan"), ("what is the emi", "loan"), ("housing loan rate", "loan"),
         ("someone stole my money", "fraud"), ("unauthorised transaction", "fraud"), ("a phishing email", "fraud")]
vec = CountVectorizer().fit([t for t, _ in TRAIN])   # the counting tool, fitted on our training text
clf = LogisticRegression(max_iter=1000).fit(vec.transform([t for t, _ in TRAIN]), [l for _, l in TRAIN])   # fit the classifier
show("11", "CLASSIFICATION", clf.predict(vec.transform(["my card was declined at the shop", "I want a housing loan"])).tolist(),
     "routes a message to the right team without anyone writing rules",
     "it learned CLUES from 9 examples — new wording it has never seen defaults to one label")

sia = SentimentIntensityAnalyzer()                   # the rule-based scorer
scores = {t: sia.polarity_scores(t)["compound"] for t in ["the service is good", "the service is not good"]}   # score both
show("12", "SENTIMENT ANALYSIS", scores,
     "find the angriest customer first, before a human reads anything",
     "'my money has vanished' scores -0.22 — milder than a 40-minute wait. It counts words, not situations")

KYC = "Priya Sharma of HDFC Bank in Mumbai owes Rs.12,500 on 12th June 2026."   # a sentence full of facts
show("13", "NAMED ENTITY RECOGNITION", [(e.text, e.label_) for e in nlp(KYC).ents],
     "turns prose into database rows — ten thousand agreements become a table",
     "look at what is MISSING — Rs.12,500 was never tagged. It fails silently, which is how file 13's redaction leaked")

after = defaultdict(Counter)                         # remember what word follows each pair of words
for s in REUTERS_SENTS[:20000]:                      # read twenty thousand sentences
    for x, y, z in zip(s, s[1:], s[2:]):             # slide a three-word window along each one
        after[(x, y)][z] += 1                        # count what came third
show("15", "TEXT GENERATION (N-GRAMS)", after[("the", "bank")].most_common(3),
     "predict the next word, repeat — the same objective as GPT and Claude",
     "it can see only the previous TWO words, so long text drifts off topic. Attention fixed this")


# ------------------------------------------------------------------------------
#  THE TOKENIZERS REAL MODELS USE (files 16, 17, 18)
# ------------------------------------------------------------------------------
RARE = "unaffordable mortgage prepayment"            # deliberately awkward banking words

bert = AutoTokenizer.from_pretrained("bert-base-uncased")   # BERT's WordPiece tokenizer
show("16", "HUGGING FACE TOKENIZERS", bert.tokenize(RARE),
     "one line loads the exact tokenizer any published model was trained with",
     "'##' marks a continuation — use the wrong tokenizer and the model reads nonsense")

enc = tiktoken.get_encoding("cl100k_base")           # the encoding used by GPT-4 class models
show("17", "TIKTOKEN", [enc.decode([i]) for i in enc.encode(RARE)],
     "count tokens BEFORE you call the API, so cost and context limits are predictable",
     "this is OpenAI's counter only — it is not valid for costing Claude or Llama")

folder = tempfile.mkdtemp()                          # a scratch folder for the model we are about to train
corpus_path = os.path.join(folder, "corpus.txt")     # where we will write the training text
open(corpus_path, "w").write(" ".join(reuters.raw(f) for f in reuters.fileids()[:400]))   # 400 news articles
spm.SentencePieceTrainer.train(input=corpus_path, model_prefix=os.path.join(folder, "m"),   # train our own tokenizer
                               vocab_size=800, model_type="bpe", minloglevel=2)   # minloglevel keeps it silent
show("18", "SENTENCEPIECE", spm.SentencePieceProcessor(model_file=os.path.join(folder, "m.model")).encode(RARE, out_type=str),
     "trains a tokenizer on YOUR corpus — used by Llama, T5 and Gemma",
     "'_' marks a word start. A small vocabulary shatters rare words into many pieces, which costs tokens")


# ------------------------------------------------------------------------------
#  THE MAP — where every concept sits, and where it reappears
# ------------------------------------------------------------------------------
print("\n" + "=" * 78)                               # a divider line
print("  THE MAP")                                   # heading
print("=" * 78)                                      # a divider line

MAP = [                                              # every concept, its rung, and where the course uses it again
    ("01 Tokenization",   "clean",   "Day 2 file 10 — sub-word tokenizers; every API bill"),
    ("02 Stemming",       "clean",   "keyword search indexes"),
    ("03 Lemmatization",  "clean",   "anything a human will read"),
    ("04 Stop words",     "clean",   "search indexing — and a permanent warning about 'not'"),
    ("05 Linguistic analysis", "structure", "Day 7 — extracting terms from agreements"),
    ("14 POS tagging",    "structure", "feeding correct lemmas; aspect-based sentiment"),
    ("06 Similarity",     "the wall", "Day 5 — the reason vector databases exist"),
    ("07 Vectorization",  "numbers", "Day 6 — the keyword half of hybrid search"),
    ("10 TF-IDF",         "numbers", "Day 6 — hybrid retrieval, alongside embeddings"),
    ("08 Embeddings",     "meaning", "Day 5 and 6 — this IS retrieval in RAG"),
    ("09 Word2Vec",       "meaning", "Day 2 — the idea transformers rebuilt with attention"),
    ("11 Classification", "task",    "Day 8 — routing inside an agent"),
    ("12 Sentiment",      "task",    "Day 8 — prioritising a queue"),
    ("13 NER",            "task",    "Day 6 — the metadata filters that make retrieval accurate"),
    ("15 N-grams",        "task",    "Day 2 — replaced by attention, same objective"),
    ("16 HF tokenizers",  "tooling", "Day 2 onwards — every open-weight model"),
    ("17 tiktoken",       "tooling", "Day 3 onwards — predicting cost before you spend it"),
    ("18 SentencePiece",  "tooling", "Day 2 — how Llama, T5 and Gemma read text"),
]
print(f"\n   {'CONCEPT':<24} {'RUNG':<11} where it comes back")   # column titles
print("   " + "-" * 74)                              # a divider line
for concept, rung, later in MAP:                     # walk through every concept
    print(f"   {concept:<24} {rung:<11} {later}")    # print the row

print("\n   >> Nothing on this list is historical trivia. Every single row")   # the closing argument
print("      reappears between Day 2 and Day 10. TF-IDF and NER are still")    # two concrete examples
print("      load-bearing inside a modern RAG system, which is why we spent")   # they are not replaced
print("      a day on them before touching a language model.")   # and why Day 1 came first

print("\n   >> If any BREAKS line above surprised you, open that numbered file.")   # what to do next
print("      That is where the failure is demonstrated properly rather than")     # the long version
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
