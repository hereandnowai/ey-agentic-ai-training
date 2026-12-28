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
#  ABOUT THIS FILE — AN ACTIVITY, NOT A DEMO
#     We train the map on Reuters financial news, then YOU type in as many
#     words as you like and we draw them. Words that mean similar things will
#     land near each other, and you will see it happen with your own words.
#
#     Try a mix on purpose. Something like:
#         oil crude petroleum dollar yen sterling bank loan credit wheat
#     Then try adding an everyday word like "guitar" and see what happens.
# ============================================================================

import matplotlib.pyplot as plt             # draws the picture
import nltk                                 # the classic toolkit for text
import numpy as np                          # for working with lists of numbers
from gensim.models import Word2Vec          # trains the map from raw text
from nltk.corpus import reuters, stopwords  # financial news, and glue words
from sklearn.decomposition import PCA       # squashes 100 numbers down to 2

nltk.download("reuters", quiet=True)        # ~10,000 financial news articles
nltk.download("stopwords", quiet=True)      # the glue-word lists

STOPS = set(stopwords.words("english"))     # the glue words, from file 04


# ----------------------------------------------------------------------------
#  PART 1 — Build the map from real financial news
# ----------------------------------------------------------------------------
#  Clean every sentence: lower-case, letters only, no glue words, nothing tiny.
sentences = [[w.lower() for w in sent
              if w.isalpha() and w.lower() not in STOPS and len(w) > 2]
             for sent in reuters.sents()]

print(f"\n1) READING {len(sentences):,} SENTENCES — takes a few seconds...")

model = Word2Vec([s for s in sentences if len(s) > 3], vector_size=100,
                 window=5, min_count=5, sg=1, epochs=5, seed=42, workers=4)

print(f"   done — the map now holds {len(model.wv.index_to_key):,} words")

#  Nobody labelled anything. The newspapers were their own answer key.


# ----------------------------------------------------------------------------
#  PART 2 — YOUR TURN. Type some words.
# ----------------------------------------------------------------------------
SUGGESTED = "oil crude petroleum dollar yen sterling bank loan credit wheat"

print(f"\n2) TYPE WORDS, SPACE SEPARATED. Enter alone gives: {SUGGESTED}")
answer = input("\n   your words: ").replace(",", " ").lower()
typed = answer.split() or SUGGESTED.split()   # empty? use the suggested list

known = [w for w in typed if w in model.wv]        # words the news taught it
missing = [w for w in typed if w not in model.wv]  # words it never once saw

print(f"\n   on the map    : {known}")
if missing:
    print(f"   NEVER SEEN    : {missing}")

#  Any word in that second list is one our model has never met, because it
#  only ever read financial news. That is not a bug — it is the whole point
#  of training your own map. It knows your jargon and nothing else.

if len(known) < 2:
    raise SystemExit("\n   Need at least 2 known words to draw a map.\n")


# ----------------------------------------------------------------------------
#  PART 3 — Draw it
# ----------------------------------------------------------------------------
#  Each word is 100 numbers, and a page has only 2 directions. PCA finds the
#  two directions that keep the words as spread out as possible. Some detail
#  is genuinely lost — but what survives is who is standing near whom.
flat = PCA(n_components=2, random_state=0).fit_transform(
    np.array([model.wv[w] for w in known]))

fig, ax = plt.subplots(figsize=(10, 7.5))
ax.scatter(flat[:, 0], flat[:, 1], s=140, c="#f0a52b", edgecolors="#7a4f10", zorder=3)
for word, (x, y) in zip(known, flat):
    ax.annotate(word, (x, y), fontsize=13, xytext=(9, 5), textcoords="offset points")

ax.set_title("Your words, placed by meaning alone", fontsize=15)
ax.grid(alpha=.25)
ax.margins(0.18)                            # room so labels do not fall off
fig.tight_layout()
fig.savefig("your_word_map.png", dpi=140)
print("\n3) SAVED your_word_map.png")

#  Only pop up a window if this machine actually has one. Over SSH, or in a
#  notebook runner, plt.show() just prints a warning nobody can act on.
if plt.get_backend().lower() != "agg":      # only if this machine has a screen
    plt.show()                              # pops it up; close it to finish

#  READ THE PICTURE. Nobody told the machine that oil and crude are the same
#  commodity, or that yen and sterling are both money. It worked that out
#  purely from which words kept turning up in the same sentences.
#  Look for a word sitting on its own, like "wheat". That is not a mistake —
#  it means the news simply never put it in the same company as the others.


# ============================================================================
#  KEY TAKEAWAY
#     Word2Vec learns meaning from raw text with NO labels, because the text
#     is its own answer key. You just watched it place YOUR words.
#     THE LIMIT: one fixed position per word, so a river bank and a high-street
#     bank must share a spot. Fixing that is what attention does — Day 2.
#     AND: it only knows what it read. Ours read financial news, so it has
#     never heard of a guitar.
# ============================================================================

# -> the map is built from raw news with no labels at all
# -> words you type land near others that mean similar things
# -> anything outside financial news is simply not on the map
# -> squashing 100 numbers to 2 loses detail, but keeps who is near whom
