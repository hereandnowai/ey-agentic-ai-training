# ==============================================================================
#  DAY 1 · DATA INGESTION AND PROCESSING · 04 — MINI-PROJECT
#  EMBEDDINGS + CLUSTERING: FINDING THEMES NOBODY LABELLED
# ==============================================================================
#
#  THE DAY 1 FINALE
#     This file puts both topics together. From topic 1 we take embeddings; from
#     topic 2 we take loading and cleaning. The result answers a question a real
#     bank actually asks:
#
#         "Nobody has read these 120 complaints. What are they ABOUT?"
#
#  THE DIFFERENCE FROM DAY 1 FILE 11
#     In file 11 we did CLASSIFICATION: we had labels, and taught a model to
#     reproduce them. That is SUPERVISED learning.
#     Here we throw the labels away and ask the computer to find the groupings by
#     itself. That is UNSUPERVISED learning, and it is what you reach for when
#     nobody has labelled anything — which is the normal situation.
#     We keep the real categories hidden until the end, purely to mark the
#     computer's homework.
#
#  THE PIPELINE
#     load -> clean -> embed each message -> cluster -> inspect -> plot
#     Every step is one we have already met. Today they connect.
#
#  ABOUT THIS FILE
#     We cluster the complaints, score how well the clusters match reality, and
#     then re-run the whole thing using embeddings we train ourselves — which
#     confirms, with numbers, the warning from topic 1 file 09 about small
#     corpora. Finally we draw the clusters and save the picture.
# ==============================================================================

import os                                              # lets us set options before matplotlib loads
os.environ["MPLBACKEND"] = "Agg"                       # draw to a file, not a window (works over SSH)

import pathlib                                         # a tidy way to build file paths
import warnings                                        # lets us silence library warnings

warnings.filterwarnings("ignore")                      # keep the classroom output clean

import matplotlib.pyplot as plt                        # for drawing the picture
import numpy as np                                     # for working with lists of numbers
import pandas as pd                                    # the spreadsheet-in-code library
import spacy                                           # gives us pre-trained word embeddings
from gensim.models import Word2Vec                     # trains our own embeddings, for comparison
from sklearn.cluster import KMeans                     # the clustering algorithm
from sklearn.decomposition import PCA                  # squashes 300 numbers down to 2 for plotting
from sklearn.metrics import adjusted_rand_score        # scores how well clusters match real categories

from observability import observe, status, trace_url   # our one-line tracing helper

DATA = pathlib.Path(__file__).parent / "data"          # where the data lives
HERE = pathlib.Path(__file__).parent                   # where to save the picture

pd.set_option("display.width", 100)                    # let tables use the full width

print("\n0) OBSERVABILITY")                            # heading
print("   ", status())                                 # is tracing on?


# ------------------------------------------------------------------------------
#  PART 1 — Load and clean (everything from files 02 and 03, in one block)
# ------------------------------------------------------------------------------
print("\n1) LOAD AND CLEAN")                           # heading

with observe("load and clean complaints") as step:     # record the whole preparation
    df = pd.read_csv(DATA / "complaints.csv")          # load  (file 02)
    before = len(df)                                   # remember the starting size
    df = df.drop_duplicates()                          # remove repeats  (file 03)
    df["branch"] = df["branch"].str.strip().str.title()   # standardise text  (file 03)
    df["category"] = df["category"].str.strip().str.lower()   # standardise text  (file 03)
    step.result(loaded=before, cleaned=len(df))        # record the outcome

print(f"   loaded {before} rows, {len(df)} after cleaning")   # the size
print(f"   {df['category'].nunique()} categories exist in the file, but we are")   # what we know
print("   about to pretend we cannot see them.")       # the rule of this exercise

messages = df["message"].tolist()                      # the text we will work with
true_labels = df["category"].tolist()                  # HIDDEN until part 5, for marking only


# ------------------------------------------------------------------------------
#  PART 2 — Turn each message into numbers
# ------------------------------------------------------------------------------
#  Topic 1 file 08 gave every WORD an embedding. A message is several words, so
#  we average their embeddings into one vector for the whole message. Simple, and
#  it works well for short text like this.
# ------------------------------------------------------------------------------
print("\n2) EMBEDDING EACH MESSAGE")                   # heading

nlp = spacy.load("en_core_web_md")                     # the model WITH real word vectors


def message_vector(text):                              # turn one message into a single vector
    doc = nlp(text)                                    # run it through spaCy
    useful = [t for t in doc                           # keep only meaningful words
              if not t.is_stop and not t.is_punct and t.has_vector]   # drop glue and punctuation
    if not useful:                                     # nothing meaningful survived
        return np.zeros(nlp.vocab.vectors_length)      # return an empty vector
    return np.mean([t.vector for t in useful], axis=0)   # average the word vectors


with observe("embed messages", count=len(messages)) as step:   # record the embedding step
    X = np.vstack([message_vector(m) for m in messages])   # one row of numbers per message
    step.result(shape=list(X.shape))                   # record the resulting shape

print(f"   {len(messages)} messages -> a grid of {X.shape[0]} rows x {X.shape[1]} numbers")   # the result
print("   each row is one complaint, positioned on the map of meaning from file 08")   # what it means
print("\n   >> We dropped stop words first, exactly as topic 1 file 08 showed:")   # the callback
print("      glue words drag every message towards every other message.")          # why it matters


# ------------------------------------------------------------------------------
#  PART 3 — Cluster them
# ------------------------------------------------------------------------------
print("\n3) CLUSTERING")                               # heading

N_CLUSTERS = 3                                         # how many groups to look for

with observe("kmeans clustering", clusters=N_CLUSTERS) as step:   # record the clustering
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)   # the algorithm
    cluster_ids = kmeans.fit_predict(X)                # assign every message to a group
    df["cluster"] = cluster_ids                        # keep the answer alongside the data
    sizes = pd.Series(cluster_ids).value_counts().sort_index().to_dict()   # how big each group is
    step.result(sizes={int(k): int(v) for k, v in sizes.items()})   # record the group sizes

print(f"   asked KMeans to find {N_CLUSTERS} groups")   # what we asked for
print("   group sizes:", {int(k): int(v) for k, v in sizes.items()})   # what it found

print("\n   HOW KMEANS WORKS, in one paragraph:")      # explain the algorithm briefly
print("     Drop 3 pins at random on the map. Assign every message to its")   # step 1
print("     nearest pin. Move each pin to the centre of the messages it")     # step 2
print("     collected. Repeat until the pins stop moving. That is all.")      # step 3

print("\n   NOTE: we CHOSE 3. Nobody told the algorithm there are three kinds")   # an honest caveat
print("   of complaint. Choosing the number of clusters is the hard part of")     # the real difficulty
print("   this method, and there are tools for it (the 'elbow method',")           # what helps
print("   silhouette scores) that are worth reading about.")                       # further study


# ------------------------------------------------------------------------------
#  PART 4 — What is inside each cluster?
# ------------------------------------------------------------------------------
print("\n4) READING THE CLUSTERS")                     # heading

for cluster in range(N_CLUSTERS):                      # look at each group in turn
    group = df[df["cluster"] == cluster]               # the messages in this group

    words = " ".join(group["message"]).lower().split()   # all their words together
    stop = nlp.Defaults.stop_words                     # the glue words to ignore
    meaningful = [w for w in words if w not in stop and len(w) > 3]   # keep the informative ones
    top_words = pd.Series(meaningful).value_counts().head(5)   # the five most common

    print(f"\n   CLUSTER {cluster}  ({len(group)} complaints)")   # the group heading
    print(f"      common words : {', '.join(top_words.index)}")   # what it talks about
    print(f"      an example   : \"{group['message'].iloc[0]}\"")   # a sample message

print("\n   >> Read the common words and you can NAME each cluster yourself.")   # the human step
print("      That naming is the actual deliverable of an exercise like this.")    # what a business wants


# ------------------------------------------------------------------------------
#  PART 5 — Marking the homework
# ------------------------------------------------------------------------------
print("\n5) HOW WELL DID IT DO?")                      # heading

with observe("score clusters against true categories") as step:   # record the scoring
    score = adjusted_rand_score(true_labels, cluster_ids)   # 1.0 = perfect, 0.0 = random
    step.result(adjusted_rand_index=round(float(score), 3))   # record the score

crosstab = pd.crosstab(                                # cross-tabulate clusters against reality
    pd.Series(true_labels, name="true category"),      # the labels we hid
    pd.Series(cluster_ids, name="cluster"),            # what the computer decided
)

print("   the real categories versus the discovered clusters:\n")   # heading
print(crosstab)                                        # the grid

print(f"\n   Adjusted Rand Index: {score:.3f}")        # the single-number score
print("      1.00 = a perfect match, 0.00 = no better than random guessing")   # how to read it

print("\n   READING THE GRID")                         # interpret the result honestly
for category in crosstab.index:                        # for each real category
    row = crosstab.loc[category]                       # its distribution across clusters
    best = int(row.idxmax())                           # which cluster holds most of it
    share = row.max() / row.sum()                      # what proportion landed there
    verdict = "cleanly separated" if share > 0.9 else "split across clusters"   # a plain reading
    print(f"      {category:<8} {share:.0%} landed in cluster {best}  ({verdict})")   # the summary

print("\n   >> The computer never saw a single label, and still rediscovered")   # the achievement
print("      most of the structure. That is genuinely useful on a corpus")       # why it matters
print("      nobody has read.")                                                   # the practical value
print("   >> Where a category splits, that is worth investigating rather than")   # the honest note
print("      dismissing — it often means the category itself covers two")         # what it can reveal
print("      genuinely different things.")                                        # a real finding


# ------------------------------------------------------------------------------
#  PART 6 — Proving topic 1's warning, with numbers
# ------------------------------------------------------------------------------
#  Topic 1 file 09 ended with a rule: for ordinary English, start with a
#  pre-trained model, because you cannot out-read the internet. Let us test that
#  claim on this exact task instead of taking it on trust.
# ------------------------------------------------------------------------------
print("\n6) PRE-TRAINED vs TRAINING OUR OWN")          # heading

with observe("train word2vec on this corpus") as step:   # record the experiment
    sentences = [[w.lower() for w in m.split()] for m in messages]   # tokenize the messages
    own_model = Word2Vec(sentences, vector_size=100, window=5,       # train on OUR data only
                         min_count=1, sg=1, epochs=50, seed=42, workers=1)

    def own_vector(text):                              # embed a message with our own model
        words = [w.lower() for w in text.split() if w.lower() in own_model.wv]   # known words only
        if not words:                                  # nothing recognised
            return np.zeros(100)                       # an empty vector
        return np.mean([own_model.wv[w] for w in words], axis=0)   # average them

    X_own = np.vstack([own_vector(m) for m in messages])   # embed everything our way
    own_clusters = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10).fit_predict(X_own)
    own_score = adjusted_rand_score(true_labels, own_clusters)   # score it the same way
    step.result(adjusted_rand_index=round(float(own_score), 3), corpus_words=len(own_model.wv))

print(f"   {'EMBEDDINGS USED':<38}{'TRAINED ON':<26}{'SCORE'}")   # column titles
print("   " + "-" * 74)                                # a divider line
print(f"   {'pre-trained (spaCy en_core_web_md)':<38}{'billions of words':<26}{score:.3f}")   # theirs
print(f"   {'our own Word2Vec':<38}{str(len(messages)) + ' short messages':<26}{own_score:.3f}")   # ours

print(f"\n   >> Topic 1 file 09 said you cannot out-read the internet with a tiny")   # the callback
print("      corpus. Here is that claim as a number, on a real task.")                # made concrete
print("   >> Our own model saw a few hundred words. It has no idea that 'card'")      # why ours failed
print("      and 'ATM' are related, because nothing in this corpus taught it.")       # the mechanism
print("   >> THE RULE: train your own embeddings only when your field has private")   # when to train
print("      vocabulary a general model has never seen. Otherwise, start pre-trained.")   # the default


# ------------------------------------------------------------------------------
#  PART 7 — Draw the picture
# ------------------------------------------------------------------------------
print("\n7) DRAWING THE CLUSTERS")                     # heading

with observe("reduce to 2d and plot") as step:         # record the plotting step
    flat = PCA(n_components=2, random_state=42).fit_transform(X)   # squash 300 numbers into 2

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))   # two pictures side by side

    for cluster in range(N_CLUSTERS):                  # plot each discovered cluster
        mask = cluster_ids == cluster                  # the points in this cluster
        left.scatter(flat[mask, 0], flat[mask, 1], s=45, alpha=0.75,   # draw them
                     label=f"cluster {cluster}")
    left.set_title("What the computer found\n(no labels were used)")   # honest title
    left.legend(fontsize=9)                            # a key
    left.set_xlabel("meaning dimension 1")             # axis labels
    left.set_ylabel("meaning dimension 2")             # axis labels

    for category in sorted(set(true_labels)):          # plot the real categories
        mask = np.array(true_labels) == category       # the points in this category
        right.scatter(flat[mask, 0], flat[mask, 1], s=45, alpha=0.75, label=category)
    right.set_title("The real categories\n(the answer key)")   # honest title
    right.legend(fontsize=9)                           # a key
    right.set_xlabel("meaning dimension 1")            # axis labels

    fig.suptitle("Day 1 mini-project: complaint themes discovered by clustering", fontsize=12)
    fig.tight_layout()                                 # tidy the spacing
    output = HERE / "clusters.png"                     # where to save it
    fig.savefig(output, dpi=120)                       # write the picture to disk
    plt.close(fig)                                     # release the figure
    step.result(saved_to=output.name)                  # record where it went

print(f"   saved the picture to: {output.name}")       # tell the reader
print("   open it and compare the two panels side by side.")   # what to do with it

print("\n   WHAT PCA DID, and its honest limitation")   # explain the squashing
print("     Each message had 300 numbers. A page has 2 dimensions. PCA finds the")   # what PCA is for
print("     2 directions that preserve the most spread and throws the rest away.")   # how it works
print("     So points that look close on the page may be further apart in the")      # the caveat
print("     real 300-dimensional space. The picture is a useful shadow of the")      # the honest framing
print("     truth, not the truth itself.")                                            # stated plainly

link = trace_url()                                     # the trace for this run
if link:                                               # tracing was on
    print(f"\n   the whole pipeline was recorded: {link}")   # show the link


# ==============================================================================
#  KEY TAKEAWAY
#     UNSUPERVISED learning finds structure with no labels at all — which is the
#     normal situation, because almost nothing arrives labelled.
#     THE PIPELINE, and every piece came from Day 1:
#       load (file 02) -> clean (file 03) -> embed (topic 1 file 08)
#       -> cluster (KMeans) -> inspect -> plot
#     We scored it honestly against the hidden labels, and we re-ran it with
#     embeddings trained on our own tiny corpus to put a NUMBER on topic 1's
#     warning about small data.
#     CHOOSING the number of clusters is the hard part, and it is a judgement
#     call, not an output.
#     THIS IS THE SHAPE OF DAY 5. Embed documents, measure closeness, retrieve
#     what matters. Today we grouped them; on Day 5 we search them.
# ==============================================================================

# -> 120 cleaned complaints become a 300-number vector each
# -> KMeans finds 3 groups without ever seeing a label
# -> the groups are scored against the hidden categories with the Rand index
# -> embeddings trained on our own tiny corpus score far worse, proving file 09
# -> a two-panel picture is saved comparing discovery against the answer key
