# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 21 — THE SAME MAP, RENTED INSTEAD OF BUILT
# ============================================================================
#
#  YOU HAVE SEEN THIS PICTURE BEFORE
#     File 09 drew a map of words, where similar meanings landed near each
#     other. We built that map ourselves, from Reuters news, in ten seconds.
#     This file draws the SAME picture — but instead of training anything, we
#     rent a map somebody else already built from most of the internet.
#
#  BUILD OR BUY? THAT IS THE WHOLE LESSON
#     File 09's map      free, ours, 100 numbers, 10,107 words, no guitar
#     This file's map    paid, hosted, 3,072 numbers, knows almost every word
#     Neither is "better". They fail in opposite directions, and a bank picks
#     the one whose failure it can live with.
#
#  WHY DOES A BANK CARE?
#     The rented map already understands "mortgage" and "guitar" on day one,
#     with no training. But every word you look up leaves your building and
#     costs a fraction of a penny. For public words that is a bargain. For
#     customer names it is a data-protection conversation.
#
#  ABOUT THIS FILE
#     A web page with a text box. Type any words, comma separated, and it
#     draws them. Try words file 09 could not handle: guitar, mango, cricket.
#
#  HOW TO RUN IT
#     uv run python day_01/01_nlp_and_text_processing/21_word_map_with_a_hosted_model.py
#     Then open the http://127.0.0.1:7860 link it prints. Ctrl-C to stop.
# ============================================================================

import os                                   # to read settings from the machine
import matplotlib                           # the drawing library
matplotlib.use("Agg")                       # draw to an image, never pop a window
import matplotlib.pyplot as plt             # the short name for drawing commands
import gradio as gr                         # builds the web page for us
import numpy as np                          # for working with lists of numbers
from dotenv import load_dotenv              # reads the hidden .env file
from openai import OpenAI                   # the standard client library
from sklearn.decomposition import PCA       # squashes 3,072 numbers down to 2

load_dotenv()                               # pull .env into the environment

#  The same client as Day 2 file 03. Same key, same address — we just ask for
#  embeddings this time instead of a chat reply.
client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url=os.environ["OPENROUTER_BASE_URL"],
)
MODEL = "openai/text-embedding-3-large"


# ----------------------------------------------------------------------------
#  PART 1 — Turn words into numbers, then into a picture
# ----------------------------------------------------------------------------
def word_map(text):
    """Take typed words, fetch their meanings, draw them on a flat map."""
    words = [w.strip() for w in text.replace(",", " ").split() if w.strip()]
    if len(words) < 3:                      # PCA needs a few points to work with
        raise gr.Error("Please type at least 3 words.")

    #  ONE call for the whole list. Sending 20 words together is far cheaper
    #  and faster than sending 20 separate requests.
    answer = client.embeddings.create(model=MODEL, input=words)
    vectors = np.array([row.embedding for row in answer.data])

    #  3,072 numbers per word, and a page has only 2 directions. PCA keeps the
    #  two that spread the words out most — same trick as file 09.
    flat = PCA(n_components=2, random_state=0).fit_transform(vectors)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(flat[:, 0], flat[:, 1], s=140, c="#7b4fa8", zorder=3)
    for word, (x, y) in zip(words, flat):
        ax.annotate(word, (x, y), fontsize=12, xytext=(8, 5),
                    textcoords="offset points")
    ax.set_title(f"{len(words)} words, {vectors.shape[1]} numbers each")
    ax.grid(alpha=.25)
    ax.margins(0.18)                        # room so labels do not fall off
    return fig


# ----------------------------------------------------------------------------
#  PART 2 — Put a web page around it
# ----------------------------------------------------------------------------
page = gr.Interface(
    fn=word_map,                            # call this when the user submits
    inputs=gr.Textbox(label="Words, separated by commas",
                      value="loan, mortgage, overdraft, guitar, violin, drum"),
    outputs=gr.Plot(),
    title="Word Map — close dots mean similar meaning",
    description="Words the model finds alike are drawn near each other.",
)

if __name__ == "__main__":                  # only run when started directly
    page.launch()


# ----------------------------------------------------------------------------
#  TRY THIS IN CLASS
# ----------------------------------------------------------------------------
#  1. The starting words. Money words cluster; instruments cluster elsewhere.
#  2. Now add: EMI, NEFT, mango, cricket, monsoon
#     File 09's map had never met a single one of those. This one has.
#  3. Try: bank, river, loan
#     "bank" still gets ONE spot, because we sent a bare word with no sentence
#     around it. Rung 2 from file 20, all over again — a hosted model does not
#     escape it. Give it a whole SENTENCE and the problem goes away.


# ============================================================================
#  KEY TAKEAWAY
#     The picture is identical to file 09. Only who built the map changed.
#     BUILD: free, private, tiny, and ignorant of everything outside your own
#     documents — which is sometimes exactly what you want.
#     BUY: knows almost every word on day one, costs money per lookup, and
#     every word you send leaves your building.
#     A one-word lookup still gets one fixed point, however big the model.
#     Meaning depends on the sentence, and that is what Day 2 is about.
# ============================================================================

# -> the same PCA picture, from a rented 3,072-number map instead of our own
# -> it already knows guitar, EMI and mango, which our Reuters map never did
# -> one API call embeds the whole list, which is why we do not loop
# -> a bare word still has only one meaning here; sentences are Day 2
