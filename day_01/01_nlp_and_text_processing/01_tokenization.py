# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 01 — TOKENIZATION
# ============================================================================
#
#  WHAT IS IT?
#     Imagine a sentence written with no spaces: "thecustomerpaidtheemi".
#     Unreadable. Your eyes need the words separated first.
#     Tokenization is that separating job — cutting text into small pieces
#     called "tokens", usually words.
#
#  WHY DOES A COMPUTER NEED IT?
#     A computer sees one long string of characters, not words. Before it can
#     count, compare or learn from text, we must show it where each word ends.
#     This is the FIRST step of every text project — nothing works without it.
#     And it is harder than "split on spaces": "don't" is really two words,
#     while "3.5%" must stay in one piece.
#
#  ABOUT THIS FILE
#     One banking sentence, cut three ways: the naive way (which breaks), the
#     NLTK way, and the spaCy way (which also labels each piece). Then we cut
#     a paragraph into sentences.
# ============================================================================

import nltk                              # the classic toolkit for text
import spacy                             # a modern library for language
from nltk.tokenize import sent_tokenize, word_tokenize   # the two cutters

nltk.download("punkt_tab", quiet=True)   # the rules NLTK uses to find edges
nlp = spacy.load("en_core_web_sm")       # spaCy's small English model

TEXT = "Priya didn't pay the EMI of Rs.45,000 on 3rd May; the bank charged 3.5%."   # the one sentence this whole file works on


# ----------------------------------------------------------------------------
#  PART 1 — The naive way: split wherever there is a space
# ----------------------------------------------------------------------------
print("\n1) NAIVE .split()")   # print a heading so the output is easy to follow
naive = TEXT.split()                     # cut at every space
print(naive)   # show the list of chunks we got back
print("   tokens:", len(naive))   # count how many chunks there are

#  Three things went wrong, and each one costs you later:
#    "didn't"   stays glued, so the negation is invisible
#    "May;"     carries punctuation, so it differs from the word "May"
#    "3.5%."    holds a full stop that is NOT a sentence ending


# ----------------------------------------------------------------------------
#  PART 2 — The NLTK way: a tokenizer that understands punctuation
# ----------------------------------------------------------------------------
print("\n2) NLTK word_tokenize")   # a heading for the second way of cutting
tokens = word_tokenize(TEXT)             # let NLTK cut it properly
print(tokens)   # show the pieces NLTK produced
print("   tokens:", len(tokens))   # count them, so we can compare with the naive way

#  "did" and "n't" are now separate, so negation is searchable. Punctuation
#  became its own token, so "interest" and "interest." count as one word.


# ----------------------------------------------------------------------------
#  PART 3 — The spaCy way: same cutting, plus a label on every piece
# ----------------------------------------------------------------------------
print("\n3) spaCy tokenizer")   # a heading for the third way of cutting
doc = nlp(TEXT)                          # run the sentence through spaCy
print([t.text for t in doc])   # pull the plain text out of every piece and show the list

print(f"\n   {'TOKEN':<12} {'WORD?':<7} {'PUNCT?':<8} NUMBER?")   # column headings, padded so they line up
for t in doc:                            # every token carries useful flags
    print(f"   {t.text:<12} {t.is_alpha!s:<7} {t.is_punct!s:<8} {t.like_num}")   # one row per piece: the word, then three yes/no facts about it


# ----------------------------------------------------------------------------
#  PART 4 — Cutting a paragraph into SENTENCES
# ----------------------------------------------------------------------------
#  Many tasks work sentence by sentence. This cannot be done by splitting on
#  "." either — "Rs.50,00,000" contains a dot but is not a sentence ending.
PARA = ("The customer opened an account in Mumbai. She applied for a home "   # a short paragraph made of three sentences, written across two lines
        "loan of Rs.50,00,000. The bank approved it on 12th June 2026.")

print("\n4) SENTENCE TOKENIZATION")   # a heading for the sentence-cutting part
for i, s in enumerate(sent_tokenize(PARA), 1):    # find where sentences end
    print(f"   {i}. {s}")   # print the sentence with its number in front


# ============================================================================
#  KEY TAKEAWAY
#     Never use .split() on real text. A proper tokenizer already knows about
#     contractions, punctuation and numbers — years of work, one line of code.
#     Token counts are also what every LLM API BILLS you for, so this idea
#     returns on Day 2 (sub-word tokenizers) and every day after.
# ============================================================================

# -> naive split glues "didn't" and leaves punctuation stuck to words
# -> NLTK splits "did" + "n't" so negation survives, and isolates punctuation
# -> spaCy labels each token as word / punctuation / number
# -> the paragraph cuts into 3 sentences, not 5: Rs.50,00,000 stays whole
