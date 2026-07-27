# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 01 — TOKENIZATION
# ==============================================================================
#
#  WHAT IS TOKENIZATION?
#     Imagine handing someone a sentence written with no spaces at all:
#     "thecustomerpaidtheemionthethirdofmay". Unreadable. Your eyes need the
#     words separated before your brain can make sense of them.
#     Tokenization is exactly that separating job. It takes one long piece of
#     text and cuts it into small, meaningful pieces called "tokens" — usually
#     words, but sometimes sentences or even parts of words.
#
#  WHY DOES A COMPUTER NEED THIS?
#     A computer does not see words. It sees one very long string of characters.
#     Before it can count words, compare them, or learn from them, we must tell
#     it where one word ends and the next begins. Tokenization is therefore the
#     FIRST step of almost every text project — nothing else works without it.
#     Cutting is not as easy as "split on spaces": "don't" is really two words
#     (do + n't), and "3.5%" must stay as one piece, not break at the dot.
#
#  ABOUT THIS FILE
#     We take one real banking sentence and cut it three different ways:
#       1. The naive way  — just split on spaces (and see it get things wrong)
#       2. The NLTK way   — a proper word tokenizer that understands punctuation
#       3. The spaCy way  — an industrial tokenizer that also flags each piece
#     We also cut a paragraph into SENTENCES, because many tasks work sentence
#     by sentence rather than word by word.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.tokenize import word_tokenize, sent_tokenize  # two ready-made cutters: one for words, one for sentences
import spacy                                         # a modern, fast library for understanding language

nltk.download("punkt", quiet=True)                   # download the small rules file NLTK uses to find word/sentence edges
nltk.download("punkt_tab", quiet=True)               # newer name for the same rules file (keeps NLTK versions happy)

nlp = spacy.load("en_core_web_sm")                   # load spaCy's small English model (it knows English word rules)
from observability import observe            # our one-line tracing helper (introduced in topic 2)

sentence = "Priya didn't pay the EMI of Rs. 45,000 on 3rd May; the bank charged 3.5% interest."   # one realistic banking sentence


# ------------------------------------------------------------------------------
#  WAY 1 — THE NAIVE WAY: just split wherever there is a space
# ------------------------------------------------------------------------------
print("\n1) NAIVE SPLIT (split on spaces)")        # a heading so the output is easy to read
naive = sentence.split()                             # cut the text at every space; gives a list of chunks
print(naive)                                         # show the chunks
print("count:", len(naive))                          # how many chunks we got
# Notice the problems: "didn't" stays glued together, and "May;" and "interest."
# still carry punctuation stuck to them. The computer would treat "interest."
# and "interest" as two completely different words. That is a real bug.


# ------------------------------------------------------------------------------
#  WAY 2 — THE NLTK WAY: a tokenizer that understands punctuation
# ------------------------------------------------------------------------------
print("\n2) NLTK word_tokenize")                     # heading
with observe("nltk tokenization", sentence=sentence) as step:   # record this step (see day_01/02)
    nltk_tokens = word_tokenize(sentence)            # let NLTK do the cutting properly
    step.result(token_count=len(nltk_tokens), tokens=nltk_tokens)   # record what came out
print(nltk_tokens)                                   # show the tokens
print("count:", len(nltk_tokens))                    # how many tokens NLTK found
# Now "did" and "n't" are separate, and punctuation is its own token.
# The word "interest" is clean, with the full stop kept apart.


# ------------------------------------------------------------------------------
#  WAY 3 — THE spaCy WAY: same job, plus useful labels on each piece
# ------------------------------------------------------------------------------
print("\n3) spaCy tokenizer (with labels)")          # heading
doc = nlp(sentence)                                  # run the sentence through spaCy; we get back a Doc object
print([token.text for token in doc])                 # pull out just the text of every token and show the list
print("count:", len(doc))                            # how many tokens spaCy found

print("\n   piece-by-piece detail:")                 # heading for the detailed table
print(f"   {'TOKEN':<12} {'IS IT A WORD?':<15} {'IS IT PUNCTUATION?':<20} {'IS IT A NUMBER?'}")   # column titles
for token in doc:                                    # walk through the tokens one at a time
    print(f"   {token.text:<12} {str(token.is_alpha):<15} {str(token.is_punct):<20} {token.like_num}")   # print each token with three simple yes/no facts
# is_alpha   -> is this made only of letters?
# is_punct   -> is this a punctuation mark?
# like_num   -> does this look like a number (including "45,000" and "3.5")?


# ------------------------------------------------------------------------------
#  SENTENCE TOKENIZATION — cutting a paragraph into sentences
# ------------------------------------------------------------------------------
paragraph = (                                        # a short paragraph made of three sentences
    "The customer opened a savings account in Mumbai. "
    "She later applied for a home loan of Rs.50,00,000. "
    "The bank approved it on 12th June 2026."
)

print("\n4) SENTENCE TOKENIZATION")                  # heading
sentences = sent_tokenize(paragraph)                 # ask NLTK to find where each sentence ends
for i, s in enumerate(sentences, start=1):           # go through the sentences, numbering them from 1
    print(f"   sentence {i}: {s}")                   # print the number and the sentence
print("   total sentences:", len(sentences))         # how many sentences were found
# This is harder than "split at every full stop" — notice that "Rs.50,00,000"
# contains a dot but is NOT the end of a sentence. The tokenizer knows that.


# ==============================================================================
#  KEY TAKEAWAY
#     Tokenization = cutting text into pieces the computer can count and compare.
#     Never split on spaces in real work; use NLTK or spaCy, because punctuation,
#     contractions and numbers all need special care.
#     Every file after this one starts from tokens.
# ==============================================================================

# -> naive split keeps punctuation glued to words (wrong)
# -> NLTK and spaCy separate punctuation, numbers and contractions correctly
# -> the paragraph is correctly cut into 3 sentences, not 5
