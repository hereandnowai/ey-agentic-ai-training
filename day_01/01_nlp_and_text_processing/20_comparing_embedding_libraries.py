# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 20 — THREE LIBRARIES, ONE WORD
# ============================================================================
#
#  THE QUESTION THIS FILE ANSWERS
#     NLTK, spaCy, HuggingFace. Three libraries everyone name-drops. What is
#     actually different about them? We settle it with ONE word: "bank".
#
#  WHY "BANK"?
#     Because it means two completely unrelated things — the edge of a river,
#     and the place holding your money — and a machine that cannot tell them
#     apart will happily file a fishing photo under mortgage complaints.
#
#  THE LADDER (this is the whole file)
#     1. NLTK        humans wrote the meanings down by hand
#     2. spaCy       learned from data, but ONE meaning per word
#     3. HuggingFace learned from data, and a FRESH meaning every sentence
#     Each rung fixes what the one below it got wrong. Watch it happen.
#
#  WHY DOES A BANK CARE?
#     "My account was frozen" and "the pipes were frozen" arrive in the same
#     inbox. Rung 2 files them together. Rung 3 does not.
#
#  NOTE — first run downloads about 440 MB of model. It is cached after that.
# ============================================================================

import warnings                             # to hide noise we have not taught
import numpy as np                          # for working with lists of numbers
import nltk                                 # the classic toolkit for text
import spacy                                # the industrial NLP library
import torch                                # the engine HuggingFace runs on
from nltk.corpus import wordnet             # a dictionary humans wrote by hand
from transformers import AutoModel, AutoTokenizer, utils

warnings.filterwarnings("ignore")           # keep the classroom output clean
utils.logging.set_verbosity_error()         # ...and stop the download chatter
utils.logging.disable_progress_bar()
nltk.download("wordnet", quiet=True)        # the hand-written dictionary

#  The same word, in two sentences, meaning two completely different things.
RIVER = "I sat on the grassy bank of the river and watched the fish swim."
LOAN = "The bank approved my housing loan this morning."
OVERDRAFT = "The bank rejected my overdraft request yesterday."


def closeness(one, two):
    """How alike are two lists of numbers? 1.0 is identical, 0.0 unrelated."""
    return one @ two / (np.linalg.norm(one) * np.linalg.norm(two))


# ----------------------------------------------------------------------------
#  RUNG 1 — NLTK: a human wrote every meaning down
# ----------------------------------------------------------------------------
senses = wordnet.synsets("bank", pos="n")   # every noun meaning of "bank"

print(f"\n1) NLTK — {len(senses)} separate meanings, all typed in by hand")
for sense in senses[:3]:
    print(f"   {sense.name():<38} {sense.definition()[:34]}")

#  It is perfect. It knows the river and the money are different things,
#  because a linguist sat down and wrote that out.
#  THE CATCH: a PERSON had to write it. Nobody has written one for "EMI", or
#  "NEFT", or your bank's internal product codes — and nobody ever will.
#  NLTK gives you no vectors at all. That is why file 09 reached for gensim.


# ----------------------------------------------------------------------------
#  RUNG 2 — spaCy: learned from data, but one meaning per word
# ----------------------------------------------------------------------------
nlp = spacy.load("en_core_web_md")          # the medium model — it HAS vectors

#  Pull out the numbers spaCy holds for the word "bank" in each sentence.
river_vec = [w.vector for w in nlp(RIVER) if w.text == "bank"][0]
loan_vec = [w.vector for w in nlp(LOAN) if w.text == "bank"][0]

print(f"\n2) spaCy — {len(river_vec)} numbers per word, learned automatically")
print(f"   river-bank vs loan-bank : {closeness(river_vec, loan_vec):.4f}")
print(f"   are they the same list? : {np.array_equal(river_vec, loan_vec)}")

#  1.0000, and byte-for-byte IDENTICAL. Not similar — the SAME numbers.
#  spaCy looked the word up in a fixed table and got one answer, exactly as
#  Word2Vec did in file 09. The sentence around it was never even read.
#  Nobody wrote this table by hand, which fixes rung 1. But every meaning of
#  "bank" has been averaged into a single blurred point.


# ----------------------------------------------------------------------------
#  RUNG 3 — HuggingFace: a fresh meaning every single time
# ----------------------------------------------------------------------------
NAME = "bert-base-uncased"                  # the model that started all this
tokeniser = AutoTokenizer.from_pretrained(NAME)
model = AutoModel.from_pretrained(NAME)


def bank_in(sentence):
    """Read the whole sentence, then hand back the numbers for 'bank'."""
    pieces = tokeniser(sentence, return_tensors="pt")
    with torch.no_grad():                   # we are only reading, not training
        rows = model(**pieces).last_hidden_state[0]
    names = tokeniser.convert_ids_to_tokens(pieces["input_ids"][0])
    return rows[names.index("bank")].numpy()


river_hf = bank_in(RIVER)                   # "bank" as the model read it there
loan_hf = bank_in(LOAN)                     # ...and again, in a money sentence
over_hf = bank_in(OVERDRAFT)                # ...and a second money sentence

print(f"\n3) HuggingFace — {len(loan_hf)} numbers, rebuilt per sentence")
print(f"   river-bank vs loan-bank : {closeness(river_hf, loan_hf):.4f}")
print(f"   loan-bank vs overdraft  : {closeness(loan_hf, over_hf):.4f}")

#  READ THOSE TWO NUMBERS TOGETHER. Same word, all three times.
#  Different meaning -> far apart. Same meaning -> nearly on top of each other.
#  It worked that out from the OTHER words in the sentence: "river" and "fish"
#  pull it one way, "loan" and "overdraft" pull it the other.
#  That pulling has a name. It is called ATTENTION, and it is all of Day 2.


# ============================================================================
#  KEY TAKEAWAY
#     NLTK        a hand-written dictionary. Precise, and it stops at whatever
#                 a human bothered to type. No vectors at all.
#     spaCy       vectors learned from data, but ONE fixed vector per word, so
#                 river-bank and loan-bank are literally the same numbers.
#     HuggingFace vectors built fresh from the surrounding sentence, so the
#                 same word comes out differently when it means differently.
#     This is the ladder the whole course climbs. Rung 3 is why LLMs exist.
# ============================================================================

# -> NLTK knows 10 meanings of "bank" because a person typed all 10
# -> spaCy gives river-bank and loan-bank the IDENTICAL 300 numbers
# -> BERT scores them ~0.40 alike, but two money-banks ~0.90 alike
# -> the sentence around a word is the thing rungs 1 and 2 both ignore
