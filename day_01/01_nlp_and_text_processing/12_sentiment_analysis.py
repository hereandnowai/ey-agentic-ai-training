# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 12 — SENTIMENT ANALYSIS
# ============================================================================
#
#  WHAT IS IT?
#     Deciding whether text is positive, negative or neutral, and how
#     strongly. We use VADER, which is RULE-BASED: a dictionary of words with
#     scores attached, plus rules for "not", "very" and CAPITALS. No training,
#     no labels, no model to fit.
#
#  WHY DOES A BANK CARE?
#     Ten thousand pieces of feedback arrive a week. You cannot read them all,
#     but you can put the angriest customer at the top of the queue before any
#     human opens the inbox.
#
#  THE MOST IMPORTANT PART OF THIS FILE
#     Part 5. The tool works AND it misranks the most urgent customer in the
#     inbox. Both are true at once, and holding both is the professional skill.
#
#  ABOUT THIS FILE
#     What the scores mean, real feedback, negation and emphasis, the hard
#     cases it gets wrong, and triaging an inbox — including the misranking.
# ============================================================================

import nltk                               # the classic toolkit for text
from nltk.sentiment import SentimentIntensityAnalyzer   # VADER

nltk.download("vader_lexicon", quiet=True)   # VADER's scored-word dictionary
vader = SentimentIntensityAnalyzer()   # create the scorer we will use all through this file


def verdict(compound):   # a small helper that turns a score into a readable word
    #  the standard cut-offs: above +0.05 positive, below -0.05 negative
    return ("POSITIVE" if compound >= 0.05   # above +0.05 is positive, below -0.05 is negative, anything else neutral
            else "NEGATIVE" if compound <= -0.05 else "NEUTRAL")


# ----------------------------------------------------------------------------
#  PART 1 — What the scores actually mean
# ----------------------------------------------------------------------------
EXAMPLE = "The staff at the branch were extremely helpful and polite"   # one clearly positive comment, to explain what the numbers mean

print("\n1) THE SCORES")   # a heading for this first part
print("   sentence:", EXAMPLE)   # show the sentence we are about to score
print("   raw:", vader.polarity_scores(EXAMPLE))   # show every number the scorer hands back

#  neg / neu / pos are proportions and always add up to 1.00.
#  COMPOUND is the one you actually use. It runs from -1 to +1:
#     +0.05 or above -> positive
#     -0.05 to +0.05 -> neutral
#     -0.05 or below -> negative


# ----------------------------------------------------------------------------
#  PART 2 — Real customer feedback
# ----------------------------------------------------------------------------
FEEDBACK = [   # six pieces of real-looking customer feedback, listed below
    "The staff at the branch were extremely helpful and polite",
    "Worst banking experience of my life, absolutely terrible service",
    "My account was opened on Tuesday",
    "The mobile app is fast and easy to use, I love it",
    "I waited two hours and nobody helped me, very disappointing",
    "The loan process was smooth but the paperwork was excessive",
]

print("\n2) SCORING REAL FEEDBACK")   # a heading for the scoring part
for text in FEEDBACK:   # take each piece of feedback in turn
    c = vader.polarity_scores(text)["compound"]   # pull out the single overall score, which runs from -1 to +1
    print(f"   {verdict(c):<9}{c:+.2f}  {('+' if c > 0 else '-') * int(abs(c) * 20)}")   # print the verdict, the score, and a bar whose length shows the strength
    print(f"      \"{text[:60]}\"")   # print the comment itself, trimmed so the line stays tidy


# ----------------------------------------------------------------------------
#  PART 3 — Negation and emphasis
# ----------------------------------------------------------------------------
print("\n3) NEGATION AND EMPHASIS")   # a heading for the negation and emphasis test
print(f"   {'SENTENCE':<34}{'SCORE':<9}VERDICT")   # column headings for the table below
for text in ["The service is good", "The service is not good",   # the same sentence written six slightly different ways
             "The service is very good", "The service is VERY GOOD",
             "The service is very good!!!", "The service is not very good"]:
    c = vader.polarity_scores(text)["compound"]   # score this version of the sentence
    print(f"   {text:<34}{c:+.2f}    {verdict(c)}")   # print the sentence, its score, and the verdict

#  Adding "not" flips the score from positive to negative. "very" pushes it
#  higher; CAPITALS and "!!!" push it higher still.
#  THIS is why file 04 warned you never to delete "not" before running
#  sentiment analysis — you would destroy the answer you were looking for.


# ----------------------------------------------------------------------------
#  PART 4 — The hard cases
# ----------------------------------------------------------------------------
HARD = [   # four sentences chosen to trip the scorer up, with the honest answer
    ("Brilliant, another failed payment. Just what I needed.",
     "sarcasm — really NEGATIVE"),
    ("The staff were lovely but the app is completely broken",
     "mixed — both at once"),
    ("My EMI was debited twice this month",
     "a real problem, but no emotional words"),
    ("The charges were not unreasonable",
     "double negative — actually mildly positive"),
]

print("\n4) WHERE IT STRUGGLES")   # a heading for the hard cases
for text, truth in HARD:   # take each tricky sentence and the truth about it
    c = vader.polarity_scores(text)["compound"]   # score it
    print(f"   \"{text[:54]}\"")   # print the sentence, trimmed so the line stays tidy
    print(f"      VADER: {verdict(c)} ({c:+.2f})   truth: {truth}")   # print what the tool concluded next to what a human would say

#  Sarcasm defeats it, because it only reads the words themselves. Mixed
#  feedback averages into one number that hides the complaint. A factual
#  problem with no emotional words reads as neutral, though it needs action.
#  KNOWING these limits is the professional skill. Every tool has them; the
#  mistake is trusting a number without understanding how it was made.


# ----------------------------------------------------------------------------
#  PART 5 — Triaging the inbox, and the misranking
# ----------------------------------------------------------------------------
INBOX = [   # six messages that arrived this morning, in the order they came in
    "Thanks for the quick help with my card",
    "I am extremely angry, my money has vanished and nobody will help me",
    "Account statement received",
    "The new app update is quite nice",
    "This is the third time my payment has failed, I am furious",
    "Waited 40 minutes on the phone, quite frustrating",
]
ESCALATE_BELOW = -0.5                     # at or below this, flag it urgently

print("\n5) THE QUEUE, ANGRIEST FIRST")   # a heading for the sorted queue
ranked = sorted((vader.polarity_scores(t)["compound"], t) for t in INBOX)   # score every message, then sort so the most negative comes first
for rank, (score, text) in enumerate(ranked, 1):   # go through the sorted list, numbering as we go
    flag = "  << ESCALATE" if score <= ESCALATE_BELOW else ""   # flag anything strongly negative for urgent attention
    print(f"   {rank}. [{score:+.2f}] {text[:50]}{flag}")   # print the position, the score, the message, and any flag

#  Negative messages floated to the top and happy ones sank, with no human
#  reading a word. That is a real win.
#
#  BUT LOOK AT POSITION 3. "I am extremely angry, my money has vanished and
#  nobody will help me" scores only -0.22, ranking BELOW a mild 40-minute wait
#  complaint. Why? VADER sees the positive words "help" and "money", which
#  cancel out much of the anger. It counts words; it does not understand
#  situations.
#
#  This is the single most valuable thing on this page: the tool is useful AND
#  it just misranked your most urgent customer. In production you would
#  combine sentiment with other signals — keywords like "vanished" or "fraud",
#  account value, repeat-contact count. Never let one number decide alone.


# ============================================================================
#  KEY TAKEAWAY
#     VADER needs no training and handles negation and emphasis well, which
#     makes it a genuinely useful first filter.
#     It cannot handle sarcasm, mixed feedback, or a calm factual complaint —
#     and it ranked the customer whose money vanished third.
#     Use it to PRIORITISE a queue, never to decide anything on its own.
# ============================================================================

# -> compound runs -1 to +1 and is the only number you need
# -> "not" flips the score, so never strip stop words before this step
# -> sarcasm reads as positive; a factual complaint reads as neutral
# -> the furious customer ranked third, below a 40-minute wait complaint
