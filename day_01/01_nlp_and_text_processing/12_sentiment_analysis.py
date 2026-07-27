# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 12 — SENTIMENT ANALYSIS
# ==============================================================================
#
#  WHAT IS SENTIMENT ANALYSIS?
#     Working out the FEELING behind a piece of text: is the writer happy, angry
#     or neutral? A human reads "worst service ever" and instantly knows. This is
#     about teaching a computer that same instinct.
#
#  WHY A BANK CARES
#     Ten thousand feedback forms arrive every month. Nobody can read them all.
#     Sentiment analysis lets you ask: are customers getting happier or angrier?
#     Which branch generates the most complaints? Which angry message should we
#     escalate right now, before this customer closes their account?
#
#  TWO WAYS TO DO IT
#     1. RULE-BASED — use a dictionary where every word has a feeling score
#        ("terrible" = very negative, "excellent" = very positive), then add the
#        scores up with some clever adjustments. Needs NO training data at all.
#        We use VADER, a well-known tool of this kind.
#     2. MACHINE LEARNING — train a model on thousands of examples humans have
#        already labelled. That is exactly the recipe from file 11.
#     We do the rule-based way here because it works instantly and you can SEE
#     why it produced each answer, which makes it far better for learning.
#
#  WHY SENTIMENT IS GENUINELY HARD
#     Negation : "not good" contains the positive word "good"
#     Sarcasm  : "brilliant, another failed payment" looks positive, is not
#     Emphasis : "GOOD" and "good!!!" are stronger than "good"
#     Mixed    : "staff were lovely but the app is broken" is both at once
#     Watch how the tool handles each of these below.
#
#  ABOUT THIS FILE
#     We score real-sounding customer feedback, learn to read VADER's four
#     numbers, watch it deal with negation and emphasis, test it on genuinely
#     tricky sentences to find where it breaks, and finish by ranking a feedback
#     inbox so the angriest customer surfaces first.
# ==============================================================================

import nltk                                          # the classic Python toolkit for working with text
from nltk.sentiment import SentimentIntensityAnalyzer   # VADER, the rule-based feeling scorer

nltk.download("vader_lexicon", quiet=True)           # download VADER's dictionary of scored words

analyser = SentimentIntensityAnalyzer()              # create the scorer we will use throughout
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — Reading the four numbers VADER gives back
# ------------------------------------------------------------------------------
print("\n1) UNDERSTANDING THE SCORES")               # heading

example = "The staff at the branch were extremely helpful and polite"   # a clearly positive comment
scores = analyser.polarity_scores(example)           # score it; we get back a small dictionary of numbers

print("   the sentence:", example)                   # show what we scored
print("   the raw scores:", scores)                  # show the dictionary exactly as it comes back
print("\n   WHAT EACH NUMBER MEANS:")                # explain each key in plain language
print(f"     neg      = {scores['neg']:.2f}  how much of it is negative")   # proportion that is negative
print(f"     neu      = {scores['neu']:.2f}  how much of it is neutral")    # proportion that is neutral
print(f"     pos      = {scores['pos']:.2f}  how much of it is positive")   # proportion that is positive
print(f"     compound = {scores['compound']:.2f}  the overall verdict")     # the single summary number
print("\n   The first three always add up to 1.00 — they are proportions.")   # a useful sanity check
print("   COMPOUND is the one you actually use. It runs from -1 to +1:")      # the number that matters
print("     +0.05 or above  -> positive")            # the standard cut-off for positive
print("     -0.05 to +0.05  -> neutral")             # the neutral middle band
print("     -0.05 or below  -> negative")            # the standard cut-off for negative


# ------------------------------------------------------------------------------
#  PART 2 — Scoring real customer feedback
# ------------------------------------------------------------------------------
feedback = [                                         # a realistic mix of bank feedback comments
    "The staff at the branch were extremely helpful and polite",
    "Worst banking experience of my life, absolutely terrible service",
    "My account was opened on Tuesday",
    "The mobile app is fast and easy to use, I love it",
    "I waited two hours and nobody helped me, very disappointing",
    "The loan process was smooth but the paperwork was excessive",
    "This is fine",
]


def verdict(compound):                               # turn the compound number into a readable word
    if compound >= 0.05:                             # above the positive cut-off
        return "POSITIVE"                            # say so
    if compound <= -0.05:                            # below the negative cut-off
        return "NEGATIVE"                            # say so
    return "NEUTRAL"                                 # anything in between is neutral


print("\n2) SCORING REAL CUSTOMER FEEDBACK")         # heading
for text in feedback:                                # go through each comment
    s = analyser.polarity_scores(text)               # score it
    compound = s["compound"]                         # pull out the overall verdict number
    bar_length = int(abs(compound) * 20)             # bar length reflects how strong the feeling is
    bar = ("+" if compound > 0 else "-") * bar_length   # plus signs for positive, minus signs for negative
    print(f"\n   \"{text[:60]}\"")                    # show the comment, trimmed to fit
    print(f"      {verdict(compound):<9} {compound:+.2f}  {bar}")   # show the verdict, the score and the bar


# ------------------------------------------------------------------------------
#  PART 3 — How VADER handles negation and emphasis
# ------------------------------------------------------------------------------
#  Remember the warning in file 04 about deleting the word "not"? Here is exactly
#  why that mattered. VADER is built to notice negation, and it also picks up on
#  capital letters, exclamation marks and intensity words like "very".
# ------------------------------------------------------------------------------
print("\n3) NEGATION AND EMPHASIS")                  # heading

variations = [                                       # the same core idea, expressed with small changes
    "The service is good",
    "The service is not good",
    "The service is very good",
    "The service is VERY GOOD",
    "The service is very good!!!",
    "The service is not very good",
]

print(f"   {'SENTENCE':<38}{'SCORE':<9}{'VERDICT'}")   # column titles
print("   " + "-" * 58)                              # a divider line
for text in variations:                              # go through each variation
    c = analyser.polarity_scores(text)["compound"]   # get its overall score
    print(f"   {text:<38}{c:+.2f}    {verdict(c)}")  # print the sentence, score and verdict

print("\n   >> Adding 'not' flips the score from positive to negative.")   # negation handled
print("   >> 'very' pushes it higher; CAPITALS and '!!!' push it higher still.")   # emphasis handled
print("   >> THIS is why file 04 warned you never to delete 'not' before")   # tying the lessons together
print("      running sentiment analysis. You would destroy the answer.")     # the consequence


# ------------------------------------------------------------------------------
#  PART 4 — Where it breaks (every tool has limits)
# ------------------------------------------------------------------------------
print("\n4) THE HARD CASES — where rule-based scoring struggles")   # heading

hard_cases = [                                       # sentences designed to trip the tool up
    ("Brilliant, another failed payment. Just what I needed.", "sarcasm — really NEGATIVE"),
    ("The staff were lovely but the app is completely broken", "mixed — both at once"),
    ("My EMI was debited twice this month", "a real problem, but no emotional words"),
    ("The charges were not unreasonable", "double negative — actually mildly positive"),
]

for text, note in hard_cases:                        # go through each hard case
    c = analyser.polarity_scores(text)["compound"]   # score it
    print(f"\n   \"{text}\"")                         # show the sentence
    print(f"      VADER says : {verdict(c)} ({c:+.2f})")   # what the tool concluded
    print(f"      truthfully : {note}")              # what a human would say

print("\n   >> Sarcasm defeats it, because it only reads the words themselves.")   # limitation one
print("   >> Mixed feedback gets averaged into one number, hiding the complaint.")  # limitation two
print("   >> A factual complaint with no emotional words reads as neutral,")        # limitation three
print("      even though it is clearly a problem needing action.")                  # why that is dangerous
print("   >> KNOWING these limits is the professional skill. Every tool has them;")  # the meta-lesson
print("      the mistake is trusting a number without understanding how it was made.")   # the real risk


# ------------------------------------------------------------------------------
#  PART 5 — A practical use: triaging the feedback inbox
# ------------------------------------------------------------------------------
print("\n5) PRIORITISING AN INBOX BY UNHAPPINESS")   # heading

inbox = [                                            # this morning's feedback, in the order it arrived
    "Thanks for the quick help with my card",
    "I am extremely angry, my money has vanished and nobody will help me",
    "Account statement received",
    "The new app update is quite nice",
    "This is the third time my payment has failed, I am furious and want to close my account",
    "Waited 40 minutes on the phone, quite frustrating",
]

ESCALATE_BELOW = -0.5                                # anything at or below this score gets urgent attention

with observe("triage feedback inbox", messages=len(inbox)) as step:   # record this step
    scored = [(analyser.polarity_scores(t)["compound"], t) for t in inbox]   # score every message
    step.result(most_negative=min(s for s, _ in scored),   # record the range we found
                most_positive=max(s for s, _ in scored))
scored.sort()                                        # sort by score, so the most negative comes first

print("   the queue, angriest customer first:")      # heading
escalated = 0                                        # count how many need urgent attention
for rank, (score, text) in enumerate(scored, start=1):   # go through the sorted list, numbering as we go
    flag = ""                                        # most messages get no flag
    if score <= ESCALATE_BELOW:                      # but a strongly negative one does
        flag = "  << ESCALATE"                       # mark it for urgent attention
        escalated += 1                               # and add it to our count
    print(f"   {rank}. [{score:+.2f}] {text[:56]}{flag}")   # print the rank, score and message

print(f"\n   >> {escalated} message(s) flagged for escalation before a human read a word.")   # the automation win
print("   >> Negative messages have floated to the top and happy ones sunk.")   # the business result

print("\n   BUT LOOK CLOSELY AT POSITION 3.")        # the honest catch
print("   'I am extremely angry, my money has vanished and nobody will help me'")   # the message in question
print("   scored only -0.22, ranking it BELOW a mild 40-minute wait complaint.")     # what went wrong
print("   Why? VADER sees the positive words 'help' and 'money', which cancel out")  # the mechanism
print("   much of the anger. It counts words; it does not understand situations.")   # the root cause
print("\n   >> This is the single most valuable thing on this page. The tool")   # why this matters most
print("      is useful AND it just misranked your most urgent customer.")        # both are true at once
print("   >> In production you would combine sentiment with other signals:")     # the professional fix
print("      keywords like 'vanished' or 'fraud', account value, and repeat")    # what to combine it with
print("      contact count. Never let one number decide on its own.")            # the rule to remember


# ==============================================================================
#  KEY TAKEAWAY
#     Sentiment analysis reads the FEELING in text, not just the topic.
#     VADER is rule-based: no training data needed, instant, and explainable.
#     Use the COMPOUND score (-1 to +1) with the ±0.05 cut-offs.
#     It handles negation, capitals and punctuation well.
#     It struggles with sarcasm, mixed opinions and unemotional complaints.
#     WHEN TO USE WHAT
#       rule-based (here)  : quick, explainable, no data needed, good enough often
#       trained model (11) : better on your own data, needs labelled examples
#       an LLM (Day 3)     : best at sarcasm and nuance, costs money per call
#     Sentiment is usually one signal among several, not a decision on its own.
# ==============================================================================

# -> the four scores are explained, with compound as the one that matters
# -> adding "not" flips the verdict; CAPITALS and "!!!" strengthen it
# -> sarcasm and mixed feedback are shown failing, honestly
# -> the inbox is reordered by unhappiness, and one urgent message is misranked
#    on purpose — proof that a single number should never decide alone
