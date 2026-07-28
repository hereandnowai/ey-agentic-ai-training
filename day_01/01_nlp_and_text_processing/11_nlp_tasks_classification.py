# ============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 11 — TEXT CLASSIFICATION
# ============================================================================
#
#  WHAT IS IT?
#     Sorting text into boxes. Here: is this message about a LOAN, a CARD, or
#     FRAUD? Show a model enough labelled examples and it works out the rules
#     itself — which is why this is called "supervised" learning.
#
#  WHY DOES A BANK CARE?
#     Ten thousand messages arrive a day. Routing them by hand is slow and
#     inconsistent. Route them automatically and the fraud reports reach the
#     fraud team in seconds instead of hours.
#
#  THE PART THAT MATTERS MOST
#     A model that is right is not the same as a model that is CONFIDENT.
#     You will see it get every answer correct and still be unsure — which is
#     exactly when a human should look. That threshold pattern is how these
#     systems stay safe in production.
#
#  ABOUT THIS FILE
#     Labelled data, a train/test split, training, the honesty check, the
#     scorecard, the words it learned to trust, and new messages with a
#     confidence threshold.
# ============================================================================

import numpy as np                        # for working with grids of numbers
from sklearn.feature_extraction.text import TfidfVectorizer   # from file 10
from sklearn.linear_model import LogisticRegression   # the classifier
from sklearn.metrics import accuracy_score, classification_report   # tools that score how well the model did
from sklearn.model_selection import train_test_split  # splits the data
from sklearn.pipeline import make_pipeline   # chains the steps into one object

MESSAGES = [   # thirty-six labelled customer messages, listed below
    "I want to apply for a home loan",
    "what is the interest rate on a personal loan",
    "my loan application is still pending approval",
    "how many years can I take to repay the loan",
    "the EMI amount was debited twice this month",
    "I need a top up on my existing housing loan",
    "please share my loan repayment schedule",
    "my loan was rejected and I want to know why",
    "can I foreclose my car loan early",
    "the loan officer has not contacted me yet",
    "what documents are needed for a business loan",
    "my EMI payment failed due to insufficient balance",

    "my debit card is not working at the ATM",
    "I want to increase my credit card limit",
    "please block my card immediately",
    "my new card has not been delivered yet",
    "the card payment was declined at the store",
    "how do I reset my card PIN",
    "I want to apply for a new credit card",
    "my card expired last month and needs renewal",
    "the annual fee on my card is too high",
    "I am unable to use my card for online purchases",
    "please activate my newly received debit card",
    "my card was swallowed by the ATM machine",

    "someone made an unauthorised transaction on my account",
    "I received a suspicious call asking for my OTP",
    "there are unknown charges on my statement",
    "my account was accessed from a different city",
    "I think my account has been hacked",
    "a scammer tricked me into sharing my password",
    "money was withdrawn without my permission",
    "I got a phishing email pretending to be the bank",
    "there is a fraudulent transfer from my account",
    "an unknown person used my identity to open an account",
    "I want to report a stolen card being misused",
    "my savings were emptied by an unauthorised transfer",
]
LABELS = ["loan"] * 12 + ["card"] * 12 + ["fraud"] * 12   # the correct team for each message, in the same order as the list above


# ----------------------------------------------------------------------------
#  PART 1 — Split, then train
# ----------------------------------------------------------------------------
#  The test messages are the honesty check: the model never sees them while
#  learning, so its score on them is the only score that means anything.
x_train, x_test, y_train, y_test = train_test_split(   # split the data into a learning half and a testing half
    MESSAGES, LABELS, test_size=0.3, random_state=42, stratify=LABELS)

model = make_pipeline(                    # two steps chained into one object
    TfidfVectorizer(stop_words="english"),   # STEP 1: text -> numbers (file 10)
    LogisticRegression(max_iter=1000),    # STEP 2: numbers -> a label
)
model.fit(x_train, y_train)               # the actual learning

print("\n1) DATA AND TRAINING")   # a heading for the data and training part
print(f"   {len(MESSAGES)} messages, {len(set(LABELS))} categories")   # show how many messages and how many teams we have
print(f"   {len(x_train)} for training, {len(x_test)} held back for testing")   # show how the messages were split between learning and testing
print("   NOTE: 36 examples is tiny. Real projects use thousands.")   # an honest warning about how small this dataset really is


# ----------------------------------------------------------------------------
#  PART 2 — The honesty check
# ----------------------------------------------------------------------------
predictions = model.predict(x_test)   # ask the trained model to label the messages it has never seen
print(f"\n2) ON MESSAGES IT HAS NEVER SEEN")   # a heading for the honest test
print(f"   accuracy: {accuracy_score(y_test, predictions):.0%}")   # how often it got the answer right on those unseen messages
print(classification_report(y_test, predictions))   # a fuller report, broken down team by team

#  A WORD OF CAUTION ABOUT A PERFECT SCORE. Scoring 100% does NOT mean we
#  built a brilliant model. It means our three categories use very different
#  words and we only had 11 test messages. Real messages are messier — "my
#  card EMI bounced" belongs to two categories at once. Expect 80-90% on real
#  data, and be suspicious of any score that looks too good.
#
#  HOW TO READ THE TABLE
#    precision = when it said "fraud", how often was it really fraud?
#    recall    = of all the real fraud messages, how many did it catch?
#    f1-score  = one number balancing the two
#  IN BANKING THE DIFFERENCE MATTERS: missing a real fraud costs a customer
#  money; flagging an honest one annoys them. You must decide which mistake
#  your business can better afford — one number cannot hold both.


# ----------------------------------------------------------------------------
#  PART 3 — Which words did it learn to trust?
# ----------------------------------------------------------------------------
vec = model.named_steps["tfidfvectorizer"]   # pull the text-to-numbers step back out of the trained pipeline
clf = model.named_steps["logisticregression"]   # pull the decision-making step back out too
names = vec.get_feature_names_out()   # ask which words became the columns

print("3) WHAT IT LEARNED")   # a heading for the words the model learned to trust
for i, category in enumerate(clf.classes_):   # go through each team the model knows about
    top = [names[j] for j in np.argsort(-clf.coef_[i])[:6]]   # find the six words that point most strongly to this team
    print(f"   clues for '{category}': {', '.join(top)}")   # print the team and its six strongest clue words

#  Nobody typed these rules in. The model found them from the examples, which
#  means that when the language in your inbox drifts you RETRAIN rather than
#  rewrite. Being able to inspect this list also lets you catch a model that
#  has latched onto something irrelevant or unfair.


# ----------------------------------------------------------------------------
#  PART 4 — New messages, and the confidence threshold
# ----------------------------------------------------------------------------
NEW = ["my card is blocked and I cannot withdraw cash",   # four brand-new messages the model has never seen, written below
       "I would like to know the EMI for a 10 lakh housing loan",
       "somebody transferred money out of my account without telling me",
       "please raise the spending limit on my credit card"]
THRESHOLD = 0.70                          # below this, ask a human

print("\n4) BRAND NEW MESSAGES")   # a heading for the new-message test
for text in NEW:   # take each new message in turn
    probabilities = model.predict_proba([text])[0]   # ask the model for its confidence in every team
    best = probabilities.argmax()   # find which team scored highest
    confidence = probabilities[best]   # how confident it is in that answer
    decision = "auto-route" if confidence >= THRESHOLD else "send to a human"   # decide automatically only if it is confident enough
    print(f"   {text[:52]:<54}")   # print the message, trimmed so the line stays tidy
    print(f"      {clf.classes_[best]:<6} {confidence:>6.1%}  {decision}")   # print the team, the confidence, and what we decided to do

#  Every guess above is CORRECT, yet every one falls below the 70% bar — the
#  first only just, which is why we print a decimal place. That is what
#  a model trained on 25 examples looks like: right, but not confident. More
#  training data raises confidence, not just accuracy.
#  This threshold pattern is how real systems stay safe — the model handles the
#  easy majority, humans handle everything it is unsure of.


# ============================================================================
#  KEY TAKEAWAY
#     Classification learns CLUES from labelled examples instead of rules you
#     write. Accuracy alone is a weak measure: read precision and recall
#     separately, and route low-confidence cases to a person.
#     WHERE IT RETURNS: Day 8, as the routing step inside an agent.
# ============================================================================

# -> 100% accuracy on 11 test messages means the task was easy, not the model
# -> the clue words are learned, not written, and you can inspect them
# -> every new message was classified correctly, yet every one scored under 70%
# -> confidence, not accuracy, is what decides whether a human should look
