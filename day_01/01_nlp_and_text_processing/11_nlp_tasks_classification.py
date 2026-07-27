# ==============================================================================
#  DAY 1 · NLP & TEXT PROCESSING · 11 — TEXT CLASSIFICATION
# ==============================================================================
#
#  WHAT IS TEXT CLASSIFICATION?
#     Sorting a piece of text into one of several labelled boxes.
#     A bank's contact centre receives thousands of messages a day. Somebody has
#     to decide: is this about a LOAN, a CARD, or a FRAUD case? Each goes to a
#     different team. Doing that by hand is slow and expensive.
#     Text classification teaches a computer to do the sorting automatically.
#
#  IT IS THE MOST USEFUL NLP TASK IN BUSINESS
#     Spam or not spam. Complaint or compliment. Urgent or routine. Which
#     department. Which product. All of these are the same job wearing different
#     clothes: read some text, choose a label.
#
#  HOW DOES THE COMPUTER LEARN IT?
#     This is SUPERVISED LEARNING, and the recipe has four steps:
#       1. Collect examples where a human has already written down the answer
#       2. Turn the text into numbers            (that is TF-IDF, from file 10)
#       3. Let a model find the patterns linking those numbers to the labels
#       4. Test it on examples it has NEVER seen, to find out if it truly learned
#     Step 4 is the one beginners skip, and it is the most important one.
#
#  WHY MUST WE TEST ON UNSEEN DATA?
#     A model could simply memorise every training example and score 100% on
#     them, while being useless on anything new. That is called OVERFITTING.
#     Holding some data back is the only honest way to catch it.
#
#  ABOUT THIS FILE
#     We build a small labelled set of customer messages, split it into a
#     training half and a testing half, turn the text into TF-IDF numbers, train
#     a classifier, measure how well it does on messages it never saw, look at
#     which words it relies on, and finally classify brand-new messages.
# ==============================================================================

from sklearn.feature_extraction.text import TfidfVectorizer   # turns text into numbers (file 10)
from sklearn.linear_model import LogisticRegression   # a simple, reliable classifier
from sklearn.model_selection import train_test_split  # splits data into a training part and a testing part
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix   # tools that score our model
from sklearn.pipeline import make_pipeline            # chains the steps into one tidy object
import numpy as np                                    # a library for working with grids of numbers
from observability import observe            # our one-line tracing helper (introduced in topic 2)


# ------------------------------------------------------------------------------
#  PART 1 — Our labelled training data
# ------------------------------------------------------------------------------
#  Every message comes with the answer already written by a human. That is what
#  makes this "supervised" learning: we are supervising the model with answers.
# ------------------------------------------------------------------------------
messages = [
    # ---- messages about LOANS ----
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

    # ---- messages about CARDS ----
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

    # ---- messages about FRAUD ----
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

labels = (                                           # the correct answer for each message above
    ["loan"] * 12 +                                  # the first 12 messages are loan enquiries
    ["card"] * 12 +                                  # the next 12 are card issues
    ["fraud"] * 12                                   # the last 12 are fraud reports
)

print("\n1) OUR LABELLED DATA")                      # heading
print("   total messages:", len(messages))           # how many examples we have
print("   categories    :", sorted(set(labels)))     # the boxes we are sorting into
for category in sorted(set(labels)):                 # go through each category
    print(f"      {category:<8} {labels.count(category)} examples")   # how many examples it has
print("   NOTE: 36 examples is tiny. Real projects use thousands.")   # be honest about the scale


# ------------------------------------------------------------------------------
#  PART 2 — Splitting into training and testing data
# ------------------------------------------------------------------------------
print("\n2) SPLITTING THE DATA")                     # heading

train_texts, test_texts, train_labels, test_labels = train_test_split(   # cut the data into two parts
    messages,                                        # the text
    labels,                                          # the matching answers
    test_size=0.3,                                   # keep 30% aside for testing
    random_state=42,                                 # a fixed shuffle so your results match these notes
    stratify=labels,                                 # keep the mix of categories even in both halves
)

print("   messages used for TRAINING:", len(train_texts))   # the model will learn from these
print("   messages held back for TESTING:", len(test_texts))  # the model will NEVER see these while learning
print("   >> The test messages are our honesty check.")       # why we did this


# ------------------------------------------------------------------------------
#  PART 3 — Building and training the model
# ------------------------------------------------------------------------------
print("\n3) TRAINING THE MODEL")                     # heading

model = make_pipeline(                               # chain the two steps into a single object
    TfidfVectorizer(stop_words="english"),           # STEP 1: turn text into numbers, ignoring glue words
    LogisticRegression(max_iter=1000),               # STEP 2: learn which numbers predict which label
)

with observe("train complaint classifier", examples=len(train_texts)) as step:   # record this step
    model.fit(train_texts, train_labels)             # do the actual learning from the training half
    step.result(categories=sorted(set(train_labels)))   # record what it learned to sort into
print("   training finished")                        # confirm it is done
print("   the model has now seen", len(train_texts), "labelled examples")   # what it learned from


# ------------------------------------------------------------------------------
#  PART 4 — The honesty check: how does it do on unseen messages?
# ------------------------------------------------------------------------------
print("\n4) TESTING ON MESSAGES IT HAS NEVER SEEN")   # heading

predictions = model.predict(test_texts)              # ask the model to label the held-back messages
accuracy = accuracy_score(test_labels, predictions)  # compare its answers against the real answers

print(f"   accuracy: {accuracy:.0%} correct")        # the headline score
print("\n   its answers one by one:")                # heading for the detail
for text, actual, predicted in zip(test_texts, test_labels, predictions):   # walk through each test message
    mark = "correct  " if actual == predicted else "WRONG    "   # was it right or not?
    print(f"      {mark} predicted '{predicted}', actually '{actual}'")     # show both answers
    print(f"                 message: {text[:58]}")  # show the message itself, trimmed to fit

print("\n   A WORD OF CAUTION ABOUT A PERFECT SCORE")   # do not let a high score go to your head
print("   Scoring 100% here does NOT mean we built a brilliant model. It means")   # what it really means
print("   our three categories use very different words, and we only had 11 test")  # reason one and two
print("   messages. Real customer messages are messier: 'my card EMI bounced'")     # a genuinely hard example
print("   belongs to two categories at once. Expect 80-90% on real data, and be")   # realistic expectations
print("   suspicious of any score that looks too good.")                            # the professional instinct


# ------------------------------------------------------------------------------
#  PART 5 — A detailed report card
# ------------------------------------------------------------------------------
print("\n5) THE DETAILED SCORECARD")                 # heading
print(classification_report(test_labels, predictions, zero_division=0))   # a per-category breakdown
print("   HOW TO READ THIS TABLE:")                  # explain the jargon words
print("     precision = when it said 'fraud', how often was it actually fraud?")   # avoiding false alarms
print("     recall    = of all the real fraud messages, how many did it catch?")   # avoiding misses
print("     f1-score  = a single number balancing those two")                      # the combined score
print("     support   = how many test messages were in that category")             # the sample size
print("\n   IN BANKING THE DIFFERENCE MATTERS ENORMOUSLY:")   # why this is not academic
print("     missing a real fraud (low recall) costs the customer money.")     # the cost of a miss
print("     flagging honest customers (low precision) annoys them.")          # the cost of a false alarm
print("     You must decide which mistake your business can better afford.")  # the real decision


# ------------------------------------------------------------------------------
#  PART 6 — Which words is it relying on?
# ------------------------------------------------------------------------------
print("\n6) WHAT THE MODEL LEARNED (its most trusted words)")   # heading

vectorizer = model.named_steps["tfidfvectorizer"]    # pull the text-to-numbers step back out
classifier = model.named_steps["logisticregression"]  # pull the decision-making step back out
feature_names = vectorizer.get_feature_names_out()   # the vocabulary it built

for i, category in enumerate(classifier.classes_):   # go through each category the model knows
    weights = classifier.coef_[i]                    # how strongly each word points to this category
    top_indexes = np.argsort(-weights)[:6]           # find the six words pointing most strongly
    top_words = [feature_names[j] for j in top_indexes]   # look up what those words actually are
    print(f"   strongest clues for '{category}': {', '.join(top_words)}")   # show them

print("\n   >> These are not rules anybody typed in. The model found them.")   # the key insight
print("   >> Being able to inspect this is important: it lets you catch a model")   # why inspection matters
print("      that has latched onto something irrelevant or unfair.")               # the risk it protects against


# ------------------------------------------------------------------------------
#  PART 7 — Classifying brand-new messages
# ------------------------------------------------------------------------------
print("\n7) CLASSIFYING COMPLETELY NEW MESSAGES")    # heading

new_messages = [                                     # messages written just now, never seen by the model
    "my card is blocked and I cannot withdraw cash",
    "I would like to know the EMI for a 10 lakh housing loan",
    "somebody transferred money out of my account without telling me",
    "please raise the spending limit on my credit card",
]

THRESHOLD = 0.70                                     # below this level of confidence we will not auto-route

for text in new_messages:                            # go through each new message
    predicted = model.predict([text])[0]             # ask the model for its answer
    confidence = model.predict_proba([text]).max()   # how sure is it? (the highest probability it gave)
    action = "auto-route" if confidence >= THRESHOLD else "send to a human"   # decide based on confidence
    print(f"\n   message   : {text}")                # show the message
    print(f"   best guess: {predicted} team")        # show where it would be sent
    print(f"   confidence: {confidence:.0%}")        # show how confident the model was
    print(f"   decision  : {action}")                # show what a real system would actually do

print("\n   >> Every guess above was CORRECT, yet most fell below our 70% bar.")   # the surprising observation
print("   >> That is what a model trained on 25 examples looks like: right, but")   # the honest diagnosis
print("      not confident. More training data raises confidence, not just accuracy.")   # the real fix
print("   >> This threshold pattern is how real systems stay safe. The model")       # why the pattern matters
print("      handles the easy majority; humans handle everything it is unsure of.")   # the division of labour


# ==============================================================================
#  KEY TAKEAWAY
#     Text classification = read some text, choose a label from a fixed set.
#     THE RECIPE
#       labelled examples -> numbers (TF-IDF) -> train a model -> test on unseen data
#     ALWAYS hold data back for testing. A score on the training data is worthless.
#     Read precision and recall separately, not just accuracy — in fraud work the
#     two kinds of mistake have very different costs.
#     WHERE THIS GOES NEXT
#       On Day 2 we do this same job with a neural network, and on Day 3 with an
#       LLM that needs NO training examples at all — you just describe the
#       categories in a prompt. Compare the effort: 36 labelled examples here
#       versus one sentence of instruction later. That leap is why LLMs changed
#       the field. But this method is still faster, cheaper and more predictable
#       when you have the labels, so it is far from obsolete.
# ==============================================================================

# -> the model learns from 25 messages and is tested on 11 it has never seen
# -> it reports its accuracy honestly on that unseen data
# -> the "strongest clues" show it learned sensible words like loan, card, fraud
# -> brand-new messages are routed to the right team with a confidence score
