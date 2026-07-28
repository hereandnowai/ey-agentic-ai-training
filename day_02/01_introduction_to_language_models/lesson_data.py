# ============================================================================
#  DAY 2 · SHARED LESSON DATA
# ============================================================================
#
#  WHAT THIS FILE IS
#     Every dataset, sample and reference table used by the Day 2 lessons,
#     kept in one place so the lesson files stay short enough to walk through
#     in a classroom.
#
#  WHY IT EXISTS
#     A realistic dataset is long, and typing it out on screen teaches nothing.
#     The lessons import from here instead:
#
#         from lesson_data import COMPLAINTS
#
#     Python automatically puts a script's own folder on the import path, so
#     that line works no matter which directory you run the lesson from. No
#     file paths, no CSV parsing, no setup step.
#
#  YOU ARE MEANT TO OPEN THIS FILE
#     Not during the lecture — but do read it afterwards. Everything here is
#     ordinary Python, and the complaint messages in particular are worth
#     skimming to see how varied real customer language is.
#
#  THE DATA IS SYNTHETIC
#     Written to look like Indian retail banking traffic. No real customer
#     ever wrote any of it, so it can be shared and edited freely.
# ============================================================================

import numpy as np   # a library for working with grids and lists of numbers


# ----------------------------------------------------------------------------
#  CUSTOMER COMPLAINTS — used by files 02 and 12
# ----------------------------------------------------------------------------
#  150 messages across three teams. Deliberately varied: some name the product
#  outright, some never do; some are polite, some are furious; some use Indian
#  banking terms (EMI, lakh, NEFT, KYC) that a general model may not know.
#
#  Day 1 file 11 used only 36 of these and honestly warned that 36 is tiny.
#  With 150 the same model behaves much more like a real one, which is why
#  file 02's accuracy is believable rather than a suspicious 100%.
# ----------------------------------------------------------------------------
LOAN_MESSAGES = [   # fifty messages about loans, written out below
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
    "how do I change the EMI date to the tenth",
    "I would like a provisional interest certificate",
    "is there a prepayment penalty on my mortgage",
    "my sanction letter has the wrong tenure written",
    "can I switch from floating to fixed interest",
    "the disbursement has not reached the builder",
    "I need a loan against my fixed deposit",
    "what is the processing fee for a personal loan",
    "my co applicant details are missing from the form",
    "please increase my sanctioned loan amount",
    "the property valuation report is delayed",
    "how much can I borrow on a fifty lakh property",
    "my education loan moratorium is ending soon",
    "the EMI bounced because of a bank holiday",
    "I want to transfer my loan to another bank",
    "my repayment history statement is incorrect",
    "what happens if I miss two EMI payments",
    "the gold loan interest seems higher than quoted",
    "can I get a loan without an income tax return",
    "my loan closure certificate has not arrived",
    "the agent promised a lower rate than sanctioned",
    "I need to add a guarantor to my application",
    "how long does approval usually take",
    "my overdraft limit was reduced without notice",
    "please explain the amortisation schedule to me",
    "the insurance premium was bundled without asking",
    "I want to pay a lump sum against the principal",
    "my two wheeler loan NOC is still pending",
    "the branch says my CIBIL score is too low",
    "can I apply jointly with my spouse",
    "my working capital limit needs renewal",
    "the tenure shown in the app is wrong",
    "what is the current MCLR for home loans",
    "I was charged a late fee despite paying on time",
    "my loan account number is not recognised online",
    "please stop the auto debit for my EMI",
    "the top up was approved but not credited",
    "I need a balance transfer quote from you",
]

CARD_MESSAGES = [   # fifty messages about cards, written out below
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
    "the contactless payment is not working",
    "I want to convert this purchase into EMI",
    "my reward points have not been credited",
    "the card statement shows a duplicate charge",
    "please enable international usage on my card",
    "I lost my wallet and need a replacement card",
    "the credit limit shown in the app is wrong",
    "why was my card declined for a fuel purchase",
    "I want to close my credit card account",
    "the add on card for my spouse has not arrived",
    "my card is showing as temporarily blocked",
    "please waive the joining fee on the new card",
    "the cashback offer was not applied",
    "my card tap and pay stopped working suddenly",
    "how do I set a monthly spending limit",
    "the minimum amount due looks incorrect",
    "I want to upgrade to a premium card",
    "my card was retained at a merchant terminal",
    "the OTP for card transactions is not arriving",
    "please update the billing address on my card",
    "the interest on my outstanding balance is high",
    "I want a virtual card for online shopping",
    "my card was charged in the wrong currency",
    "the lounge access benefit is not showing",
    "I need a duplicate card statement for March",
    "please switch off my card for online use",
    "the card delivery agent never contacted me",
    "my EMI conversion request was not processed",
    "the late payment charge should be reversed",
    "I want to link my card to the mobile wallet",
    "the fuel surcharge waiver was not applied",
    "my card PIN is blocked after wrong attempts",
    "please change the card billing cycle date",
    "the merchant charged me twice on the card",
    "my supplementary card limit is too low",
    "I want to redeem points for a flight booking",
    "the card was not accepted for a NEFT payment",
    "please confirm my card has been permanently closed",
]

FRAUD_MESSAGES = [   # fifty messages about fraud, written out below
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
    "somebody is using my KYC documents illegally",
    "I received a fake message about account closure",
    "there was a withdrawal while my card was with me",
    "a caller claimed to be from the fraud department",
    "my UPI id was used without my knowledge",
    "I clicked a link and money left my account",
    "there are transactions from a country I never visited",
    "someone changed my registered mobile number",
    "my net banking password was reset by someone else",
    "I was asked to install a screen sharing app",
    "an agent asked for my card CVV over the phone",
    "there is a standing instruction I never created",
    "my cheque book was intercepted in the post",
    "a fake website took my login details",
    "I see a beneficiary I did not add",
    "someone applied for a loan using my PAN",
    "my account shows a NEFT I never authorised",
    "a stranger has drained my fixed deposit",
    "I received an OTP for a purchase I did not make",
    "there is a recurring charge I never signed up for",
    "my email was changed without my authorisation",
    "somebody is impersonating me at the branch",
    "the ATM appeared to have a skimming device",
    "I was told my account is frozen unless I pay",
    "there is a dispute I need to raise urgently",
    "my salary account received an unknown credit",
    "someone is misusing my old cancelled cheque",
    "I got a call about a lottery asking for a fee",
    "my mobile banking shows a device I do not own",
    "an unauthorised mandate was set on my account",
    "the money vanished right after I answered a call",
    "I need to report a case of identity theft",
    "there are small test transactions I did not make",
    "my card details appeared on a website",
    "somebody withdrew cash using a cloned card",
    "I was sent a QR code and lost money scanning it",
    "an insider may have leaked my account details",
    "please freeze my account, I suspect fraud",
]

#  (message, label) pairs, ready to unpack. Files 02 and 12 use this directly.
COMPLAINTS = ([(m, "loan") for m in LOAN_MESSAGES]   # tag every message with the team it belongs to, then join the three lists
              + [(m, "card") for m in CARD_MESSAGES]
              + [(m, "fraud") for m in FRAUD_MESSAGES])

#  A handful the model has never seen, for testing at the end of a lesson.
UNSEEN_MESSAGES = [   # six extra messages the models never train on, kept back for testing
    "my mastercard will not work at the till",
    "seeking finance to purchase a property",
    "a stranger has emptied my savings account",
    "what would my monthly instalment be",
    "i received a scam message pretending to be you",
    "cannot withdraw cash from the machine",
]


# ----------------------------------------------------------------------------
#  ACCOUNT TRANSACTION SEQUENCES — used by files 03 and 04
# ----------------------------------------------------------------------------
def make_overdraft_data(n_accounts=3000, n_transactions=6, seed=42):   # a helper that invents accounts and marks which ones went overdrawn
    """Simulate accounts and label the ones that ever went overdrawn.

    Returns (sequences, labels) where sequences is n_accounts x n_transactions
    of rupee amounts (negative = withdrawal) and labels is 1 if the running
    balance EVER dipped below zero.

    This is a SEQUENCE problem on purpose: the same six amounts in a different
    ORDER can give a different answer, so a model that ignores order cannot
    do better than guessing. That is the whole point of files 03 and 04.
    """
    rng = np.random.default_rng(seed)   # a random number source, fixed so the same accounts appear every run
    amounts = [-300, -200, -100, 100, 200, 300]   # the six possible transaction amounts; negative means money going out
    sequences = rng.choice(amounts, size=(n_accounts, n_transactions))   # pick amounts at random to fill one row per account
    labels = (np.cumsum(sequences, axis=1).min(axis=1) < 0).astype(int)   # add each row up as you go, and mark 1 if it ever dipped below zero
    return sequences, labels   # hand back the transactions and their answers


# ----------------------------------------------------------------------------
#  THE RUNNING ATTENTION EXAMPLE — used by files 07 and 08
# ----------------------------------------------------------------------------
ATTENTION_WORDS = ["the", "bank", "approved", "the", "loan"]   # the five-word sentence files 07 and 08 both work on

#  Two sentences where the word "bank" means completely different things.
#  A fixed embedding (Day 1 file 08) must give both the same vector; attention
#  is what lets the model tell them apart.
BANK_SENTENCES = [   # two sentences where the word 'bank' means completely different things
    "the bank approved the loan",
    "we sat on the river bank",
]


# ----------------------------------------------------------------------------
#  TOKENIZER SAMPLES — used by file 10
# ----------------------------------------------------------------------------
TOKENIZER_SAMPLES = {   # the same kind of text in five styles and languages
    "plain English": "The bank approved the housing loan for the customer.",
    "Indian finance": "Priya paid the EMI of Rs.45,000 on a loan of Rs.85,00,000.",
    "rare words": "unaffordable mortgage prepayment securitisation",
    "python code": "def emi(p, r, n):\n    return p * r / (1 - (1 + r) ** -n)",
    "Hindi": "बैंक ने ग्राहक के लिए आवास ऋण स्वीकृत किया।",
}


# ----------------------------------------------------------------------------
#  THE MODEL LIFECYCLE — used by file 11
# ----------------------------------------------------------------------------
#  (stage, what happens, how often, where it is covered)
LIFECYCLE = [   # the six stages of a model's life, with how often each one happens
    ("PRETRAINING", "read a large slice of the internet",
     "once, months", "file 12"),
    ("FINE-TUNING", "specialise on your own documents",
     "occasionally, hours", "file 12"),
    ("INSTRUCTION TUNING", "learn to follow instructions",
     "once, by the vendor", "file 13"),
    ("RLHF / DPO", "learn which answers people prefer",
     "once, by the vendor", "file 13"),
    ("DEPLOYMENT", "put the finished weights on a server",
     "once per release", "day 10"),
    ("INFERENCE", "answer one customer, then the next",
     "FOREVER", "every day"),
]


# ----------------------------------------------------------------------------
#  FINE-TUNING DEMO — used by file 12
# ----------------------------------------------------------------------------
#  Twelve labelled examples, and six test messages that mean the same things
#  in COMPLETELY different words. The vocabulary barely overlaps, on purpose:
#  that is what separates a model which memorised words from one which
#  learned meaning.
FINETUNE_TRAIN = [   # twelve labelled example messages for the fine-tuning demonstration
    ("my debit card is blocked", "card"),
    ("the atm ate my card", "card"),
    ("card declined at the shop", "card"),
    ("please reset my card pin", "card"),
    ("I need a home loan", "loan"),
    ("what is the interest rate on a loan", "loan"),
    ("my loan emi bounced", "loan"),
    ("applying for a housing loan", "loan"),
    ("someone used my account without permission", "fraud"),
    ("there is an unauthorised transaction", "fraud"),
    ("money was stolen from my account", "fraud"),
    ("I got a phishing email", "fraud"),
]
FINETUNE_TEST = [   # six test messages that mean the same things in completely different words
    ("my mastercard will not work at the till", "card"),
    ("cannot withdraw cash from the machine", "card"),
    ("seeking finance to purchase a property", "loan"),
    ("what would my monthly instalment be", "loan"),
    ("a stranger has drained my savings", "fraud"),
    ("i received a scam message pretending to be you", "fraud"),
]

#  Three ways to specialise a pretrained model, cheapest first.
SPECIALISATION = [   # three ways to specialise a model, cheapest first
    ("FROZEN + HEAD", "train a small classifier on top; the big model never moves",
     "seconds", "any laptop", "keeps all general knowledge"),
    ("LoRA / ADAPTERS", "add small trainable pieces inside the frozen model",
     "minutes", "one small GPU", "cheap, and swappable per task"),
    ("FULL FINE-TUNING", "unfreeze and retrain every weight",
     "hours to days", "several large GPUs", "can forget what it knew"),
]


# ----------------------------------------------------------------------------
#  RLHF DEMO — used by file 13
# ----------------------------------------------------------------------------
EMI_QUESTION = "What is an EMI on a home loan?"   # the banking question files 13 asks its models

#  Four replies of clearly different quality, for the best-of-n demonstration.
RLHF_CANDIDATES = [   # four replies of clearly different quality, for the reward demonstration
    "EMI is a payment.",
    "An EMI is the fixed amount you pay every month on a loan.",
    "An EMI, or Equated Monthly Instalment, is the fixed amount you pay each "
    "month until the loan is repaid. Part clears interest, part principal.",
    "EMI EMI EMI monthly monthly payment payment loan loan loan loan.",
]

#  The documented side effects of preference training.
RLHF_COSTS = [   # the four documented side effects of training on human preferences
    ("SYCOPHANCY",
     "raters preferred agreeable answers, so models learned to agree"),
    ("REWARD HACKING",
     "the model optimises the SCORE, not the goal — padded, hedged replies"),
    ("THE ALIGNMENT TAX",
     "a heavily tuned model is often worse at raw reasoning"),
    ("CONFIDENT WRONGNESS",
     "fluency was rewarded, accuracy was not"),
]


# ----------------------------------------------------------------------------
#  THE MODEL ZOO — used by file 14
# ----------------------------------------------------------------------------
#  Public models whose config.json is only a few KB to download.
HUB_MODELS = [   # five public models whose settings file is only a few kilobytes
    ("Qwen/Qwen2.5-0.5B-Instruct", "SLM · runs on a laptop"),
    ("google/gemma-3-270m", "SLM · runs on a phone"),
    ("distilgpt2", "a 2019 model, for scale"),
    ("bert-base-uncased", "encoder only — cannot generate text"),
    ("microsoft/Phi-3-mini-4k-instruct", "tuned to punch above its size"),
]

#  (name, bytes per parameter, note)
PRECISIONS = [   # four ways to store each number, and what each one costs
    ("float32", 4, "full precision · used for training"),
    ("float16", 2, "half precision · the normal way to serve"),
    ("int8", 1, "quantised · slight quality loss"),
    ("int4", 0.5, "heavily quantised · noticeable loss"),
]

MODEL_SIZES = [("0.5B (Qwen small)", 0.5e9),   # three realistic model sizes, in number of adjustable numbers
               ("7B (Llama/Mistral class)", 7e9),
               ("70B (Llama large)", 70e9)]

#  (family, maker, weights, character)
MODEL_FAMILIES = [   # eight model families, who makes them, and whether you can download them
    ("GPT", "OpenAI", "closed", "the default commercial choice"),
    ("Claude", "Anthropic", "closed", "long context, careful instructions"),
    ("Gemini", "Google", "closed", "tight Google Cloud integration"),
    ("Llama", "Meta", "open weights", "the open default; self-hostable"),
    ("Mistral", "Mistral AI", "open weights", "small and efficient"),
    ("Qwen", "Alibaba", "open weights", "strong multilingual"),
    ("Gemma", "Google", "open weights", "runs on modest hardware"),
    ("Phi", "Microsoft", "open weights", "curated data, punches above size"),
]


# ----------------------------------------------------------------------------
#  MODEL SELECTION — used by file 15
# ----------------------------------------------------------------------------
#  Captured from OpenRouter's public catalogue on 2026-07-28, so the lesson
#  still teaches when the network is blocked. Dollars per MILLION tokens.
PRICE_FALLBACK = {   # prices captured on the date below, used if the network is unavailable
    "anthropic/claude-sonnet-4.5": (3.000, 15.000, 1_000_000),
    "anthropic/claude-haiku-4.5": (1.000, 5.000, 200_000),
    "openai/gpt-4o": (2.500, 10.000, 128_000),
    "openai/gpt-4o-mini": (0.150, 0.600, 128_000),
    "meta-llama/llama-3.1-8b-instruct": (0.050, 0.080, 131_072),
    "qwen/qwen-2.5-7b-instruct": (0.040, 0.100, 32_768),
}
PRICE_DATE = "2026-07-28"   # the day those prices were true, so nobody mistakes them for current

ROUTING_SYSTEM_PROMPT = (   # the instructions sent with every single routing request
    "You are a customer service assistant for a retail bank. Read the "
    "complaint below and reply with: (1) the team it should be routed to, "
    "from CARD, LOAN, FRAUD or OTHER; (2) an urgency from 1 to 5; (3) a "
    "one-sentence summary. Be concise and never invent account details."
)
ROUTING_EXAMPLE = (   # one realistic customer complaint, used to count tokens
    "I have been trying to reach someone for three days. My card was declined "
    "at a petrol station on the 14th even though I had money in the account, "
    "and now I can see two charges of Rs.2,400 that I did not make. Please "
    "block the card and tell me how I get the money back."
)

SELECTION_STEPS = [   # the six steps of choosing a model, in the order they should happen
    ("1 RESIDENCY", "May this data leave our network? If no, you are "
                    "self-hosting. Choose from open-weight models only."),
    ("2 CONTEXT", "Does the longest realistic input fit? Pass or fail, "
                  "not a preference."),
    ("3 EVALUATION SET", "50-200 real examples from YOUR data with known "
                         "answers. Without this, every later step is opinion."),
    ("4 CHEAPEST FIRST", "Measure the cheapest credible model against that "
                         "set. It very often passes."),
    ("5 ESCALATE ON FAILURE", "Move up a tier only where the cheap model "
                              "measurably failed."),
    ("6 RE-MEASURE QUARTERLY", "Prices fall and models retire. Today's "
                               "correct answer expires."),
]


# ----------------------------------------------------------------------------
#  BUSINESS USES — used by file 16
# ----------------------------------------------------------------------------
#  (use case, messy text?, human signs off?, mistake recoverable?, built on)
USE_CASES = [   # ten real banking jobs, each scored against three simple tests
    ("Route incoming complaints", 3, 3, 3, "Day 8"),
    ("Summarise a call transcript", 3, 3, 3, "Day 4"),
    ("Answer 'where is my refund?'", 3, 2, 3, "Day 6"),
    ("Draft a KYC review note", 3, 3, 2, "Day 6"),
    ("Extract terms from a loan agreement", 3, 3, 2, "Day 7"),
    ("Search internal policy documents", 3, 3, 3, "Day 5"),
    ("Flag a transaction as suspicious", 1, 3, 1, "Day 8"),
    ("Approve or decline a loan", 0, 1, 0, "never"),
    ("Calculate a customer's interest", 0, 1, 0, "never"),
    ("Produce a regulatory return", 0, 1, 0, "never"),
]

#  (job, cheapest thing that works, note)
TECHNIQUE_ROUTING = [   # seven jobs and the cheapest technique that actually solves each one
    ("Route complaints to a team", "Day 1 classifier (file 11)",
     "no LLM needed — cents, milliseconds, auditable"),
    ("Find the angriest customers", "Day 1 sentiment (file 12)",
     "no LLM needed — but mind its misranking limit"),
    ("Pull names and amounts from a form", "Day 1 NER (file 13)",
     "no LLM needed — and it is faster"),
    ("Find the policy doc for a question", "embeddings + retrieval (Day 5)",
     "an LLM is optional; retrieval is the hard part"),
    ("Summarise a 40-minute call", "an LLM",
     "genuinely needs one — no cheaper way"),
    ("Write a reply in the bank's tone", "an LLM",
     "genuinely needs one"),
    ("Answer questions on our documents", "retrieval + an LLM = RAG (Day 6)",
     "needs both, and retrieval matters more"),
]

#  (failure mode, what it is, the control that manages it)
FS_FAILURES = [   # four ways these projects fail, and the control that manages each
    ("HALLUCINATION",
     "confident, fluent, wrong — file 13 produces it twice on one term",
     "ground every answer in retrieved documents and cite them (Days 5-6)"),
    ("NO AUDIT TRAIL",
     "'why did it say that?' has no answer, which a regulator will not accept",
     "log prompt, retrieved context, response and model version (Day 10)"),
    ("PROMPT INJECTION",
     "text inside a customer document instructs your model to misbehave",
     "never treat retrieved text as instructions (Days 7-8)"),
    ("SILENT DRIFT",
     "the vendor updates the model and your outputs change with no warning",
     "pin versions, keep an evaluation set, re-run it on changes (file 15)"),
]

RED_LINES = [   # four places a language model must never be the decision-maker
    "Credit decisions — a customer has a right to an explanation, and 'the "
    "model said so' is not one. An LLM may draft the letter AFTER a human "
    "decides.",
    "Any published number — capital ratios, regulatory returns, interest "
    "calculations. Arithmetic belongs in code that can be tested.",
    "Anything a regulator can demand you reproduce exactly. Sampling makes "
    "the same prompt give different answers on different days.",
    "Final AML or sanctions decisions. An LLM can summarise a case for a "
    "human investigator; it cannot be the investigator.",
]

#  What Days 1-2 already enable, and what is still missing.
STILL_MISSING = [   # what Days 1 and 2 cannot yet do, and which day supplies it
    ("the model cannot see your documents", "Days 5-6 — retrieval and RAG"),
    ("the model cannot use tools or act", "Day 8 — agents"),
    ("the model has no memory between turns", "Day 9 — memory"),
    ("you cannot tell whether it is any good", "Day 10 — evaluation"),
    ("you cannot see what it did in production", "Day 3 — observability"),
]


# ----------------------------------------------------------------------------
#  A quick self-check, so you can run this file on its own
# ----------------------------------------------------------------------------
if __name__ == "__main__":   # this block runs only if you run THIS file directly, not when importing it
    print(f"  complaints      : {len(COMPLAINTS)}")   # print how many complaint messages we hold in total
    for team in ("loan", "card", "fraud"):   # go through the three teams
        print(f"     {team:<8}      {sum(1 for _, t in COMPLAINTS if t == team)}")   # count and print how many messages belong to this team
    seqs, labels = make_overdraft_data()   # build a sample batch of accounts, to check the helper works
    print(f"  overdraft rows  : {len(seqs)}  overdrawn {labels.mean():.0%}")   # print how many accounts were made and what share went overdrawn
    print(f"  hub models      : {len(HUB_MODELS)}")   # print how many models are listed for inspection
    print(f"  model families  : {len(MODEL_FAMILIES)}")   # print how many model families are listed
    print(f"  use cases       : {len(USE_CASES)}")   # print how many business use cases are listed
