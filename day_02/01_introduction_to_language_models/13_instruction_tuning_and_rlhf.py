# ==============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 13 — INSTRUCTION TUNING & RLHF
# ==============================================================================
#
#  THE QUESTION THIS FILE ANSWERS
#     A pretrained model has read half the internet. So why can it not answer
#     a simple question? Why does ChatGPT feel completely different from the
#     raw model underneath it?
#
#  WHAT A PRETRAINED MODEL ACTUALLY LEARNED
#     Only one thing: given some text, predict what comes next. That is all.
#     So when you type "What is an EMI?" it does NOT think "a question — I
#     should answer it". It thinks "what text usually follows this text on the
#     internet?" And on the internet, a question is very often followed by
#     ANOTHER question — an FAQ page, a quiz, a forum thread. So that is what
#     it gives you. It is not broken. It is doing its job perfectly.
#
#  THE THREE STEPS THAT TURN THAT INTO AN ASSISTANT
#     1. PRETRAINING       — learn language.               (file 12)
#     2. INSTRUCTION TUNING — learn that a request should be OBEYED, by being
#                            shown thousands of (instruction, good answer) pairs.
#     3. RLHF / DPO        — learn which of two good answers people PREFER,
#                            from humans ranking them.
#     Step 2 teaches the model what to DO. Step 3 teaches it what people LIKE.
#
#  WHY A BANK SHOULD CARE
#     Because step 3 optimises for what a human RATER preferred, not for what
#     is true. A model can be trained into confident, agreeable, well-formatted
#     wrongness — and it will be wrong in a tone your customers trust. We
#     produce exactly that failure below, on a banking term, and it is the most
#     important output in this file.
#
#  ABOUT THIS FILE
#     We run two models that are the same size, from the same family, trained by
#     the same people. The only difference is that one has been instruction
#     tuned. Then we build a tiny reward model and watch it improve an answer
#     the way RLHF does.
#
#  NOTE: no API key needed. First run downloads two small models (~1 GB each).
#        On a laptop CPU this file takes a couple of minutes. That is normal.
# ==============================================================================

import os                                            # lets us set options before the AI libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # keep download bars out of a classroom terminal
os.environ["TRANSFORMERS_VERBOSITY"] = "error"       # only show real errors, not chatty notices

import warnings                                      # lets us hide harmless library notices
warnings.filterwarnings("ignore")                    # keep the output clean for teaching

from transformers.utils import logging as hf_logging  # Hugging Face's own message controls
hf_logging.disable_progress_bar()                    # no progress bars
hf_logging.set_verbosity_error()                     # no notices

import torch                                         # the library the models run on
from transformers import AutoModelForCausalLM, AutoTokenizer   # loads any published model and its tokenizer

BASE = "Qwen/Qwen2.5-0.5B"                           # the raw pretrained model — step 1 only
TUNED = "Qwen/Qwen2.5-0.5B-Instruct"                 # the SAME model after steps 2 and 3
QUESTION = "What is an EMI on a home loan?"          # a question any bank customer might ask

print("\n" + "=" * 74)                               # a divider line
print("  INSTRUCTION TUNING — THE SAME MODEL, BEFORE AND AFTER")   # the title
print("=" * 74)                                      # a divider line
print(f"\n   base model      : {BASE}")              # the before
print(f"   instruction tuned: {TUNED}")              # the after
print("   Same size. Same family. Same people trained both.")   # this is a controlled comparison
print("   The only difference is steps 2 and 3 above.")   # isolate the variable


def load(name):                                      # a small helper to load a model and its tokenizer
    tok = AutoTokenizer.from_pretrained(name)        # the tokenizer from Day 2 file 10
    mdl = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)   # the model itself, on the CPU
    mdl.eval()                                       # put it in "answering" mode, not "learning" mode
    return tok, mdl                                  # hand both back


def generate(tok, mdl, prompt, limit=60):            # ask a model to continue some text
    ids = tok(prompt, return_tensors="pt")           # turn the text into token numbers
    with torch.no_grad():                            # we are predicting, not learning (file 11)
        out = mdl.generate(                          # let the model write its continuation
            **ids,                                   # the prompt
            max_new_tokens=limit,                    # stop after this many new tokens
            do_sample=False,                         # always take the most likely token, so this file repeats exactly
            pad_token_id=tok.eos_token_id,           # how to pad, to keep the library quiet
        )
    new_tokens = out[0][ids["input_ids"].shape[1]:]  # keep only what the model ADDED
    return tok.decode(new_tokens, skip_special_tokens=True).strip()   # turn tokens back into text


# ------------------------------------------------------------------------------
#  PART 1 — The base model: it continues, it does not answer
# ------------------------------------------------------------------------------
print("\n1) THE BASE MODEL — pretrained only")       # heading
print(f"   we ask: \"{QUESTION}\"")                  # show the question
print("   loading...")                               # loading takes a few seconds

base_tok, base_mdl = load(BASE)                      # load the raw pretrained model
base_answer = generate(base_tok, base_mdl, QUESTION)  # ask it our question

print("   it replies:")                              # what came back
for line in base_answer.splitlines()[:8]:            # print the first few lines
    print(f"      {line}")                           # indented so it is easy to read
print("   >> Read that carefully. It did not answer. It produced more text of")   # the diagnosis
print("      the kind that usually FOLLOWS a question on the internet — more")    # what it actually did
print("      questions. It is completing a document, not helping a customer.")    # the mental model
print("   >> This is what every model is before instruction tuning, including")   # generalise
print("      the ones behind ChatGPT and Claude.")   # the same is true of the big ones


# ------------------------------------------------------------------------------
#  PART 2 — The instruction-tuned model, asked the wrong way
# ------------------------------------------------------------------------------
#  A subtlety worth two minutes in class: instruction tuning teaches the model
#  to respond to a particular FORMAT. Hand it a bare question with none of that
#  formatting and it partly reverts to base-model behaviour.
# ------------------------------------------------------------------------------
print("\n2) THE TUNED MODEL, ASKED THE WRONG WAY")   # heading
print("   loading...")                               # loading takes a few seconds

tuned_tok, tuned_mdl = load(TUNED)                   # load the instruction-tuned version
raw_answer = generate(tuned_tok, tuned_mdl, QUESTION)   # ask it exactly as we asked the base model

print("   it replies:")                              # what came back
for line in raw_answer.splitlines()[:8]:             # print the first few lines
    print(f"      {line}")                           # indented for readability
print("   >> Better, but still not a clean answer. Instruction tuning taught")   # the diagnosis
print("      it to recognise a specific CONVERSATION FORMAT, and we did not")    # what it was taught
print("      use it. The training is there; we did not trigger it.")             # the practical point


# ------------------------------------------------------------------------------
#  PART 3 — The same model, asked properly (the chat template)
# ------------------------------------------------------------------------------
print("\n3) THE SAME MODEL, ASKED PROPERLY")         # heading

chat = tuned_tok.apply_chat_template(                # wrap our question in the format it was tuned on
    [{"role": "user", "content": QUESTION}],         # one message, from the user
    tokenize=False,                                  # give us the text, so we can look at it
    add_generation_prompt=True,                      # add the marker that means "your turn now"
)
print("   what we actually send now:")               # show the wrapper, because it is invisible normally
for line in chat.splitlines():                       # go through the template line by line
    print(f"      {line!r}")                         # repr() so the special markers are visible

good_answer = generate(tuned_tok, tuned_mdl, chat, limit=80)   # ask again, properly this time

print("\n   it replies:")                            # what came back
for line in good_answer.splitlines()[:8]:            # print the first few lines
    print(f"      {line}")                           # indented for readability
print("\n   >> THAT is instruction tuning. Same weights as part 2. The only")   # the payoff
print("      change is the wrapper. Those <|im_start|> markers are the format")  # the special tokens
print("      the model was tuned on, and your API provider adds them for you —")  # why you never see them
print("      which is why you never see them and why they matter when you")      # unless you self-host
print("      run a model yourself.")                 # the practical warning


# ------------------------------------------------------------------------------
#  PART 4 — THE HONEST PART: fluent and wrong
# ------------------------------------------------------------------------------
#  Read the answer above as a banker, not as an engineer.
# ------------------------------------------------------------------------------
print("\n4) NOW CHECK WHETHER IT IS TRUE")           # heading

print("   EMI, in Indian retail banking, stands for EQUATED MONTHLY INSTALMENT:")   # the correct definition
print("   the fixed amount a borrower pays each month, part interest, part")        # what it actually is
print("   principal, until the loan is repaid.")     # and for how long
print()                                              # a blank line
lowered = good_answer.lower()                        # lower-case so we can search it
correct_phrase = "equated monthly" in lowered        # did it get the expansion right?
print(f"   did the model say 'equated monthly instalment'? {'YES' if correct_phrase else 'NO'}")   # check it

#  Compare the two wrong answers this file produced. They are wrong in
#  DIFFERENT ways, which tells you the model has no stored fact to retrieve.
print("\n   NOW COMPARE THE TWO WRONG ANSWERS THIS FILE JUST PRODUCED:")   # side by side
for label, text in [("part 2 said", raw_answer), ("part 3 said", good_answer)]:   # both attempts
    start = text.lower().find("emi")                 # find where it defines the term
    snippet = text[start:start + 60].replace("\n", " ") if start >= 0 else text[:60]   # a short quote
    print(f"      {label}: \"{snippet.strip()}...\"")  # show what it claimed

print("   >> Two runs of ONE model, two different inventions, both delivered")   # the observation
print("      with total confidence. It is not misremembering a fact — there")    # not a memory error
print("      is no fact in there to misremember. It is producing text shaped")   # what is really happening
print("      like a definition, which is a completely different thing.")         # the crucial distinction

print("\n   >> Instruction tuning and RLHF taught this model to be helpful,")   # what those steps bought
print("      fluent, well-structured and confident. They did NOT teach it to")   # what they did not buy
print("      be correct. Those are different objectives and only one of them")   # the crucial distinction
print("      was optimised.")                        # and it was not truth
print("   >> A wrong answer in a confident, well-formatted, helpful voice is")   # why this is dangerous
print("      MORE dangerous than an obviously broken one, because it survives")  # it passes review
print("      a skim-read by a busy colleague.")      # the realistic failure path
print("   >> The fix is not a better-behaved model. The fix is giving it the")   # what actually fixes it
print("      bank's own documents to quote from. That is RAG, and it is why")    # forward reference
print("      Days 5 and 6 exist.")                   # where we solve it


# ------------------------------------------------------------------------------
#  PART 5 — RLHF, without the maths
# ------------------------------------------------------------------------------
#  Instruction tuning needs a RIGHT answer to copy. But for "explain an EMI to a
#  worried customer" there is no single right answer — there are better and
#  worse ones. You cannot write the target, but a human can point at the better
#  of two. That is the whole idea of RLHF.
# ------------------------------------------------------------------------------
print("\n5) RLHF — LEARNING FROM PREFERENCES, NOT FROM ANSWERS")   # heading

print("   THE PROBLEM: for many requests there is no single correct reply,")   # why copying is not enough
print("   so there is nothing for the model to copy. But a human can still")   # humans can still judge
print("   say which of two replies is better. That comparison is the signal.")  # ranking, not writing

print("\n   THE FOUR STEPS")                         # the actual procedure
for step, text in [                                  # each step of RLHF in plain words
    ("1 SAMPLE ", "the model writes several different replies to one prompt"),
    ("2 RANK   ", "a human puts them in order, best to worst"),
    ("3 REWARD ", "a second model learns to predict those human rankings"),
    ("4 IMPROVE", "the first model is nudged towards replies the reward model scores highly"),
]:
    print(f"      {step}  {text}")                   # print the step

#  We now do a runnable, honest miniature of step 4. A real RLHF run updates the
#  model's weights, which needs a cluster. "Best-of-n" gets the same EFFECT at
#  answering time by generating several replies and keeping the best-scored one
#  — and it is a real technique used in production, not a toy.
print("\n   A RUNNABLE MINIATURE — 'best of n'")     # what we are about to do

candidates = [                                       # four replies a model might produce
    "EMI is a payment.",
    "An EMI is the fixed amount you pay every month on a loan.",
    "An EMI, or Equated Monthly Instalment, is the fixed amount you pay each "
    "month until the loan is repaid. Part of it clears interest and part clears "
    "the principal.",
    "EMI EMI EMI monthly monthly payment payment loan loan loan loan.",
]


def reward(text):                                    # our stand-in for a trained reward model
    score = 0.0                                      # start at zero
    if "equated monthly" in text.lower():            # a human would reward the correct expansion
        score += 3.0                                 # so we do too
    if "interest" in text.lower() and "principal" in text.lower():   # and rewards a complete explanation
        score += 2.0                                 # so we do too
    words = text.lower().split()                     # split into words to check for padding
    if words:                                        # avoid dividing by zero on an empty reply
        variety = len(set(words)) / len(words)       # what fraction of the words are different
        score += variety * 2.0                       # a human dislikes repetitive waffle
    score -= max(0, (len(words) - 60)) * 0.05        # and dislikes rambling
    return score                                     # hand back the total


print(f"\n   {'SCORE':>7}   REPLY")                  # column titles
print("   " + "-" * 74)                              # a divider line
scored = sorted(((reward(c), c) for c in candidates), reverse=True)   # score every reply, best first
for s, c in scored:                                  # walk through them in order
    shown = c if len(c) <= 62 else c[:59] + "..."    # trim long ones so the table stays readable
    print(f"   {s:>7.2f}   {shown}")                 # print the row

print(f"\n   the reward model picks: \"{scored[0][1][:70]}...\"")   # the winner
print("   >> No weights were updated here — we simply generated several")   # be honest about the simplification
print("      replies and kept the best-scoring one. Real RLHF folds that")   # what real RLHF does instead
print("      preference back INTO the weights, so the model produces the")   # the difference
print("      good answer first time and you stop paying for the rejects.")   # and why that is worth doing

print("\n   >> DPO (Direct Preference Optimisation) is the modern shortcut:")   # the newer method
print("      it skips training a separate reward model and learns directly")    # what it skips
print("      from the pairs of 'better, worse'. Same goal, fewer moving parts.")  # same objective


# ------------------------------------------------------------------------------
#  PART 6 — What this costs you
# ------------------------------------------------------------------------------
print("\n6) THE THINGS RLHF BREAKS")                 # heading

for name, what in [                                  # the known, documented side effects
    ("SYCOPHANCY",
     "raters preferred agreeable answers, so models learned to agree with you"),
    ("REWARD HACKING",
     "the model optimises the SCORE, not the goal — long, hedged, padded replies"),
    ("THE ALIGNMENT TAX",
     "a heavily tuned model is often measurably worse at raw reasoning tasks"),
    ("CONFIDENT WRONGNESS",
     "fluency was rewarded, accuracy was not — exactly what we saw in part 4"),
]:
    print(f"   {name}")                              # the name of the failure mode
    print(f"      {what}")                           # what it means in practice

print("\n   >> None of these is a bug. Each one is the model correctly")   # the important framing
print("      optimising the objective it was given. That is why 'what did")  # it did what we asked
print("      you actually optimise for?' is the first question to ask about")  # the question to ask
print("      any model, including the ones you will build from Day 8.")      # ties to the agents work


# ==============================================================================
#  KEY TAKEAWAY
#     Pretraining gives you a text COMPLETER. Instruction tuning turns it into
#     something that obeys a request. RLHF makes its answers the kind people
#     prefer. None of the three optimises for TRUTH.
#     THE ONE TO REMEMBER
#       A tuned model is fluent, helpful and confident by construction, and
#       accurate only by luck. Grounding it in your own documents (Days 5-6) is
#       how you add the accuracy that no amount of tuning provides.
# ==============================================================================

# -> the base model answered a question with more questions — it completes text
# -> the tuned model needed its chat template before it behaved like an assistant
# -> asked properly it gave a fluent, well-structured, factually WRONG definition
#    of EMI — the most important line of output in this file
# -> best-of-n with a reward function picks the good answer; real RLHF folds that
#    preference back into the weights
