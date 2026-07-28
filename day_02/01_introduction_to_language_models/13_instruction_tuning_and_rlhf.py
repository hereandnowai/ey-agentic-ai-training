# ============================================================================
#  DAY 2 · INTRODUCTION TO LANGUAGE MODELS · 13 — INSTRUCTION TUNING & RLHF
# ============================================================================
#
#  THE QUESTION THIS FILE ANSWERS
#     A pretrained model has read half the internet. So why can it not answer
#     a simple question? Why does ChatGPT feel completely different from the
#     raw model underneath it?
#
#  WHAT A PRETRAINED MODEL ACTUALLY LEARNED
#     One thing only: given some text, predict what comes next.
#     So when you type "What is an EMI?" it does NOT think "a question, I
#     should answer it". It thinks "what usually FOLLOWS this text on the
#     internet?" — and on the internet a question is very often followed by
#     ANOTHER question: an FAQ page, a quiz, a forum thread. So that is what
#     you get. It is not broken. It is doing its job perfectly.
#
#  THE THREE STEPS THAT MAKE AN ASSISTANT
#     1. PRETRAINING        learn language                        (file 12)
#     2. INSTRUCTION TUNING learn that a request should be OBEYED, by seeing
#                           thousands of (instruction, good answer) pairs
#     3. RLHF / DPO         learn which of two good answers people PREFER
#     Step 2 teaches what to DO. Step 3 teaches what people LIKE.
#
#  WHY A BANK MUST CARE
#     Step 3 optimises for what a RATER preferred, not for what is TRUE. A
#     model can be trained into confident, agreeable, well-formatted
#     wrongness — in a tone your customers trust. We produce exactly that
#     below, on a banking term, and it is the most important output here.
#
#  ABOUT THIS FILE
#     Two models of the SAME size from the SAME family, one instruction
#     tuned, so tuning is the only variable. Then a tiny reward model.
#
#  NOTE: first run downloads two small models (~1 GB each). On a laptop CPU
#        this file takes a couple of minutes. That is normal.
# ============================================================================

import os   # lets us set options before the libraries load
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # switch off download progress bars, which clutter a classroom screen
os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # tell the libraries to print only real errors, not chatty notices

import warnings   # lets us silence harmless library warnings
warnings.filterwarnings("ignore")   # keep the classroom output clean

from transformers.utils import logging as hf_logging   # Hugging Face's own message controls
hf_logging.disable_progress_bar()   # switch off its progress bars too
hf_logging.set_verbosity_error()   # and tell it to print only real errors

import torch   # the library the models actually run on
from transformers import AutoModelForCausalLM, AutoTokenizer   # loads a published model and the tokenizer that belongs to it

from lesson_data import EMI_QUESTION, RLHF_CANDIDATES, RLHF_COSTS   # the question, the four candidate replies, and the costs table

BASE = "Qwen/Qwen2.5-0.5B"                 # raw pretrained — step 1 only
TUNED = "Qwen/Qwen2.5-0.5B-Instruct"       # the SAME model after steps 2 and 3


def load(name):   # a small helper that loads a model and its matching tokenizer
    tok = AutoTokenizer.from_pretrained(name)   # fetch the tokenizer this model was trained with
    mdl = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)   # fetch the model itself, ready to run on the processor
    mdl.eval()                             # answering mode, not learning mode
    return tok, mdl   # hand both back together


def generate(tok, mdl, prompt, limit=60):   # a helper that asks a model to carry on from some text
    ids = tok(prompt, return_tensors="pt")   # turn the text into the numbers the model reads
    with torch.no_grad():                  # predicting, not learning (file 11)
        out = mdl.generate(**ids, max_new_tokens=limit, do_sample=False,   # let the model write its continuation, always taking the likeliest word
                           pad_token_id=tok.eos_token_id)
    new = out[0][ids["input_ids"].shape[1]:]   # keep only what it ADDED
    return tok.decode(new, skip_special_tokens=True).strip()   # turn the added numbers back into readable text


print(f"\n   base    : {BASE}")   # print which raw model we are about to use
print(f"   tuned   : {TUNED}")   # print which tuned model we will compare it against
print(f"   question: {EMI_QUESTION}")   # print the banking question we will ask both

#  Same size, same family, same people trained both. The only difference is
#  instruction tuning, so anything we see is caused by that.


# ----------------------------------------------------------------------------
#  PART 1 — The base model continues; it does not answer
# ----------------------------------------------------------------------------
print("\n1) THE BASE MODEL (loading...)")   # a heading warning that loading takes a few seconds
base_tok, base_mdl = load(BASE)   # load the raw pretrained model
for line in generate(base_tok, base_mdl, EMI_QUESTION).splitlines()[:5]:   # ask it our question and take the first five lines of its reply
    print(f"   {line}")   # print each of those lines

#  Read that carefully. It did not answer — it produced more text of the kind
#  that usually FOLLOWS a question on the internet: more questions. It is
#  completing a document, not helping a customer.
#  This is what EVERY model is before instruction tuning, including the ones
#  behind ChatGPT and Claude.


# ----------------------------------------------------------------------------
#  PART 2 — The tuned model, asked the wrong way
# ----------------------------------------------------------------------------
print("\n2) THE TUNED MODEL, ASKED THE WRONG WAY (loading...)")   # a heading warning that loading takes a few seconds
tok, mdl = load(TUNED)   # load the instruction-tuned version of the same model
raw_answer = generate(tok, mdl, EMI_QUESTION)   # ask it exactly as we asked the raw model, with no special wrapper
for line in raw_answer.splitlines()[:4]:   # take the first four lines of its reply
    print(f"   {line}")   # print each of those lines

#  Better, but still not clean. Instruction tuning taught it to recognise a
#  specific CONVERSATION FORMAT, and we did not use it. The training is there;
#  we simply did not trigger it.


# ----------------------------------------------------------------------------
#  PART 3 — The same model, asked properly
# ----------------------------------------------------------------------------
chat = tok.apply_chat_template([{"role": "user", "content": EMI_QUESTION}],   # wrap our question in the conversation format this model was tuned on
                               tokenize=False, add_generation_prompt=True)
good_answer = generate(tok, mdl, chat, limit=80)   # ask again, this time using that wrapper

print("\n3) THE SAME MODEL, ASKED PROPERLY")   # a heading for the properly-asked version
print("   what we actually send now:")   # explain that we are about to show the invisible wrapper
for line in chat.splitlines():   # go through the wrapper line by line
    print(f"      {line!r}")   # print each line exactly, so the special markers are visible
print("\n   it replies:")   # a heading for the reply
for line in good_answer.splitlines()[:5]:   # take the first five lines of the reply
    print(f"   {line}")   # print each of those lines

#  THAT is instruction tuning. Same weights as part 2 — the only change is the
#  wrapper. Those <|im_start|> markers are the format it was tuned on, and
#  your API provider adds them for you. That is why you never see them, and
#  why they matter the moment you run a model yourself.


# ----------------------------------------------------------------------------
#  PART 4 — NOW CHECK WHETHER IT IS TRUE
# ----------------------------------------------------------------------------
print("\n4) IS IT TRUE?")   # a heading for the fact-check
print("   EMI, in Indian retail banking, is an EQUATED MONTHLY INSTALMENT:")   # print the correct definition, first line
print("   the fixed amount paid each month, part interest and part")   # second line
print("   principal, until the loan is repaid.")   # third line
correct = "equated monthly" in good_answer.lower()   # check whether the model's answer contains the right expansion
print(f"\n   did the model say that? {'YES' if correct else 'NO'}")   # print that verdict plainly

print("\n   the two wrong answers this file just produced:")   # a heading for the two wrong answers
for label, text in [("part 2", raw_answer), ("part 3", good_answer)]:   # go through the replies from part 2 and part 3
    at = text.lower().find("emi")   # find where in the reply the term is defined
    snippet = (text[at:at + 58] if at >= 0 else text[:58]).replace("\n", " ")   # pull out a short quote from that point, on one line
    print(f"      {label}: \"{snippet.strip()}...\"")   # print which part it came from and what it claimed

#  Two runs of ONE model, two DIFFERENT inventions, both delivered with total
#  confidence. It is not misremembering a fact — there is no fact in there to
#  misremember. It is producing text SHAPED LIKE a definition, which is a
#  completely different thing.
#
#  Instruction tuning and RLHF made this model helpful, fluent, well
#  structured and confident. They did NOT make it correct. Those are different
#  objectives and only one of them was optimised.
#  A wrong answer in a confident, well-formatted voice is MORE dangerous than
#  an obviously broken one, because it survives a skim-read by a busy
#  colleague.
#  THE FIX is not a better-behaved model. It is giving the model the bank's
#  own documents to quote from. That is RAG, and it is why Days 5-6 exist.


# ----------------------------------------------------------------------------
#  PART 5 — RLHF, without the maths
# ----------------------------------------------------------------------------
#  Instruction tuning needs a RIGHT answer to copy. But for "explain an EMI to
#  a worried customer" there is no single right answer — only better and worse
#  ones. You cannot write the target, but a human CAN point at the better of
#  two. That comparison is the signal, and that is the whole idea of RLHF.
print("\n5) RLHF — THE FOUR STEPS")   # a heading for the four steps
for step, text in [   # the four steps, each with a plain-English description
    ("1 SAMPLE ", "the model writes several replies to one prompt"),
    ("2 RANK   ", "a human puts them in order, best to worst"),
    ("3 REWARD ", "a second model learns to predict those rankings"),
    ("4 IMPROVE", "the first model is nudged towards high-scoring replies"),
]:
    print(f"   {step}  {text}")   # print the step number and what happens in it


def reward(text):   # our stand-in for a model trained to predict what humans prefer
    #  our stand-in for a trained reward model, scoring what a human would like
    score = 0.0   # start the score at zero
    if "equated monthly" in text.lower():          # the correct expansion
        score += 3.0   # reward getting the correct expansion of the term
    if "interest" in text.lower() and "principal" in text.lower():   # check whether the reply explains both halves of a payment
        score += 2.0                               # a complete explanation
    words = text.lower().split()   # split into words, so we can check for padding and repetition
    if words:   # only if the reply actually contains words, so we never divide by zero
        score += len(set(words)) / len(words) * 2.0   # dislike repetition
    return score - max(0, len(words) - 60) * 0.05     # dislike rambling


print("\n   A RUNNABLE MINIATURE — 'best of n'")   # a heading for the runnable miniature
scored = sorted(((reward(c), c) for c in RLHF_CANDIDATES), reverse=True)   # score all four candidate replies and sort the best to the top
for s, c in scored:   # go through them in that order
    print(f"   {s:>6.2f}  {c if len(c) <= 58 else c[:55] + '...'}")   # print the score and the reply, trimmed if it is long

#  No weights were updated — we generated several replies and kept the best.
#  Real RLHF folds that preference back INTO the weights, so the model
#  produces the good answer first time and you stop paying for the rejects.
#  DPO is the modern shortcut: it skips the separate reward model and learns
#  directly from pairs of "better, worse". Same goal, fewer moving parts.


# ----------------------------------------------------------------------------
#  PART 6 — What RLHF breaks
# ----------------------------------------------------------------------------
print("\n6) THE COSTS")   # a heading for the side effects
for name, what in RLHF_COSTS:   # go through the four documented costs
    print(f"   {name}")   # print the name of this side effect
    print(f"      {what}")   # print the explanation underneath it

#  None of these is a bug. Each is the model correctly optimising the
#  objective it was given. That is why "what did you actually optimise for?"
#  is the first question to ask about any model — including the agents you
#  will build from Day 8.


# ============================================================================
#  KEY TAKEAWAY
#     Pretraining gives you a text COMPLETER. Instruction tuning makes it obey
#     a request. RLHF makes its answers the kind people prefer.
#     NONE of the three optimises for TRUTH.
#     A tuned model is fluent, helpful and confident by construction, and
#     accurate only by luck. Grounding it in your own documents (Days 5-6) is
#     how you add the accuracy that no amount of tuning provides.
# ============================================================================

# -> the base model answered a question with more questions — it completes text
# -> the tuned model needed its chat template before it behaved like an assistant
# -> asked properly it gave a fluent, well-structured, factually WRONG
#    definition of EMI — the most important line of output in this file
# -> it invented TWO different wrong expansions in one run, which is what
#    "there is no fact in there to misremember" looks like
