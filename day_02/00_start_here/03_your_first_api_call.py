# ============================================================================
#  DAY 2 · 03 — YOUR FIRST API CALL
# ============================================================================
#
#  WHAT HAPPENS HERE
#     You send a sentence over the internet to a real model and get an answer
#     back. Everything for the rest of this course sits on top of these ten
#     lines.
#
#  IT IS JUST AN HTTP CALL
#     No magic. You send some text and a model name, you get text back, and
#     you are billed for the pieces. If you have ever called a REST API you
#     have already done this — the only new part is what is on the other end.
#
#  BEFORE YOU RUN IT
#     Your key lives in the .env file, never in the code. If it is missing,
#     this file tells you exactly what to do rather than throwing a stack
#     trace at you.
#
#  ABOUT THIS FILE
#     Connect, ask, read the answer, read the bill — and then watch it invent
#     something, so you know what you are dealing with from the first minute.
# ============================================================================

import os                                  # to read settings from the machine
from dotenv import load_dotenv             # reads the hidden .env file
from openai import OpenAI                  # the standard client library

load_dotenv()                              # pull .env into the environment

#  We point the OpenAI client at OpenRouter instead. Same library, one
#  different address, and now one key reaches Claude, GPT, Llama and Mistral.
client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url=os.environ["OPENROUTER_BASE_URL"],
)
MODEL = "meta-llama/llama-3.1-8b-instruct"


def ask(question, limit=120):
    """Send one question. Return the answer, the pieces sent and received."""
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],   # who says what
        max_tokens=limit,                  # a safety cap on the answer length
    )
    #  'usage' is optional in the API — a provider may leave it out, and a
    #  streamed reply has none until the very end. Ask for it once, here,
    #  rather than trusting it on every line that wants a number.
    used = reply.usage
    sent = used.prompt_tokens if used else 0
    got = used.completion_tokens if used else 0
    return reply.choices[0].message.content, sent, got


# ----------------------------------------------------------------------------
#  PART 1 — Ask it something
# ----------------------------------------------------------------------------
answer, sent, got = ask("What is an EMI on a home loan? Answer in two sentences.")

print("\n1) YOUR FIRST CALL")
print(f"   model : {MODEL}")
print(f"   asked : What is an EMI on a home loan?")
print(f"   answer: {answer}")

#  That is it. That is the whole API. Three lines of real code inside ask().
#  'messages' is a list because a conversation is a list — on Day 3 we start
#  adding to it, and that is how the model appears to remember things.


# ----------------------------------------------------------------------------
#  PART 2 — Read the bill
# ----------------------------------------------------------------------------
IN_PRICE, OUT_PRICE = 0.02, 0.04          # dollars per million pieces

cost = sent / 1e6 * IN_PRICE + got / 1e6 * OUT_PRICE

print("\n2) WHAT THAT COST")
print(f"   pieces sent     : {sent}")
print(f"   pieces received : {got}")
print(f"   this call       : ${cost:.6f}")
print(f"   a million calls : ${cost * 1_000_000:,.0f}")

#  Two things worth noticing.
#  ONE: the answer costs FIVE TIMES what the question costs, per piece. A
#  chatty model is expensive twice over. "Answer in two sentences" is not
#  politeness, it is cost control.
#  TWO: these numbers come back with every single reply, free. This is not an
#  estimate like Day 1's counter — it is the actual bill.


# ----------------------------------------------------------------------------
#  PART 3 — Now watch it invent something
# ----------------------------------------------------------------------------
#  We ask about OUR bank's own fees. It cannot possibly know them — that
#  information has never been published anywhere it could have read.
answer, _, _ = ask("What is the late payment fee on our bank's platinum "
                   "credit card? Answer in one short sentence.")

print("\n3) SOMETHING IT CANNOT POSSIBLY KNOW")
print(f"   answer: {answer}")

#  RUN THIS ONE TWICE. You will get different answers, and that is the lesson.
#  Sometimes it says plainly that it cannot know your bank's terms and stops —
#  exactly right. Other times it says that AND then helpfully supplies a
#  number anyway, usually in dollars, for an Indian bank.
#
#  Nobody trained it to say "I don't know" and stop there. It was trained to
#  be helpful, and a plausible number feels more helpful than a blank. Which
#  behaviour you get is not something you can predict or rely on.
#
#  THIS IS THE PROBLEM THE REST OF THE COURSE SOLVES. Not by finding a better
#  behaved model — by handing it your bank's actual documents and telling it
#  to answer only from those. That is Days 5 and 6.


# ============================================================================
#  KEY TAKEAWAY
#     An LLM call is an ordinary API call: send text and a model name, get
#     text and a token count back.
#     The key stays in .env, never in the code.
#     Output costs several times input, so ask for short answers.
#     And it will fill a gap with something plausible rather than admit it has
#     none — which is exactly why the next few days exist.
# ============================================================================

# -> the whole API is three lines: client, messages, model
# -> usage comes back free with every reply and is the real bill, not a guess
# -> output tokens cost 5x input tokens, so verbosity is expensive twice over
# -> asked about your own bank it sometimes refuses and sometimes invents a
#    fee in the wrong currency — run it twice and you will see both
