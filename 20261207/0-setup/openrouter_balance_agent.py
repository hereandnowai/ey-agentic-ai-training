# ==============================================================================
#  CAPSTONE SETUP · 0-setup — OPENROUTER BALANCE AGENT
# ==============================================================================
#
#  WHAT IS THIS?
#     A tiny LangChain agent whose only job is to answer the question
#     "how much OpenRouter credit is left?" It reaches the answer by calling
#     OpenRouter's /key endpoint with the API key from .env.
#
#  WHY DOES IT MATTER?
#     Every capstone team burns real money on LLM calls. Knowing the remaining
#     budget *before* an agent run — and letting an agent check it mid-run —
#     is the cheapest possible guardrail against a blown budget.
#
#  ABOUT THIS FILE
#     Part 1  load settings from .env
#     Part 2  a plain Python tool that calls the OpenRouter API
#     Part 3  wrap it as a LangChain tool and build an agent
#     Part 4  ask the agent the question in plain English
#
#  RUN:  uv run python 20261207/0-setup/openrouter_balance_agent.py
# ==============================================================================

import os                                           # standard library: file paths, env access

import requests                                     # the simple HTTP library — one call to the API
from dotenv import load_dotenv                      # reads our .env file into the environment
from langchain_openai import ChatOpenAI             # the OpenAI-compatible connector (aimed at OpenRouter)
from langchain_core.tools import tool               # the decorator that turns a function into a tool

# ------------------------------------------------------------------------------
#  PART 1 — LOAD SETTINGS
# ------------------------------------------------------------------------------
#  point load_dotenv at the .env sitting next to THIS file, so it works no
#  matter which directory you run the script from
HERE = os.path.dirname(os.path.abspath(__file__))   # the folder this script lives in
load_dotenv(os.path.join(HERE, ".env"))             # read OPENROUTER_API_KEY from .env

API_KEY = os.environ["OPENROUTER_API_KEY"]          # our OpenRouter key (never hard-coded)
BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.environ.get("MODEL", "anthropic/claude-sonnet-4.5")

print("\n1) SETTINGS")
print(f"   model      : {MODEL}")
print(f"   api key    : {API_KEY[:12]}...  (redacted)")

# ------------------------------------------------------------------------------
#  PART 2 — THE TOOL: one plain HTTP call to OpenRouter
# ------------------------------------------------------------------------------
#  OpenRouter exposes GET /api/v1/key — it returns the key's budget, what has
#  been spent and what remains. No LLM involved, just a REST call.
# ------------------------------------------------------------------------------
@tool
def get_openrouter_balance() -> str:
    """Return the OpenRouter account/key balance, spend and usage as text."""
    reply = requests.get(                           # ask OpenRouter about the key
        f"{BASE_URL}/key",                          # the balance endpoint
        headers={"Authorization": f"Bearer {API_KEY}"},   # the key proves who is asking
        timeout=15,                                 # never hang forever in a classroom
    )
    reply.raise_for_status()                        # turn 4xx/5xx into a Python error
    data = reply.json()["data"]                     # the interesting part is under "data"

    budget = data["effective_budget"]               # what the current guardrail allows
    lines = [                                       # build a readable summary for the agent
        f"credit limit   : ${budget['limit_usd']:.2f}",
        f"spent so far   : ${budget['spend_usd']:.2f}",
        f"remaining      : ${budget['remaining_usd']:.2f}",
        f"usage today    : ${data['usage_daily']:.2f}",
        f"usage this week: ${data['usage_weekly']:.2f}",
        f"usage month    : ${data['usage_monthly']:.2f}",
        f"key expires    : {data['expires_at']}",
    ]
    return "\n".join(lines)                         # the agent reads this text and answers from it


# ------------------------------------------------------------------------------
#  PART 3 — BUILD THE AGENT
# ------------------------------------------------------------------------------
#  ChatOpenAI is the standard OpenAI SDK connector — OpenRouter speaks the
#  same dialect, so we just re-point its base URL (the pattern used all
#  through this course). create_agent then wires the model together with our
#  tool into an agent loop: the model decides WHEN to call the tool, reads
#  its output, and replies.
# ------------------------------------------------------------------------------
from langchain.agents import create_agent           # the modern (v1) agent constructor

print("\n2) BUILDING AGENT")

llm = ChatOpenAI(                                   # the brain: talks to OpenRouter
    model=MODEL,                                    # e.g. "anthropic/claude-sonnet-4.5"
    base_url=BASE_URL,                              # point the OpenAI-compatible client at OpenRouter
    api_key=API_KEY,                                # our key
)

agent = create_agent(                               # the agent: model + tools
    llm,                                            # which model to think with
    tools=[get_openrouter_balance],                 # what it is allowed to call
    system_prompt=(                                 # its standing instructions
        "You are a budget assistant for an EY training programme. "
        "When asked about balance, credits or spend, call the "
        "get_openrouter_balance tool and report the numbers clearly. "
        "Never guess a number — always use the tool."
    ),
)

# ------------------------------------------------------------------------------
#  PART 4 — ASK IT A QUESTION
# ------------------------------------------------------------------------------
print("3) ASKING THE AGENT")
print("   question: 'How much OpenRouter credit do we have left?'")

result = agent.invoke(                              # one full agent run: think -> tool -> answer
    {"messages": [{"role": "user", "content":
        "How much OpenRouter credit do we have left? Report the limit, "
        "what we have spent and what remains, in one short paragraph."}]}
)

for message in result["messages"]:                  # walk the conversation the agent built
    if message.type == "ai" and message.content:    # only the final AI answer is interesting
        print("\n--- AGENT SAYS ---")
        print(message.content)

# ==============================================================================
#  KEY TAKEAWAY
#     An "agent" is just: an LLM + a list of tools + a loop that lets the LLM
#     choose which tools to call. Everything smart is in the prompt; everything
#     factual is in the tools. This exact tool drops straight into any bigger
#     capstone agent as a budget-guardrail step.
# ==============================================================================

# -> prints the tool's raw numbers, then a one-paragraph answer from Claude with
#    the $20 limit, $0 spent and $20 remaining read straight from the API