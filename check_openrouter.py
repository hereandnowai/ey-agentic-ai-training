# ==============================================================================
#  SETUP CHECK — IS THE OPENROUTER API KEY WORKING?
# ==============================================================================
#
#  WHAT THIS FILE IS FOR
#     Before Day 3 every participant needs a working OpenRouter key. This script
#     answers one question — "is my key working?" — and, when the answer is no,
#     tells you exactly which of the four possible reasons it is.
#
#  HOW TO USE IT
#     1. Get a key at https://openrouter.ai/keys  (it starts with "sk-or-v1-")
#     2. Open .env and paste it after OPENROUTER_API_KEY=
#     3. Run:  uv run python check_openrouter.py
#
#  WHY OPENROUTER AND NOT OPENAI?
#     One key reaches Anthropic, OpenAI, Google, Meta and Mistral models through
#     a single OpenAI-compatible endpoint. The standard `openai` SDK works
#     unchanged — you only re-point it at a different base URL, which is exactly
#     what this script does.
# ==============================================================================

import os                                              # lets us read settings from the environment
import sys                                             # lets us exit with a success or failure code
from typing import NoReturn                            # says "this function never returns"
from dotenv import load_dotenv                         # reads the hidden .env file

load_dotenv()                                          # load the settings from .env into the environment

PLACEHOLDER = "sk-or-v1-your-openrouter-key-goes-here"  # the dummy value .env.example ships with


def fail(message, fix) -> NoReturn:                    # print a clear failure and stop
    print(f"\n  RESULT: NOT WORKING")                  # the headline answer
    print(f"  reason: {message}")                      # what went wrong
    print(f"  fix   : {fix}")                          # what to do about it
    sys.exit(1)                                        # exit with a failure code


print("\n" + "=" * 62)                                 # a divider line
print("  OPENROUTER CONNECTION CHECK")                 # the title
print("=" * 62)                                        # a divider line


# ------------------------------------------------------------------------------
#  STEP 1 — Is a key present at all, and is it a real one?
# ------------------------------------------------------------------------------
api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()   # read the key, ignoring stray spaces
base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")   # the endpoint
model = os.environ.get("MODEL", "anthropic/claude-sonnet-4.5")   # which model to test with

print("\n1) CHECKING YOUR SETTINGS")                   # heading
print(f"   key found     : {'yes' if api_key else 'no'}")   # did we find anything at all?
print(f"   key length    : {len(api_key)} characters")      # a real key is far longer than the placeholder
print(f"   key starts    : {api_key[:11] + '...' if len(api_key) > 11 else api_key or '(empty)'}")   # show only the prefix, never the whole key
print(f"   endpoint      : {base_url}")                # where we will send the request
print(f"   model to test : {model}")                   # which model we will ask

if not api_key:                                        # nothing in the variable at all
    fail("OPENROUTER_API_KEY is empty.",
         "Copy .env.example to .env, then paste your key after OPENROUTER_API_KEY=")

if api_key == PLACEHOLDER:                             # still the dummy value from the template
    fail("The key is still the placeholder from .env.example.",
         "Get a real key at https://openrouter.ai/keys and paste it into .env")

if not api_key.startswith("sk-or-"):                   # wrong shape entirely
    fail("This does not look like an OpenRouter key (they start with 'sk-or-').",
         "You may have pasted an OpenAI key by mistake. This project uses OpenRouter.")


# ------------------------------------------------------------------------------
#  STEP 2 — Ask OpenRouter who this key belongs to
# ------------------------------------------------------------------------------
#  This is the cheapest possible test: it costs nothing and confirms the key is
#  valid before we spend anything on an actual model call.
# ------------------------------------------------------------------------------
import requests                                        # the library for making web requests

print("\n2) ASKING OPENROUTER TO VERIFY THE KEY")      # heading

try:                                                   # the network call might fail entirely
    response = requests.get(                           # ask OpenRouter about this key
        f"{base_url}/auth/key",                        # the endpoint that describes the key
        headers={"Authorization": f"Bearer {api_key}"},   # how we present the key
        timeout=30,                                    # give up after 30 seconds
    )
except requests.exceptions.RequestException as e:      # no internet, DNS failure, proxy block
    fail(f"Could not reach OpenRouter ({type(e).__name__}).",
         "Check your internet connection, or whether a corporate proxy is blocking openrouter.ai")

if response.status_code == 401:                        # the key was rejected
    fail("OpenRouter rejected the key (HTTP 401 Unauthorized).",
         "The key is wrong, expired, or was revoked. Create a new one at https://openrouter.ai/keys")

if response.status_code != 200:                        # some other problem
    fail(f"Unexpected response from OpenRouter (HTTP {response.status_code}).",
         f"OpenRouter said: {response.text[:200]}")

info = response.json().get("data", {})                 # the details OpenRouter sent back
print("   the key is VALID")                           # it passed
limit = info.get("limit")                              # the spending cap, if one is set
usage = info.get("usage")                              # how much has been spent so far
print(f"   spent so far  : {usage if usage is not None else 'unknown'}")   # show usage
print(f"   spending cap  : {limit if limit is not None else 'no limit set'}")   # show the cap
print(f"   free tier     : {info.get('is_free_tier', 'unknown')}")   # whether this is a free key


# ------------------------------------------------------------------------------
#  STEP 3 — Make a real model call, the way every later lesson will
# ------------------------------------------------------------------------------
print("\n3) SENDING A REAL TEST MESSAGE")              # heading
print(f"   asking {model} a one-line question...")     # tell the user what is happening

from openai import OpenAI                              # the standard SDK, just re-pointed

client = OpenAI(                                       # the same class you would use with OpenAI
    api_key=api_key,                                   # our OpenRouter key
    base_url=base_url,                                 # aimed at OpenRouter instead
)

try:                                                   # the call might be refused
    reply = client.chat.completions.create(            # ask the model something tiny
        model=model,                                   # the model from .env
        messages=[{"role": "user",                     # a single short question
                   "content": "Reply with exactly: OpenRouter is working."}],
        max_tokens=20,                                 # keep it tiny so this costs almost nothing
    )
except Exception as e:                                 # any refusal from the model or gateway
    fail(f"The key is valid, but the model call failed: {type(e).__name__}: {str(e)[:160]}",
         "Common causes: no credit on the account, or this MODEL id is wrong. "
         "Check https://openrouter.ai/models for valid ids.")

#  content can legitimately be None — a model may return tool calls or nothing
#  at all — so fall back to an empty string rather than crashing the check.
answer = reply.choices[0].message.content or ""        # what the model actually said
if not answer.strip():                                 # it replied, but with no text
    fail("The model returned an empty response.",
         "The key works, but this MODEL produced no text. Try a different model id.")
print(f"   the model replied: \"{answer.strip()}\"")   # show its answer

used = getattr(reply, "usage", None)                   # how many tokens the call consumed
if used:                                               # only if the gateway reported it
    print(f"   tokens used   : {used.prompt_tokens} in + {used.completion_tokens} out")   # the cost in tokens


# ------------------------------------------------------------------------------
#  DONE
# ------------------------------------------------------------------------------
print("\n" + "=" * 62)                                 # a divider line
print("  RESULT: WORKING — your key, endpoint and model are all good.")   # the headline answer
print("  You are ready for Day 3 onwards.")            # what this unlocks
print("=" * 62 + "\n")                                 # a divider line
