# ============================================================================
#  DAY 2 · 04 — A CHATBOT WITH NO MEMORY
# ============================================================================
#
#  THE BANK CLERK WITH NO MEMORY
#     Imagine a clerk who is brilliant, polite and instantly forgets you the
#     moment you stop speaking. You say "my name is Priya". He replies warmly.
#     You then ask "what is my name?" and he has no idea, because to him you
#     have only just walked in. That is what we are building here.
#
#  WAIT — ISN'T THAT BROKEN?
#     No. That is what an LLM IS. It has no memory of its own. Every call
#     starts from nothing. ChatGPT feels like it remembers only because the
#     app quietly re-sends the whole conversation with every message.
#     We are switching that trick OFF so you can see the raw truth underneath.
#
#  WHY DOES A BANK CARE?
#     Because you will be charged for that trick. Re-sending the whole chat
#     every turn means turn 20 pays for turns 1 to 19 all over again. If you
#     do not know memory is something YOU build and YOU pay for, your first
#     support bot will quietly cost ten times what you budgeted.
#
#  ABOUT THIS FILE
#     A real chat window in your browser, in about thirty lines. The screen
#     will remember everything you said. The model will remember nothing.
#     Watching those two disagree is the whole lesson.
#
#  HOW TO RUN IT
#     uv run python day_02/00_start_here/04_a_chatbot_with_no_memory.py
#     Then open the http://127.0.0.1:7860 link it prints. Ctrl-C to stop.
# ============================================================================

import os                                   # to read settings from the machine
import gradio as gr                         # builds the web page for us
from dotenv import load_dotenv              # reads the hidden .env file
from openai import OpenAI                   # the standard client library

load_dotenv()                               # pull .env into the environment

#  Exactly the same three lines as file 03. Nothing new here — we are only
#  putting a face on the call you already made.
client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url=os.environ["OPENROUTER_BASE_URL"],
)
MODEL = "meta-llama/llama-3.1-8b-instruct"


# ----------------------------------------------------------------------------
#  PART 1 — The one function that does everything
# ----------------------------------------------------------------------------
#  Gradio hands us TWO things every time you press Enter:
#     message  - what you just typed
#     history  - everything said earlier in this chat
#  Look at the line marked THE WHOLE POINT. We accept 'history' and then never
#  use it. It sits there, full of the conversation, and we throw it away.
def reply(message, history):
    """Answer one message. Deliberately forget everything before it."""
    answer = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": message}],   # <-- THE WHOLE POINT
        max_tokens=200,                     # a safety cap on the answer length
    )
    return answer.choices[0].message.content


#  That list has ONE item in it. Not the conversation — just your last line.
#  So the model genuinely cannot know what came before. It is not being
#  forgetful. It was never told.


# ----------------------------------------------------------------------------
#  PART 2 — Put a chat window around it
# ----------------------------------------------------------------------------
#  ChatInterface is Gradio's ready-made chat page: a message box, a send
#  button, and the scrolling transcript. We give it our function and it wires
#  the rest up. No HTML, no CSS, no JavaScript.
page = gr.ChatInterface(
    fn=reply,                               # call this every time you send
    title="The Bank Clerk With No Memory",
    description="Tell it your name. Then ask it what your name is.",
    examples=["My name is Priya and I bank with you.",
              "What is my name?",
              "What is an EMI on a home loan? Answer in two sentences."],
)

# ----------------------------------------------------------------------------
#  PART 3 — Open it
# ----------------------------------------------------------------------------
#  This starts a small web server on your own machine and prints a link.
#  Nothing is published to the internet. Ctrl-C in the terminal stops it.
if __name__ == "__main__":                  # only run when started directly
    page.launch()


# ----------------------------------------------------------------------------
#  TRY THIS IN CLASS — in this exact order
# ----------------------------------------------------------------------------
#  1. Send: "My name is Priya and I bank with you."   It answers warmly.
#  2. Send: "What is my name?"                        It has no idea.
#
#  Now look at your screen. Both messages are still sitting there in the
#  transcript. YOU can see the name. The model could not, because nobody
#  sent it. The window remembers. The model never did.
#
#  3. Send: "What is an EMI?" then "Give me an example of that."
#     Watch it answer the second one as if the first was never asked.


# ============================================================================
#  KEY TAKEAWAY
#     An LLM is stateless. Every single call starts from a blank page.
#     Memory is not a feature of the model — it is something the application
#     builds by re-sending the conversation, and pays for every time.
#     The transcript on screen and the messages list in the code are two
#     different things. Only the second one reaches the model.
#     TOMORROW (Day 3) we delete one word from this file — the word that
#     throws the history away — and the clerk starts remembering you.
# ============================================================================

# -> the screen shows a full conversation while the model sees one line
# -> tell it your name, ask for your name, and it cannot tell you
# -> 'history' is handed to us on every call and we deliberately ignore it
# -> memory is something you build and are billed for, not something you get
