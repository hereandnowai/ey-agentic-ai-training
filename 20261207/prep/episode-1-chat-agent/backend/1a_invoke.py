from dotenv import load_dotenv  # reads the .env file so the API key becomes available (comes with LangChain)
from langchain.chat_models import init_chat_model  # the one tool that builds a chat model from a name
from settings import MODEL  # the model name we set up in settings.py (loads the .env file too)

load_dotenv()  # make sure the OpenRouter key from .env is in the environment before we call the model

model = init_chat_model(MODEL, model_provider="openrouter", temperature=0.5)  # build the model; model_provider tells LangChain to reach it through OpenRouter; temperature 0 means the answer is always the same, a higher number means more varied answers

question = "Why do parrots talk? Answer in one sentence."  # the question we ask the model
answer = model.invoke(question)  # invoke sends one question and waits for the whole answer
print("INVOKE:", answer.text)  # show the plain text of the answer