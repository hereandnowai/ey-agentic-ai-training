import os  # lets us read and set environment variables
import pathlib  # lets us find the .env file by its location next to this file

env_file = pathlib.Path(__file__).resolve().parent.parent / ".env"  # the .env file sits in the project root, one level above backend
if env_file.exists():  # only read it if it actually exists
    for line in env_file.read_text(encoding="utf-8").splitlines():  # go through the file line by line
        line = line.strip()  # remove extra spaces at the ends
        if not line or line.startswith("#") or "=" not in line:  # skip blank lines, comment lines and lines that are not NAME=value
            continue  # move on to the next line
        name, value = line.split("=", 1)  # split on the first = sign only
        name = name.strip()  # clean up the name
        value = value.strip()  # clean up the value
        if name and name not in os.environ:  # a value already set in the terminal wins, so only set it if it is missing
            os.environ[name] = value  # make this line of the .env file available as an environment variable

MODEL = os.environ.get("MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")  # the model to use; nvidia/nemotron-3-ultra-550b-a55b:free is NVIDIA's Nemotron 3 Ultra free model, reached through OpenRouter
# MODEL = "openrouter:openrouter/free"  # OpenRouter then picks a free model for each request