import os  # lets us read environment variables like the API key
import sys  # lets the script stop itself with an error message and exit code
import json  # turns the website's text answer into Python data we can read
import urllib.request  # lets Python make web requests without installing anything
import urllib.error  # carries error details when a web request fails


def load_key():  # one small job: find the OpenRouter key or explain why not
    key = os.environ.get("OPENROUTER_API_KEY")  # first try the environment variable
    if not key:  # if it is missing or empty
        env_path = os.path.join(  # build the path to the .env file
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"  # the folder one level above backend
        )
        if os.path.exists(env_path):  # only try to read it if it actually exists
            with open(env_path, "r", encoding="utf-8") as env_file:  # open and read the file
                for line in env_file:  # go through it line by line
                    line = line.strip()  # remove extra spaces
                    if line.startswith("OPENROUTER_API_KEY="):  # find our key's line
                        key = line.split("=", 1)[1].strip()  # take the text after the = sign
    if not key or key == "paste-your-management-key-here":  # still missing, or still the placeholder?
        sys.exit("Put your real OpenRouter management key in the .env file first.")  # stop with the friendly message
    return key  # hand the good key back


def main():  # the rest of the program
    key = load_key()  # get the key (or stop if it is missing)
    request = urllib.request.Request(  # build a request to OpenRouter
        "https://openrouter.ai/api/v1/credits",  # the address of the credits page
        headers={"Authorization": "Bearer " + key},  # tell the site who we are
    )
    try:  # if something goes wrong while contacting the site
        with urllib.request.urlopen(request, timeout=30) as response:  # send the request and wait for the answer
            payload = json.loads(response.read().decode("utf-8"))  # turn the answer's text into Python data
    except urllib.error.HTTPError as error:  # the site answered with an error status code
        body = error.read().decode("utf-8", errors="replace")  # read whatever error text came back
        try:  # the error body may itself contain a nicer message
            body = json.loads(body).get("error", {}).get("message", body)  # pull out that nicer message if it is there
        except (ValueError, AttributeError):  # if the body was not the expected JSON shape
            pass  # just keep the raw error text
        sys.exit(f"OpenRouter error {error.code}: {body}")  # print the status code and the message, then stop
    except urllib.error.URLError as error:  # we could not even reach the site
        sys.exit(f"OpenRouter error (no answer): {error.reason}")  # say so and stop

    data = payload.get("data", {})  # the numbers live inside the "data" part of the answer
    bought = float(data.get("total_credits", 0.0))  # credits bought, in dollars
    used = float(data.get("total_usage", 0.0))  # credits used so far, in dollars
    print(f"Bought: ${bought:.2f}  Used: ${used:.2f}  Left: ${bought - used:.2f}")  # show all three, two decimals


if __name__ == "__main__":  # only run when this file is executed directly
    main()  # start the program