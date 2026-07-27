# ==============================================================================
#  DAY 1 · DATA INGESTION AND PROCESSING · 02 — DATA SOURCES AND VAULTS
# ==============================================================================
#
#  FILE 01 CHEATED
#     We typed the data straight into the script. Nobody does that in real work.
#     Real data lives in files, databases and APIs — and the credentials needed to
#     reach it live somewhere else entirely, under lock and key.
#     This file covers both halves: where DATA comes from, and where SECRETS live.
#
#  THE DATA SOURCES YOU WILL ACTUALLY MEET
#     CSV        the universal export format. Everything can produce one.
#     JSON       nested data, and what almost every API returns.
#     TEXT       policies, contracts, emails — the raw material for RAG on Day 5.
#     EXCEL      how the business actually sends you things.
#     DATABASE   where the real system of record lives.
#     APIs       live data, fetched over the network.
#     Pandas reads all of these with one line each, and they all become the same
#     DataFrame — which is why pandas is the front door to everything.
#
#  WHAT IS A "VAULT"?
#     A vault is a locked box for SECRETS: API keys, database passwords,
#     certificates. The rule it exists to enforce is simple and absolute:
#
#         Credentials never appear in code, and never enter version control.
#
#     Why it matters more than it sounds: code gets committed, shared, screen-
#     shared in training sessions, and pasted into chat tools. A password in a
#     source file will eventually escape. Scanners crawl public repositories
#     looking for exactly this, and a leaked key can be abused within minutes.
#
#     THE LADDER OF SECRET STORAGE, worst to best:
#       1. hard-coded in the file          never do this
#       2. a .env file, gitignored          fine for local development (we use this)
#       3. environment variables in CI      fine for automated pipelines
#       4. a managed vault                  the standard for production
#          (Azure Key Vault, AWS Secrets Manager, HashiCorp Vault)
#     Levels 3 and 4 add rotation, access logging and per-team permissions —
#     which is what an auditor will ask about in a bank.
#
#  ABOUT THIS FILE
#     We load the same complaints data from CSV, JSON and a text file, join two
#     sources together, then demonstrate the secrets rule using the .env file
#     this course already uses — including what a leaked key actually looks like.
# ==============================================================================

import json                                            # for reading JSON files by hand
import os                                              # lets us read settings from the environment
import pathlib                                         # a tidy way to build file paths

import pandas as pd                                    # the spreadsheet-in-code library
from dotenv import load_dotenv                         # reads the hidden .env file
from observability import observe, status, trace_url   # our one-line tracing helper

load_dotenv()                                          # load the secrets into the environment

DATA = pathlib.Path(__file__).parent / "data"          # the folder next to this file holding our data

pd.set_option("display.width", 100)                    # let tables use the full terminal width
pd.set_option("display.max_columns", 20)               # do not hide columns

print("\n0) OBSERVABILITY")                            # heading
print("   ", status())                                 # is tracing on?


# ------------------------------------------------------------------------------
#  PART 1 — Reading a CSV
# ------------------------------------------------------------------------------
print("\n1) READING A CSV FILE")                       # heading

with observe("load complaints csv", path="data/complaints.csv") as step:   # record this step
    complaints = pd.read_csv(DATA / "complaints.csv")  # one line reads the whole file
    step.result(rows=len(complaints), columns=list(complaints.columns))   # record what arrived

print(f"   loaded {len(complaints)} rows and {len(complaints.columns)} columns")   # the size
print(f"   columns: {list(complaints.columns)}")       # what we got
print("\n   the first three rows:")                    # a peek at the content
print(complaints[["ticket_id", "branch", "category", "days_open"]].head(3))   # a few columns

print("\n   >> One line, and a file on disk is now a table you can work with.")   # the point
print("   >> read_csv handles quoting, encodings and separators for you — all")   # what it saves you
print("      the fiddly parts of parsing text files.")                            # stated plainly


# ------------------------------------------------------------------------------
#  PART 2 — Reading JSON
# ------------------------------------------------------------------------------
print("\n2) READING A JSON FILE")                      # heading

with observe("load branches json", path="data/branches.json") as step:   # record this step
    branches = pd.read_json(DATA / "branches.json")    # pandas reads JSON directly too
    step.result(rows=len(branches))                    # record what arrived

print(branches)                                        # show the whole small table

print("\n   the same file read as plain Python, to show what JSON really is:")   # demystify JSON
with open(DATA / "branches.json") as f:                # open the file normally
    raw = json.load(f)                                 # turn the text into Python lists and dictionaries
print(f"      it is a list of {len(raw)} dictionaries; the first is:")   # describe the structure
print(f"      {raw[0]}")                               # show one entry

print("\n   >> JSON is how nearly every API answers. From Day 4 onwards, every")   # why JSON matters here
print("      LLM response you receive will arrive as JSON.")                        # the forward link


# ------------------------------------------------------------------------------
#  PART 3 — Reading plain text
# ------------------------------------------------------------------------------
print("\n3) READING A TEXT FILE")                      # heading

with observe("load policy notes", path="data/policy_notes.txt") as step:   # record this step
    policy = (DATA / "policy_notes.txt").read_text()   # read the whole file as one string
    step.result(characters=len(policy), lines=len(policy.strip().split("\n")))   # record its size

print(f"   {len(policy)} characters, {len(policy.strip().split(chr(10)))} lines:")   # the size
for line in policy.strip().split("\n"):                # show each rule
    print(f"      {line}")                             # print it

print("\n   >> Unstructured text like this is the raw material for RAG. On Day 5")   # the forward link
print("      we will chunk it, embed it, and make it searchable by meaning.")        # what we will do


# ------------------------------------------------------------------------------
#  PART 4 — Joining two sources together
# ------------------------------------------------------------------------------
#  Data almost never arrives in one place. The complaints know the branch NAME;
#  the branches file knows its region and manager. Joining them gives you
#  something neither file could answer alone.
# ------------------------------------------------------------------------------
print("\n4) JOINING TWO SOURCES")                      # heading

with observe("join complaints with branches", join_key="branch") as step:   # record the join
    combined = complaints.merge(branches, on="branch", how="left")   # match rows by branch name
    unmatched = int(combined["region"].isna().sum())   # any complaints whose branch was not found?
    step.result(rows=len(combined), unmatched=unmatched)   # record the outcome

print(f"   complaints: {len(complaints)} rows, branches: {len(branches)} rows")   # the inputs
print(f"   after joining: {len(combined)} rows, {len(combined.columns)} columns")   # the result
print(f"   complaints whose branch was not found: {unmatched}")   # the data-quality check

print("\n   now we can answer a question neither file could alone:")   # what the join unlocked
print(combined.groupby("region")["ticket_id"].count().sort_values(ascending=False))   # complaints per region

print("\n   >> ALWAYS check for unmatched rows after a join. A silent mismatch —")   # a critical habit
print("      'Mumbai' versus 'mumbai ' — quietly drops data, and nobody notices")    # how it goes wrong
print("      until the numbers are wrong in a report. File 03 fixes exactly that.")   # the forward link


# ------------------------------------------------------------------------------
#  PART 5 — Other sources, in one line each
# ------------------------------------------------------------------------------
print("\n5) THE OTHER SOURCES YOU WILL MEET")          # heading

examples = [                                           # the one-liner for each source
    ("Excel", "pd.read_excel('report.xlsx', sheet_name='Q1')"),
    ("Database", "pd.read_sql('SELECT * FROM complaints', connection)"),
    ("API / web", "pd.read_json('https://api.example.com/complaints')"),
    ("Parquet", "pd.read_parquet('complaints.parquet')"),
    ("Clipboard", "pd.read_clipboard()"),
]

for name, code in examples:                            # show each
    print(f"   {name:<12}{code}")                      # the source and the line that reads it

print("\n   >> Every one returns the same DataFrame. Learn the DataFrame once and")   # the payoff
print("      the source stops mattering — which is the real reason pandas won.")      # why it dominates


# ------------------------------------------------------------------------------
#  PART 6 — VAULTS: where the secrets live
# ------------------------------------------------------------------------------
print("\n6) SECRETS AND VAULTS")                       # heading

print("   THE RULE: a credential never appears in code and never gets committed.\n")   # the whole rule

print("   WRONG — and this is not a hypothetical, it happens constantly:")   # the anti-pattern
print("      api_key = \"sk-or-v1-PUT-A-REAL-KEY-HERE\"   # <- now in git forever")   # what people do
print("      Even deleting it later does not help: git keeps every old version.")   # why it is permanent

print("\n   RIGHT — read it from the environment at run time:")   # the correct pattern
print("      from dotenv import load_dotenv")          # the import
print("      load_dotenv()")                           # load the file
print("      api_key = os.environ['OPENROUTER_API_KEY']")   # read the value

print("\n   what this project actually has:")          # show our real setup
secrets_to_check = [                                   # the keys this course uses
    ("OPENROUTER_API_KEY", "the LLM provider, from Day 3"),
    ("LANGFUSE_PUBLIC_KEY", "observability, from today"),
    ("LANGFUSE_SECRET_KEY", "observability, from today"),
]

for name, purpose in secrets_to_check:                 # check each without ever revealing it
    value = os.environ.get(name, "")                   # read it
    if value:                                          # it is present
        shown = f"{value[:8]}...{value[-4:]}"          # show only the ends, never the middle
        print(f"      {name:<22}found  ({shown})   {purpose}")   # confirm it exists, safely
    else:                                              # not set
        print(f"      {name:<22}not set                          {purpose}")   # say so

print("\n   >> Notice we printed only the first 8 and last 4 characters. Never")   # a real habit
print("      print a whole key, not even in a debug line — logs get shared.")      # why it matters
print("      Our observability helper follows the same rule.")                     # consistency

print("\n   HOW THE .env FILE IS PROTECTED HERE")      # show the machinery
gitignore = pathlib.Path(__file__).resolve().parents[2] / ".gitignore"   # the project's ignore file
if gitignore.exists():                                 # it should
    protected = [line.strip() for line in gitignore.read_text().split("\n")   # find the relevant rules
                 if line.strip() in (".env", "*.key", "*.pem", "secrets/")]
    print(f"      .gitignore blocks: {protected}")     # show what is blocked
    print("      and .env.example IS committed — it lists the variable NAMES with")   # the companion file
    print("      placeholder values, so a new joiner knows what to set.")             # why that is useful

print("\n   MOVING UP THE LADDER IN PRODUCTION")       # what a bank actually does
print("      A .env file is right for a laptop. In production a bank uses a")   # the distinction
print("      managed vault — Azure Key Vault, AWS Secrets Manager, HashiCorp")   # the tools
print("      Vault — which adds three things a file cannot give you:")           # what you gain
print("        ROTATION       change a key everywhere without a redeploy")       # first benefit
print("        ACCESS LOGS    who read which secret, and when")                  # second benefit
print("        PERMISSIONS    this service may read this one secret only")       # third benefit
print("      >> Those three are exactly what an auditor asks about.")            # why it matters in FS


# ------------------------------------------------------------------------------
#  PART 7 — The trace
# ------------------------------------------------------------------------------
print("\n7) WHAT THIS LESSON RECORDED")                # heading
link = trace_url()                                     # the link to this run
if link:                                               # tracing was on
    print(f"   {link}")                                # show it
    print("   Each load step recorded which file it read and how many rows came")   # what is in there
    print("   back — which is exactly what you want when a pipeline silently")       # why it is useful
    print("   loads 0 rows at 3am.")                                                 # a real scenario
else:                                                  # tracing was off
    print("   tracing is off, so nothing was recorded.")   # say so


# ==============================================================================
#  KEY TAKEAWAY
#     Pandas reads CSV, JSON, Excel, SQL, Parquet and APIs with one line each,
#     and they all become the same DataFrame. Learn the DataFrame, not the format.
#     Joining sources answers questions no single file can — but always check for
#     unmatched rows, because a silent mismatch quietly loses data.
#     VAULTS: credentials never live in code and never enter version control.
#     The ladder is hard-coded (never) -> .env (local) -> CI variables ->
#     managed vault (production, giving rotation, access logs and permissions).
#     Print at most the first and last few characters of a key. Never the whole one.
#     NEXT: file 03 cleans the mess this real data contains — missing values,
#     duplicates, and the "mumbai " that silently broke our join.
# ==============================================================================

# -> a 122-row CSV, a JSON file and a text file all load in one line each
# -> joining complaints to branches lets us count complaints per region
# -> the join reports how many rows failed to match, rather than hiding it
# -> secrets are read from the environment and printed only as masked fragments
