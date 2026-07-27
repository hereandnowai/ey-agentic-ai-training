# ==============================================================================
#  DAY 1 · DATA INGESTION AND PROCESSING · 01 — INTRODUCTION TO PANDAS
# ==============================================================================
#
#  WHERE WE ARE
#     Topic 1 taught the NLP techniques — tokenizing, embeddings, classification.
#     Every one of them worked on a handful of sentences typed into the file.
#     Real work does not arrive that way. It arrives as a file with 50,000 rows,
#     three columns you do not need, missing values, and dates in four formats.
#     This topic is about getting from THAT to something you can actually use.
#
#  WHAT IS PANDAS?
#     A spreadsheet you drive with code.
#     Its main object is the DATAFRAME: rows and columns, exactly like a sheet in
#     Excel. The difference is that instead of clicking, you write one line — and
#     that line works identically on 50 rows or 5 million, and it is repeatable
#     tomorrow, which a spreadsheet full of manual edits never is.
#
#  WHY IT MATTERS HERE
#     Every later day starts with data. The RAG pipeline on Day 5 begins with
#     loading documents. The capstone on Day 10 begins with bank statements.
#     Pandas is the front door to all of it.
#
#  ABOUT THIS FILE
#     We build a DataFrame of customer complaints, learn the handful of
#     operations that cover most real work — looking, selecting, filtering,
#     grouping — and add a new column. Along the way we introduce OBSERVABILITY,
#     which we will use in every lesson from here on.
# ==============================================================================

import pandas as pd                                    # the spreadsheet-in-code library
from observability import observe, status, trace_url   # our tiny tracing helper (one line to use)

pd.set_option("display.width", 100)                    # let tables use the full terminal width
pd.set_option("display.max_columns", 20)               # do not hide columns


# ------------------------------------------------------------------------------
#  PART 0 — A word about observability, which starts today
# ------------------------------------------------------------------------------
#  From this file onwards, the interesting steps of every lesson are RECORDED —
#  what went in, what came out, how long it took. You view them in Langfuse.
#
#  Why bother on Day 1, when the code is ten lines you can read at a glance?
#  Because by Day 8 you will be running agents that call other agents that call
#  tools, and reading the code will no longer tell you what happened. The habit
#  is easier to build now than to retrofit later. It costs one line per step.
#
#  If it is switched off, or the network is down, every lesson runs exactly the
#  same way — just untraced. It can never break your work.
# ------------------------------------------------------------------------------
print("\n0) OBSERVABILITY")                            # heading
print("   ", status())                                 # tell the reader whether tracing is on


# ------------------------------------------------------------------------------
#  PART 1 — Creating a DataFrame
# ------------------------------------------------------------------------------
print("\n1) CREATING A DATAFRAME")                     # heading

with observe("build the complaints dataframe") as step:   # <- one line, and this step is recorded
    complaints = pd.DataFrame({                        # a DataFrame is built from named columns
        "ticket_id": ["T-1001", "T-1002", "T-1003", "T-1004", "T-1005",
                      "T-1006", "T-1007", "T-1008"],
        "channel": ["email", "phone", "app", "email", "app",
                    "phone", "email", "app"],
        "category": ["loan", "card", "fraud", "loan", "card",
                     "fraud", "loan", "fraud"],
        "branch": ["Mumbai", "Chennai", "Mumbai", "Pune", "Chennai",
                   "Mumbai", "Pune", "Chennai"],
        "days_open": [3, 12, 1, 7, 21, 2, 5, 30],
        "message": [
            "my loan application is still pending approval",
            "the annual fee on my card is too high",
            "someone made an unauthorised transaction",
            "the EMI was debited twice this month",
            "please increase my credit card limit",
            "I received a suspicious call asking for my OTP",
            "what documents are needed for a business loan",
            "there are unknown charges on my statement",
        ],
    })
    step.result(rows=len(complaints), columns=list(complaints.columns))   # record what we produced

print(complaints)                                      # print the whole table
print("\n   >> That is a DataFrame: rows, named columns, and an index (0-7) down")   # what we are looking at
print("      the left that pandas added automatically.")   # explain the index


# ------------------------------------------------------------------------------
#  PART 2 — The first four things you always do
# ------------------------------------------------------------------------------
print("\n2) LOOKING AT UNFAMILIAR DATA")               # heading

print("   .shape  — how big is it? (rows, columns)")   # the first question
print(f"      {complaints.shape}")                     # the answer

print("\n   .head(3) — show me the first few rows")    # the second question
print(complaints[["ticket_id", "category", "days_open"]].head(3))   # a few columns for readability

print("\n   .dtypes — what TYPE is each column?")      # the third question
print(complaints.dtypes)                               # object means text; int64 means whole numbers
print("      'object' means text. 'int64' means whole numbers.")   # decode the jargon

print("\n   .describe() — summarise the number columns")   # the fourth question
print(complaints[["days_open"]].describe())            # count, mean, min, max and quartiles

print("\n   >> These four lines are the first thing to run on ANY new dataset.")   # the habit to build
print("      They take ten seconds and tell you what you are dealing with.")       # why it is worth it


# ------------------------------------------------------------------------------
#  PART 3 — Selecting what you want
# ------------------------------------------------------------------------------
print("\n3) SELECTING COLUMNS AND ROWS")               # heading

print("   one column (this is called a Series):")      # selecting a single column
print(f"      {list(complaints['category'])}")         # show its values

print("\n   several columns (note the DOUBLE brackets):")   # selecting multiple columns
print(complaints[["ticket_id", "category"]].head(3))   # the inner brackets are a list of names

print("\n   one row by position, using .iloc:")        # selecting by row number
print(f"      ticket {complaints.iloc[2]['ticket_id']} "   # the third row (counting from 0)
      f"is about {complaints.iloc[2]['category']}")    # and its category

print("\n   >> A common beginner trip-up: complaints['category'] gives one")   # explain the bracket rule
print("      column, but complaints[['a','b']] needs a LIST inside, hence the")  # why double brackets
print("      double brackets.")                                                  # stated plainly


# ------------------------------------------------------------------------------
#  PART 4 — Filtering: the operation you will use most
# ------------------------------------------------------------------------------
print("\n4) FILTERING ROWS")                           # heading

with observe("filter to overdue complaints", threshold_days=7) as step:   # record this step
    overdue = complaints[complaints["days_open"] > 7]   # keep only rows where the condition is true
    step.result(matched=len(overdue), ticket_ids=list(overdue["ticket_id"]))   # what we found

print("   complaints open longer than 7 days:")        # what we asked for
print(overdue[["ticket_id", "category", "branch", "days_open"]])   # show the result

print("\n   HOW THAT WORKS — the condition alone produces true/false per row:")   # demystify the syntax
print(f"      {list(complaints['days_open'] > 7)}")    # show the mask of True/False
print("   Passing that list back into the DataFrame keeps only the True rows.")   # the mechanism

with observe("filter fraud in Chennai") as step:       # a second, combined filter
    combined = complaints[                             # two conditions joined together
        (complaints["category"] == "fraud")            # must be a fraud case
        & (complaints["branch"] == "Chennai")          # AND at the Chennai branch
    ]
    step.result(matched=len(combined))                 # record how many matched

print("\n   fraud cases at the Chennai branch:")       # the combined filter
print(combined[["ticket_id", "category", "branch"]])   # show the result
print("\n   >> Use & for AND and | for OR, and wrap each condition in brackets.")   # the syntax rule
print("      Python's normal 'and'/'or' do NOT work here — a classic first bug.")   # a real gotcha


# ------------------------------------------------------------------------------
#  PART 5 — Grouping: turning rows into insight
# ------------------------------------------------------------------------------
print("\n5) GROUPING AND COUNTING")                    # heading

with observe("summarise complaints by category") as step:   # record the analysis step
    by_category = complaints.groupby("category").agg(   # split into groups, then summarise each
        complaints=("ticket_id", "count"),             # how many tickets in this category
        average_days_open=("days_open", "mean"),       # and their average age
    ).round(1)                                         # tidy the decimals
    step.result(summary=by_category.to_dict())         # record the finished summary

print("   complaints by category:")                    # what we computed
print(by_category)                                     # show the table

print("\n   complaints by branch:")                    # a second grouping
print(complaints.groupby("branch")["ticket_id"].count())   # a simpler one-line count

print("\n   >> GROUPBY is 'split, apply, combine': split the rows into groups,")   # explain the pattern
print("      apply a calculation to each group, combine the answers into a table.")  # the three stages
print("   >> This is the same idea as a pivot table in Excel.")   # a familiar comparison


# ------------------------------------------------------------------------------
#  PART 6 — Adding a column
# ------------------------------------------------------------------------------
print("\n6) ADDING A NEW COLUMN")                      # heading

with observe("add priority column") as step:           # record it
    complaints["priority"] = complaints["days_open"].apply(   # build a new column from an existing one
        lambda days: "urgent" if days > 14 else "normal" if days > 5 else "low"   # a rule per row
    )
    step.result(counts=complaints["priority"].value_counts().to_dict())   # record the breakdown

print(complaints[["ticket_id", "category", "days_open", "priority"]])   # show the new column

print("\n   how many of each priority:")              # a quick summary
print(complaints["priority"].value_counts())          # count each distinct value

print("\n   >> .apply() runs a function on every row of a column. It is the")   # what apply does
print("      workhorse for turning raw data into something a model can use.")   # why it matters


# ------------------------------------------------------------------------------
#  PART 7 — Where the trace went
# ------------------------------------------------------------------------------
print("\n7) SEEING WHAT THIS LESSON JUST DID")         # heading

link = trace_url()                                     # the link to this run's recording
if link:                                               # if tracing was on
    print("   every observed step above was recorded. View them here:")   # tell the reader
    print(f"   {link}")                                # the shareable link
    print("\n   In Langfuse you will see each step with its inputs, outputs and")   # what they will find
    print("   how long it took. Try changing the filter threshold and re-running,")  # an exercise
    print("   then compare the two runs side by side.")                              # why that is useful
else:                                                  # tracing was off or unavailable
    print("   tracing is off, so nothing was recorded.")   # say so plainly
    print("   Set OBSERVABILITY_ENABLED=true in .env and add your Langfuse keys.")   # how to enable it

print("\n   >> Notice how little this cost: one import, and one 'with' line")   # the cost of the habit
print("      around each step worth recording. That is the whole overhead.")     # keep it in proportion


# ==============================================================================
#  KEY TAKEAWAY
#     A DataFrame is a spreadsheet you drive with code — repeatable, and the same
#     line works on 8 rows or 8 million.
#     THE OPERATIONS THAT COVER MOST REAL WORK
#       .shape .head() .dtypes .describe()   understand what you have
#       df["col"] and df[["a","b"]]          select
#       df[df["x"] > 7]                      filter  (use & and |, not and/or)
#       df.groupby(...).agg(...)             summarise
#       df["new"] = df["old"].apply(...)     derive
#     OBSERVABILITY starts here and continues for the rest of the course. One
#     import, one "with" line per step. It never breaks a lesson if it fails.
#     NEXT: file 02 loads data from real files instead of typing it in.
# ==============================================================================

# -> a DataFrame of 8 complaints is built and inspected four ways
# -> filtering keeps 3 complaints open longer than 7 days
# -> grouping produces complaint counts and average age per category
# -> a priority column is derived from days_open
# -> each observed step is recorded and linked at the end
