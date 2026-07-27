# ==============================================================================
#  DAY 1 · DATA INGESTION AND PROCESSING · 03 — PRE-PROCESSING
# ==============================================================================
#
#  THE UNGLAMOROUS FILE THAT DECIDES EVERYTHING
#     Surveys of data scientists put this at 60-80% of the actual job. It is
#     nobody's favourite part, and it is the part that decides whether the clever
#     work later produces anything trustworthy.
#     File 02 ended on a cliffhanger: our join lost a row. Somewhere in the data
#     there is a branch that does not match, and nobody would have noticed.
#     Today we find it, fix it, and fix everything else wrong with the file.
#
#  THE FIVE PROBLEMS, IN THE ORDER YOU SHOULD FIX THEM
#     1. DUPLICATES        the same record twice, inflating every count
#     2. INCONSISTENT TEXT "Mumbai", "mumbai", "  mumbai  " treated as three places
#     3. MISSING VALUES    blanks that silently break arithmetic
#     4. WRONG TYPES       numbers stored as text, dates stored as text
#     5. OUTLIERS          values that are real but distort every average
#
#  WHY THE ORDER MATTERS
#     Deduplicate BEFORE you compute anything, or your counts are already wrong.
#     Standardise text BEFORE you group or join, or you split one group into
#     three. Fix types BEFORE you do arithmetic, or "12" + "5" gives you "125".
#
#  THE RULE THAT KEEPS YOU HONEST
#     Never clean silently. Count what you changed and print it. A pipeline that
#     quietly drops 40% of its rows looks exactly like one that works.
#
#  ABOUT THIS FILE
#     We take the real complaints file, find every one of these five problems,
#     fix them one at a time while counting the damage, and confirm at the end
#     that the join from file 02 now works perfectly.
# ==============================================================================

import pathlib                                         # a tidy way to build file paths

import pandas as pd                                    # the spreadsheet-in-code library
from observability import observe, status, trace_url   # our one-line tracing helper

DATA = pathlib.Path(__file__).parent / "data"          # the folder holding our data

pd.set_option("display.width", 100)                    # let tables use the full terminal width

print("\n0) OBSERVABILITY")                            # heading
print("   ", status())                                 # is tracing on?


# ------------------------------------------------------------------------------
#  PART 1 — Survey the damage before touching anything
# ------------------------------------------------------------------------------
print("\n1) WHAT IS WRONG WITH THIS DATA?")            # heading

with observe("load raw complaints") as step:           # record the load
    raw = pd.read_csv(DATA / "complaints.csv")         # the untouched file
    step.result(rows=len(raw))                         # how much arrived

df = raw.copy()                                        # work on a copy, always keep the original
starting_rows = len(df)                                # remember where we began

print(f"   rows: {starting_rows}")                     # the size

print("\n   missing values per column:")               # problem 3
missing = df.isna().sum()                              # count blanks in each column
for column, count in missing.items():                  # go through each column
    if count:                                          # only mention columns that have blanks
        print(f"      {column:<16}{count} missing ({count / len(df):.0%})")   # show how many

print(f"\n   exact duplicate rows: {df.duplicated().sum()}")   # problem 1

print("\n   distinct values in 'branch' (watch carefully):")   # problem 2
for value, count in df["branch"].value_counts().items():   # count each distinct spelling
    print(f"      {repr(value):<16}{count}")           # repr() reveals hidden spaces

print("\n   distinct values in 'category':")           # problem 2 again
print(f"      {sorted(df['category'].unique())}")      # note the inconsistent capital

print("\n   >> repr() is the trick here. Printed plainly, 'mumbai  ' and 'Mumbai'")   # a practical tip
print("      look almost identical. repr() shows the quotes and the spaces.")         # why it helps


# ------------------------------------------------------------------------------
#  PART 2 — Remove duplicates
# ------------------------------------------------------------------------------
print("\n2) REMOVING DUPLICATES")                      # heading

with observe("drop duplicate rows") as step:           # record the step
    before = len(df)                                   # count before
    df = df.drop_duplicates()                          # remove exact repeats
    removed = before - len(df)                         # how many went
    step.result(removed=removed, remaining=len(df))    # record the damage

print(f"   removed {removed} duplicate rows, {len(df)} remain")   # report it

with observe("check duplicate ticket ids") as step:    # a second, subtler check
    dupe_ids = int(df["ticket_id"].duplicated().sum())   # same ticket, different content?
    step.result(duplicate_ids=dupe_ids)                # record it

print(f"   duplicate ticket_ids remaining: {dupe_ids}")   # the answer
print("\n   >> Two different checks. drop_duplicates() catches identical ROWS.")   # the distinction
print("      A repeated ticket_id with different content is a different problem,")   # the subtler case
print("      and usually a worse one — it means two versions of one truth.")          # why it matters


# ------------------------------------------------------------------------------
#  PART 3 — Standardise text
# ------------------------------------------------------------------------------
print("\n3) STANDARDISING TEXT")                       # heading

with observe("standardise text columns") as step:      # record the step
    branches_before = df["branch"].nunique()           # how many distinct branches before
    categories_before = df["category"].nunique()       # and categories

    df["branch"] = df["branch"].str.strip().str.title()      # trim spaces, then Title Case
    df["category"] = df["category"].str.strip().str.lower()  # trim spaces, then lower case

    step.result(                                       # record what merged
        branches_before=branches_before, branches_after=df["branch"].nunique(),
        categories_before=categories_before, categories_after=df["category"].nunique(),
    )

print(f"   branches  : {branches_before} distinct -> {df['branch'].nunique()} distinct")   # the merge
print(f"   categories: {categories_before} distinct -> {df['category'].nunique()} distinct")   # same

print(f"\n   branches now: {sorted(df['branch'].unique())}")   # the cleaned list
print(f"   categories now: {sorted(df['category'].unique())}")   # the cleaned list

print("\n   >> THERE IT IS. '  mumbai  ' and 'Mumbai' were two different branches")   # the cliffhanger resolved
print("      to the computer, which is exactly why file 02's join lost a row.")        # the cause
print("   >> .str.strip() removes surrounding spaces; .str.title() and .str.lower()")   # what we used
print("      force consistent capitalisation. Two lines, one whole class of bug.")      # the payoff


# ------------------------------------------------------------------------------
#  PART 4 — Handle missing values
# ------------------------------------------------------------------------------
#  There is no universally right answer here. There are three options and the
#  correct one depends on the column and on what you will do next.
# ------------------------------------------------------------------------------
print("\n4) HANDLING MISSING VALUES")                  # heading

print("   THE THREE OPTIONS")                          # lay out the choices
print("     DROP    remove the row. Safe, but you lose everything else in it.")   # option 1
print("     FILL    substitute a sensible value. Keeps the row, invents data.")    # option 2
print("     FLAG    keep it blank and record that it was missing. Most honest.")   # option 3

with observe("handle missing days_open") as step:      # a numeric column
    missing_days = int(df["days_open"].isna().sum())   # how many are blank
    median_days = df["days_open"].median()             # a typical value
    df["days_open"] = df["days_open"].fillna(median_days)   # fill blanks with the median
    df["days_open"] = df["days_open"].astype(int)      # and make it a whole number again
    step.result(filled=missing_days, fill_value=float(median_days))   # record what we did

print(f"\n   days_open: {missing_days} missing, filled with the median ({median_days:.0f} days)")   # report
print("      why the median and not the mean? Because one 400-day complaint")   # explain the choice
print("      would drag the mean upwards. The median ignores extremes.")         # the reasoning

with observe("flag missing satisfaction") as step:     # a column where filling would be wrong
    missing_satisfaction = int(df["satisfaction"].isna().sum())   # how many are blank
    df["satisfaction_given"] = df["satisfaction"].notna()   # record WHETHER we have a score
    step.result(missing=missing_satisfaction)          # record it

print(f"\n   satisfaction: {missing_satisfaction} missing ({missing_satisfaction / len(df):.0%}) — NOT filled")   # report
print("      Inventing a satisfaction score would be fabricating customer")   # why filling is wrong here
print("      opinion. We add a 'satisfaction_given' column instead, so later")   # what we did
print("      analysis can honestly exclude them.")                               # the honest approach

print("\n   >> THE JUDGEMENT: fill a measurement, never fabricate an opinion.")   # the rule of thumb
print("      Filling days_open is a reasonable estimate. Filling satisfaction")   # the contrast
print("      would put words in a customer's mouth, and in a regulated industry")  # the FS angle
print("      that is not a technical decision, it is a compliance one.")           # why it escalates


# ------------------------------------------------------------------------------
#  PART 5 — Fix the types
# ------------------------------------------------------------------------------
print("\n5) FIXING DATA TYPES")                        # heading

print("   types as loaded from the CSV:")              # what pandas guessed
print(f"      opened_on : {df['opened_on'].dtype}   <- a DATE stored as text")   # the problem
print(f"      days_open : {df['days_open'].dtype}")    # this one is fine now

with observe("convert dates") as step:                 # record the conversion
    df["opened_on"] = pd.to_datetime(df["opened_on"])  # turn the text into real dates
    step.result(dtype=str(df["opened_on"].dtype),      # record the new type
                earliest=str(df["opened_on"].min().date()),   # and the range
                latest=str(df["opened_on"].max().date()))

print(f"\n   after conversion: {df['opened_on'].dtype}")   # the fixed type
print(f"   date range: {df['opened_on'].min().date()} to {df['opened_on'].max().date()}")   # the span

print("\n   what real dates unlock:")                  # why it was worth doing
df["month"] = df["opened_on"].dt.month_name()          # extract the month name
print(df["month"].value_counts().head(3))              # complaints per month

print("\n   >> As TEXT, '2026-03-15' cannot be compared, sorted by, or grouped")   # the limitation
print("      into months. As a DATE, all of that is one line. Always convert.")     # the payoff


# ------------------------------------------------------------------------------
#  PART 6 — Look for outliers
# ------------------------------------------------------------------------------
print("\n6) SPOTTING OUTLIERS")                        # heading

with observe("check for outliers", column="days_open") as step:   # record the check
    q1 = df["days_open"].quantile(0.25)                # the 25th percentile
    q3 = df["days_open"].quantile(0.75)                # the 75th percentile
    gap = q3 - q1                                      # the interquartile range
    upper = q3 + 1.5 * gap                             # the standard "unusually high" threshold
    outliers = df[df["days_open"] > upper]             # rows above it
    step.result(threshold=float(upper), found=len(outliers))   # record the finding

print(f"   most complaints sit between {q1:.0f} and {q3:.0f} days")   # the normal range
print(f"   anything above {upper:.0f} days counts as unusual")        # the threshold
print(f"   found {len(outliers)} unusually old complaints")           # the count

if len(outliers):                                      # if there are any, show a few
    print("\n   the oldest:")                          # heading
    print(outliers.nlargest(3, "days_open")[["ticket_id", "branch", "category", "days_open"]])

print("\n   >> An outlier is not automatically an error. A 45-day-old fraud case")   # the crucial nuance
print("      is not bad data — it is the most important row in the file.")           # why deleting is wrong
print("   >> INVESTIGATE outliers. Do not reflexively delete them.")                 # the rule


# ------------------------------------------------------------------------------
#  PART 7 — The cleaning report, and proof it worked
# ------------------------------------------------------------------------------
print("\n7) THE CLEANING REPORT")                      # heading

print(f"   {'STAGE':<34}{'ROWS'}")                     # column titles
print("   " + "-" * 44)                                # a divider line
print(f"   {'loaded from file':<34}{starting_rows}")   # where we started
print(f"   {'after removing duplicates':<34}{len(df)}")   # after cleaning
print(f"\n   rows lost: {starting_rows - len(df)} ({(starting_rows - len(df)) / starting_rows:.1%})")   # the damage

with observe("verify the join now works") as step:     # the proof
    branches = pd.read_json(DATA / "branches.json")    # the branch reference file
    joined = df.merge(branches, on="branch", how="left")   # the same join as file 02
    unmatched = int(joined["region"].isna().sum())     # did anything fail this time?
    step.result(unmatched=unmatched)                   # record it

print(f"\n   THE PROOF: re-running file 02's join on the CLEANED data")   # the payoff
print(f"      unmatched rows before cleaning: 1")      # what we had
print(f"      unmatched rows after cleaning : {unmatched}")   # what we have now
print("      >> The lost row is back. Two lines of text cleaning recovered it.")   # the result

link = trace_url()                                     # the trace for this run
if link:                                               # tracing was on
    print(f"\n   every cleaning step was recorded: {link}")   # show the link
    print("   That record is your evidence of what was changed and why —")   # why it matters here
    print("   which in a regulated industry is not optional.")                # the FS angle


# ==============================================================================
#  KEY TAKEAWAY
#     Cleaning is most of the work, and it decides whether everything downstream
#     is trustworthy. Fix problems in this order:
#       duplicates -> text consistency -> missing values -> types -> outliers
#     COUNT AND REPORT EVERY CHANGE. Silent cleaning hides bugs; a pipeline that
#     drops 40% of its rows looks identical to one that works.
#     THE JUDGEMENT CALLS
#       fill a measurement (days_open, with the median, not the mean)
#       never fabricate an opinion (satisfaction) — flag it instead
#       investigate outliers, do not delete them
#     We proved it end to end: two lines of text standardisation recovered the
#     row that file 02's join silently lost.
#     NEXT: file 04 puts topic 1 and topic 2 together — real data, cleaned here,
#     then embedded and clustered to find the themes hiding inside it.
# ==============================================================================

# -> the raw file has duplicates, blank values, and "  mumbai  "
# -> standardising text merges the stray branch back into Mumbai
# -> days_open is filled with the median; satisfaction is flagged, never invented
# -> dates become real dates, unlocking grouping by month
# -> the join that lost a row in file 02 now matches every row
