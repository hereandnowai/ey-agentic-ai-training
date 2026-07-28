# ============================================================================
#  DAY 2 · 01 — PYTHON FOR JAVA DEVELOPERS
# ============================================================================
#
#  WHY THIS FILE EXISTS
#     You already know how to program. You do not know this syntax. Those are
#     completely different problems, and only the second one is slowing you
#     down. This file fixes it in twenty minutes.
#
#  THE FOUR THINGS THAT WILL TRIP YOU UP
#     1. No braces. INDENTATION decides what is inside what.
#     2. No types. You never write String or int.
#     3. No semicolons. End of line is end of statement.
#     4. No 'new'. You just call the thing.
#
#  EVERY EXAMPLE BELOW SHOWS THE JAVA YOU WOULD HAVE WRITTEN.
#  Read the comment, then the Python. That is the whole lesson.
# ============================================================================

# ----------------------------------------------------------------------------
#  1 — VARIABLES: no types, no semicolons
# ----------------------------------------------------------------------------
#  Java:  String team = "fraud";  int count = 50;  double rate = 8.5;
team = "fraud"                            # Python works out it is text
count = 50                                # ...and that this is a whole number
rate = 8.5                                # ...and that this one has decimals

print("\n1) VARIABLES")
print(f"   {team} / {count} / {rate}")    # f"..." is String.format, but shorter

#  That f before the quote is the single most useful thing in this file.
#  Anything inside {curly braces} gets swapped for its value.


# ----------------------------------------------------------------------------
#  2 — LISTS: an ArrayList without the ceremony
# ----------------------------------------------------------------------------
#  Java:  List<String> teams = new ArrayList<>(List.of("loan", "card"));
teams = ["loan", "card", "fraud"]         # square brackets, and that is it

print("\n2) LISTS")
print(f"   all       : {teams}")
print(f"   first     : {teams[0]}")       # same as Java: index from 0
print(f"   last      : {teams[-1]}")      # NEW: -1 means "from the end"
print(f"   how many  : {len(teams)}")     # len(x), not x.size() or x.length


# ----------------------------------------------------------------------------
#  3 — DICTIONARIES: a HashMap
# ----------------------------------------------------------------------------
#  Java:  Map<String,Integer> counts = new HashMap<>(); counts.put("loan", 50);
counts = {"loan": 50, "card": 50, "fraud": 50}   # curly braces, key: value

print("\n3) DICTIONARIES")
print(f"   look up 'loan' : {counts['loan']}")   # square brackets, not .get()
print(f"   the keys       : {list(counts)}")


# ----------------------------------------------------------------------------
#  4 — LOOPS AND IF: indentation instead of braces
# ----------------------------------------------------------------------------
#  Java:  for (String t : teams) { if (t.equals("fraud")) {...} else {...} }
print("\n4) LOOPS AND IF")
for t in teams:                           # no brackets, no type, ends with :
    if t == "fraud":                      # == compares text just fine here
        print(f"   {t:<8} -> urgent")     # INDENTED, so it is inside the if
    else:
        print(f"   {t:<8} -> normal")     # {t:<8} pads to 8 characters

#  The colon opens a block. The indentation closes it. Get the indentation
#  wrong and the meaning changes — this is the one thing to be careful about.


# ----------------------------------------------------------------------------
#  5 — FUNCTIONS
# ----------------------------------------------------------------------------
#  Java:  public static String route(String message) { ... return ...; }
def route(message):                       # def, a name, brackets, colon
    """Decide which team a message belongs to."""
    if "card" in message:                 # 'in' means contains
        return "card"
    return "loan"                         # no braces to close


print("\n5) FUNCTIONS")
print(f"   'my card is blocked' -> {route('my card is blocked')}")
print(f"   'i need a loan'      -> {route('i need a loan')}")


# ----------------------------------------------------------------------------
#  6 — THE ONE THAT LOOKS ALIEN: list comprehension
# ----------------------------------------------------------------------------
#  Java:  teams.stream().map(String::toUpperCase).collect(toList())
#  You will see this on EVERY page of this course, so learn it now.
#  Read it right to left: FOR each t in teams, give me t.upper()
shouted = [t.upper() for t in teams]

#  With a filter. Java: .filter(t -> t.length() > 4)
long_ones = [t for t in teams if len(t) > 4]

print("\n6) LIST COMPREHENSIONS")
print(f"   upper cased : {shouted}")
print(f"   longer than 4 letters: {long_ones}")


# ----------------------------------------------------------------------------
#  7 — THE ODDS AND ENDS
# ----------------------------------------------------------------------------
print("\n7) SMALL DIFFERENCES THAT CATCH PEOPLE")
print(f"   {'Java':<22}Python")
for java, python in [("null", "None"), ("true / false", "True / False"),
                     ("&&  ||  !", "and  or  not"),
                     ("x.length() / x.size()", "len(x)"),
                     ("new Foo()", "Foo()"),
                     ("// comment", "# comment")]:
    print(f"   {java:<22}{python}")


# ============================================================================
#  KEY TAKEAWAY
#     Indentation is your braces. Colons open blocks. No types, no semicolons,
#     no 'new'. len(x) for size, None for null.
#     If one line ever looks like magic, it is almost certainly a list
#     comprehension — read it right to left and it becomes an ordinary loop.
# ============================================================================

# -> f"..." puts values straight into text and you will use it constantly
# -> teams[-1] counts from the end, which Java cannot do
# -> [x for x in things if ...] is a stream: map and filter in one line
# -> indentation is not style here, it is syntax
