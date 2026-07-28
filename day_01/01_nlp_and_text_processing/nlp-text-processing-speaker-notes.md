# Speaker Notes — NLP & Text Processing

Verbatim delivery script for [nlp-text-processing-explained.html](nlp-text-processing-explained.html)
· Day 1, Topic 1 · EY FS_ITT Agentic AI programme

**Runtime** ≈ 48 minutes at a comfortable pace, leaving roughly 3 hours 10 for the
live code walkthrough of files `01`–`18` in this folder.

**Navigation** ← / → or Space to advance · **G** overview grid · **F** fullscreen ·
Home / End to jump.

---

### How to use this document

Everything under **SAY** is written to be read aloud as-is. It is not a summary of
the slide — it is the slide's soundtrack. Read it at a normal speaking pace and
the animation will keep up with you.

**ON SCREEN** tells you what the audience can see, so you never describe something
that has not appeared yet. **CUE** marks the moment to press the arrow key, or the
moment to stop talking and let an animation land.

Every figure spoken in this script was measured by running the lesson files in
this folder. Nothing is illustrative unless the slide says so. If a participant
challenges a number, the answer is always "let us run the file" — and the file
number is given in the notes.

---

## Slide 1 · Cover

**ON SCREEN** — "From text a computer cannot read, to meaning it can." Below it, the
sentence *the bank approved the housing loan for the customer* fades in character
by character in grey, and underneath each character an amber digit appears.

**ANIMATION** — Runs for about four seconds. Let it finish before you speak.

> **SAY**
>
> Good morning. Over the next four hours we are going to take a sentence that a
> computer cannot do anything with, and turn it into something a computer can
> reason about.
>
> Look at the bottom of the screen. The grey line is what a customer wrote. The
> amber line underneath is what the machine actually stores. That is the entire
> problem of this session in one picture — everything above the line is language,
> everything below it is arithmetic, and our job is the translation between them.
>
> There are fifteen techniques ahead. I am going to teach them in the order they
> build on each other, and for every single one I am going to show you where it
> breaks. That second part matters more than the first. Anyone can demonstrate a
> technique working on a slide. What you are being paid for is knowing when it
> will not work on a client's data.

**CUE** — Advance.

---

## Slide 2 · The hook — a real failure

**ON SCREEN** — "This code ran without a single error." A redacted line of text:
*Please contact `[PERSON]` at the **Chennai** branch regarding her overdue payment
of **Rs.12,500** due on `[DATE]`.* Four verdict chips: PERSON hidden ✓, DATE
hidden ✓, GPE still exposed ✕, MONEY still exposed ✕.

**ANIMATION** — `Chennai` and `Rs.12,500` pulse red on a loop, and the two red
chips flash with them.

> **SAY**
>
> Before any theory, I want to show you a failure. This is from file thirteen in
> this folder — named entity recognition — and it is the kind of thing that
> reaches production.
>
> A bank is sending customer correspondence to an external supplier. Before it
> goes, personal data has to be removed. So somebody writes a redaction script.
> They ask for four categories to be hidden: the person's name, the date, the
> location, and the money amount.
>
> The script runs. No error. No warning. Exit code zero. And here is the output.
>
> *[Pause. Let them read it.]*
>
> The name is gone. The date is gone. But the branch is still there — Chennai.
> And the amount is still there — twelve and a half thousand rupees. Two of the
> four categories were silently not removed.
>
> Now think about what that combination is. A named branch, an exact overdue
> amount, and the word "her". In a city with a few dozen branches, that is often
> enough to identify one specific customer. This document has been handed to a
> third party and it looks redacted. It has square brackets in it. It passes a
> glance.
>
> That is the failure mode I want you to be afraid of today — not the code that
> crashes. The code that crashes tells you it is broken. This one does not.
>
> By the end of this session you will know exactly why this happened, and it is
> not a bug in the library.

**CUE** — Advance.

---

## Slide 3 · The one-sentence answer

**ON SCREEN** — "Text processing turns language into numbers without throwing the
meaning away." The sentence *"the bank approved the loan"* sits at the top. Five
word boxes appear, then each word flips into a vector. A pipeline underneath:
characters → tokens → structure → **numbers** → *meaning*.

**ANIMATION** — Words appear left to right, then morph into vectors one by one.
Takes about two seconds. Talk over the first half.

> **SAY**
>
> So here is the whole field in one sentence. Text processing turns language into
> numbers without throwing the meaning away.
>
> Both halves matter. Turning text into numbers is easy — you could number the
> alphabet and be done in a minute. Doing it while *keeping the meaning* is the
> entire discipline.
>
> Watch the boxes. Each word becomes a list of numbers. Notice that the two
> "the"s get the same numbers — the same word always maps to the same place. And
> notice the others are all different, because they mean different things. Those
> particular values on screen are illustrative, and the slide says so; we will
> measure real ones later.
>
> Underneath is the road we are travelling. Characters, to tokens, to structure,
> to numbers, to meaning. Every NLP system you will ever build walks that road.
> The only question is how far along it you need to go for the job in front of
> you.
>
> And here is the line I want you to hold on to all day: every model, without
> exception, does arithmetic. Not language. GPT does arithmetic. Claude does
> arithmetic. There is no point at which a machine starts understanding English
> — there is only a point at which the arithmetic gets good enough that it looks
> like understanding.

**CUE** — Advance.

---

## Slide 4 · The mental model — the ladder

**ON SCREEN** — Five rungs building upward: **1 Characters** (raw text a computer
cannot use) · **2 Tokens** (cut into countable pieces · files 01–04) ·
**3 Structure** (who did what to whom · files 05, 14) · **4 Numbers** (counts and
weights · files 07, 10) · **5 Meaning** (position on a map · files 08, 09).

**ANIMATION** — Rungs slide in from the left, bottom to top. Time your sentences
to each rung arriving.

> **SAY**
>
> This is the mental model for the whole day. A ladder. Five rungs, and every
> rung needs the one below it.
>
> Rung one, characters. Raw text. A computer can store it and it can print it,
> but it cannot do anything with it.
>
> Rung two, tokens. We cut the text into countable pieces. That is files one to
> four — and it is much harder than it sounds, which is where we go next.
>
> Rung three, structure. Who did what to whom. Grammar. Files five and fourteen.
>
> Rung four, numbers. Counts and weights. Files seven and ten. This is the first
> rung where maths becomes possible.
>
> Rung five, meaning. Every word becomes a position on a map, and distance on
> that map *is* similarity of meaning. Files eight and nine.
>
> Keep the ladder in your head. Every time I introduce a technique today, I will
> tell you which rung it lives on. And when a client asks you to build something,
> the first question is always: how far up this ladder does the problem actually
> need me to go? Because rung five costs a great deal more than rung three, and
> plenty of real problems are solved at rung three.

**CUE** — Advance.

---

## Slide 5 · The map of the fifteen

**ON SCREEN** — Four columns of tiles. **Clean**: 01 Tokenization, 02 Stemming,
03 Lemmatization, 04 Stop words. **Structure**: 05 Linguistic analysis, 14 POS
tagging. **Numbers**: 07 Vectorization, 10 TF-IDF, 06 Similarity. **Meaning &
tasks**: 08 Embeddings, 09 Word2Vec, 11 Classification, 12 Sentiment, 13 NER,
15 Generation.

**ANIMATION** — Tiles drop in column by column.

> **SAY**
>
> Here are the fifteen, grouped onto the ladder.
>
> Four techniques for cleaning. Two for structure. Three for turning things into
> numbers. And six for meaning and the tasks that meaning unlocks.
>
> Two things to notice. First, the numbering is not the teaching order by
> accident — file six, similarity, sits in the numbers column but we will meet it
> before file seven, because it is the file that proves we *need* the numbers
> column. The numbers on the tiles are the file names in this folder, so you can
> always find your way back.
>
> Second — and please write this down — none of these is historical trivia. Every
> single one reappears from Day 5 onwards. When we build retrieval-augmented
> generation on Day 6, TF-IDF from this list is literally half of the retrieval
> system. Named entity recognition supplies the filters. Tokenization is how you
> will calculate what an API call costs you. This is not the warm-up before the
> real material. This *is* the material; the rest of the course assembles it.

**CUE** — Advance.

---

## Slide 6 · Tokenization

**ON SCREEN** — Two rows of chips for *Priya didn't pay the EMI of Rs.45,000 on
3rd May; interest applies.* The **naive `.split()`** row shows `didn't`, `May;`
and `applies.` in red. The **proper tokenizer** row shows `did` `n't` … `May` `;`
… `applies` `.` in green.

**ANIMATION** — Naive row appears first, then the proper row. Wait for both.

> **SAY**
>
> Rung one. Tokenization. And the question is deceptively simple: where does a
> word end?
>
> Everybody's first answer is: split on spaces. Python gives you that for free —
> dot split, one method call. Here is what it produces on a perfectly ordinary
> banking sentence.
>
> Three things went wrong, and each one costs you money.
>
> First — "didn't" stays glued together as one token. The word "not" is inside
> there, invisible. Any system that later looks for negation will not find it.
> Hold that thought, because it comes back and bites us two slides from now.
>
> Second — "May semicolon" and "applies full stop" carry their punctuation. So
> the word "applies" with a full stop and the word "applies" without one are, as
> far as your program is concerned, two completely unrelated words. Your counts
> are now split across both and every one of them is wrong.
>
> Third, and this is the one people do not see coming — look at Rs.45,000. There
> is a full stop in the middle of that number. So the obvious fix, "let us split
> on full stops instead", breaks even faster. It will decide you have a sentence
> ending in the middle of an amount.
>
> The bottom row is a proper tokenizer — NLTK or spaCy, one line of code. Look at
> what it did. It split "didn't" into "did" and "n-apostrophe-t", so the negation
> is now a token in its own right that you can search for. It pulled the
> semicolon and the full stop off as separate tokens. And it left Rs.45,000
> intact, because it knows that full stop is not a sentence ending.
>
> Nobody wrote a rule for each of those cases. That is years of linguistic work
> you get for free by not writing dot split. This is file one in the folder.

**CUE** — Advance.

---

## Slide 7 · Stemming vs lemmatization

**ON SCREEN** — Two panels. **Stemming** (fast, blind): business→`busi`,
policies→`polici`, universe→`univers`, university→`univers`, with the red verdict
"universe + university → univers". **Lemmatization** (slower, correct):
business→`business`, policies→`policy`, was→`be`, better→`well`, with the green
verdict "always a real dictionary word".

**ANIMATION** — Rows slide in, left panel first, then right.

> **SAY**
>
> Still on rung one. We have tokens now, but we have a new problem: "invested",
> "investing" and "invests" are three different tokens, and to a computer they
> are as unrelated as "invested" and "banana". A customer searching for one will
> not find documents containing the others.
>
> There are two ways to collapse those forms, and they are genuinely different
> tools.
>
> Stemming, on the left, chops the ending off using rules. It is extremely fast.
> Look at what it produces. "Business" becomes b-u-s-i. "Policies" becomes
> p-o-l-i-c-i. Those are not words. They are not meant to be — a stem is just a
> consistent handle, and if every form of a word lands on the same handle, search
> works.
>
> But look at the bottom two rows. "Universe" becomes univers. "University" also
> becomes univers. Two completely different concepts have silently merged into
> one. That is called over-stemming, and notice the word "silently" again —
> nothing errored, you just quietly lost a distinction. In a bank, imagine that
> happening to two product names.
>
> Lemmatization, on the right, does the opposite. It looks the word up in a
> dictionary and gives you the headword. "Policies" becomes "policy" — a real
> word. "Was" becomes "be", which no amount of chopping would ever get you,
> because there is no shared spelling to chop. "Better" becomes "well".
>
> The price is that it needs to know the word's job in the sentence. "Banking"
> stays "banking" if it is a noun — the industry. "Banking" becomes "bank" if it
> is a verb — what you do with a cheque. Give it the wrong part of speech and you
> get the wrong answer. And *that* is why we need rung two, which is the next
> slide.
>
> *[If someone raises the classic "saw" example — noun is the tool, verb is the
> past tense of "see" — that is worth taking. It is the textbook illustration of
> this idea and NLTK gets it **wrong**: ask it to lemmatise "saw" as a verb and
> it answers "saw", not "see". Part 1b of file 03 shows why. WordNet does its job
> and offers both candidates. But "to saw", as in cutting wood, is itself a real
> English verb, so "saw" legitimately stays in the list — and NLTK returns the
> shortest candidate, which is a three-all tie broken by list order, so you get
> back the word you started with. The point to make: a lemmatiser picks one
> answer out of several, and when the dictionary is genuinely ambiguous it can
> pick wrong, silently. Test your own vocabulary; do not trust the textbook
> example. This one is in the textbooks and it fails.]*
>
> Practical rule: if a human will read the output, lemmatize. If only a machine
> will, stem — it is faster and nobody sees "polici". These are files two and
> three.

**CUE** — Advance.

---

## Slide 8 · Stop words

**ON SCREEN** — Headline "Stop words: 71% smaller, or meaning destroyed." The
sentence *I did not receive my refund and I am not happy with this service*. Two
panels: **Standard list** → "receive refund happy service" (red); **Custom list**
→ "not receive refund not happy service" (green).

**ANIMATION** — Three beats: the glue words fade out; then both `not`s highlight
red; then the `not`s fade too. This takes about three and a half seconds and the
timing carries the argument. **Do not rush it.**

> **SAY**
>
> Last technique on rung one, and it is the one that causes the most damage in
> practice.
>
> Some words carry almost no information about *what a document is about* — "the",
> "is", "at", "and". They are called stop words, and the standard advice is to
> delete them. Here is a real customer complaint. Watch the glue words go.
>
> *[Pause — let the fade finish.]*
>
> Fourteen words down to four. Seventy-one per cent smaller. For a search index
> that is a real win — it is smaller, it is faster, and the words that are left
> are the ones that actually distinguish this document from any other.
>
> Now watch what else was on that standard list.
>
> *[Pause — the two "not"s highlight, then vanish.]*
>
> "Not" is on the standard stop word list. Both of them are gone.
>
> Read what is left: "receive refund happy service". This customer did not
> receive their refund and is not happy. The computer is now looking at a
> sentence that says receive, refund, happy, service. We have taken a complaint
> and turned it into praise. And once again — no error, no warning. The pipeline
> is delighted with itself.
>
> The fix is on the right, and it is not "never remove stop words". It is: build
> your own list for your own domain. Keep the negations, always. And instead drop
> the words that are everywhere *in your data specifically* — in a bank's
> complaints corpus, the word "bank" appears in every single document, so it
> tells you nothing and it is a far better candidate for removal than "not" ever
> was.
>
> The principle underneath is the one to take away: **every removal is a bet that
> you did not need that information.** Sometimes you lose the bet, and the
> failure is silent. File four.

**CUE** — Advance.

---

## Slide 9 · Structure

**ON SCREEN** — Two sentences with dependency arcs drawn over them:
*The bank rejected the customer* (amber, labelled "bank → customer") and
*The customer rejected the bank* (green, labelled "customer → bank"). Three chips
below: nouns → what it is about · verbs → what happened · adjectives → what people
think.

**ANIMATION** — The arcs draw themselves across each sentence, then the labels
appear.

> **SAY**
>
> Rung two. Structure.
>
> Two sentences. The same five words in both — "the", "bank", "rejected", "the",
> "customer". Count the words and the two sentences are indistinguishable.
>
> But one of them is a bank refusing a customer's application. The other is a
> customer walking away from the bank. If you are triaging complaints, those go
> to completely different teams. One might be a lending decision to review. The
> other is churn.
>
> Watch the arcs. *[Pause.]*
>
> The arc tells you the direction of the action — who is doing the rejecting and
> who is being rejected. That is dependency parsing, and it is one line of spaCy.
> The grammar was always there in the sentence; we simply were not reading it.
>
> Alongside that, part-of-speech tagging tells you each word's job, and each job
> answers a different business question. The nouns tell you what the message is
> *about* — which product, which service. The verbs tell you what *happened* —
> rejected, failed, delayed. The adjectives tell you what the customer *thinks* —
> and that is where sentiment lives.
>
> So when someone asks "what are people complaining about?", you extract the
> nouns. "What is going wrong?" — the verbs. "How do they feel?" — the
> adjectives. Same document, three questions, three parts of speech.
>
> Files five and fourteen.

**CUE** — Advance.

---

## Slide 10 · The wall

**ON SCREEN** — Three sentences. **A**: "I want to apply for a home loan."
**B**: "I need to request a housing mortgage." **C** (red): "I **want** to close
my savings account." Three stat cards: same meaning · overlap **0.00** (shared
words: none) · unrelated · overlap **0.14** (shared words: "want") · what a human
would say: **reversed**.

**ANIMATION** — The third sentence and the three cards rise in, staggered.

> **SAY**
>
> Now the slide that motivates the entire second half of the day. This is file
> six, and it is where the naive approach hits a wall.
>
> Sentence A is what a customer types into your help search. Sentence B is the
> title of the help article that answers them perfectly. Read them. They mean the
> same thing.
>
> Now look at the words. "Want, apply, home, loan." "Need, request, housing,
> mortgage." Every content word is different. There is not one meaningful word in
> common.
>
> So the obvious approach — count how many words two sentences share — scores
> this pair at zero point zero zero. The perfect match scores zero.
>
> And here is sentence C. Completely unrelated — this customer is closing a
> savings account, nothing to do with loans. But it happens to contain the word
> "want". So it scores zero point one four.
>
> *[Pause.]*
>
> The unrelated sentence beats the perfect match. Not by a little — the perfect
> match scored nothing at all. The ranking is not merely inaccurate, it is
> exactly backwards, and it is backwards because of the single least meaningful
> word in the sentence.
>
> This is the wall. Matching spelling is not matching meaning. And you cannot fix
> it by cleaning harder, or stemming harder, or writing a synonym list — a
> synonym list would need every pair of words in English in it, and it would
> still miss "my card got blocked" meaning the same as "unable to transact".
>
> Everything from here on exists to climb this wall.

**CUE** — Advance.

---

## Slide 11 · Bag of words

**ON SCREEN** — A grid. Columns: bank, customer, rejected, the. Row A: *the bank
rejected the customer* → 1, 1, 1, 2. Row B: *the customer rejected the bank* →
1, 1, 1, 2. A red dashed box surrounds both rows. Verdict: "order is thrown away
— cosine similarity 1.00".

**ANIMATION** — Cells fill in one at a time, then the red box snaps around both
rows.

> **SAY**
>
> Rung three. Numbers. And the simplest possible way of getting there is called
> bag of words.
>
> Make a column for every distinct word in your vocabulary. Make a row for every
> document. Fill in how many times each word appears. That is it — text is now a
> grid of numbers, and everything mathematics can do, you can now do to text.
>
> Watch the cells fill.
>
> *[Pause.]*
>
> Row A is "the bank rejected the customer". Bank once, customer once, rejected
> once, "the" twice.
>
> Row B is "the customer rejected the bank" — the sentence from two slides ago
> that means the opposite.
>
> *[Pause for the red box.]*
>
> The rows are identical. Not similar — identical. Cosine similarity of one point
> zero zero, which is the score you get for comparing a document with itself.
>
> The name is honest, at least. It is a *bag* of words. You tip all the words in
> and shake it. Order is gone, grammar is gone, and with them goes the difference
> between the bank rejecting the customer and the customer rejecting the bank.
>
> So notice what has happened: we climbed a rung, and we broke something we had
> on the rung below. Structure told those sentences apart perfectly. Bag of words
> cannot. That is a real and permanent trade-off, and in production you often
> keep both — the numbers for maths, the parse for the cases where direction
> matters.
>
> File seven.

**CUE** — Advance.

---

## Slide 12 · TF-IDF

**ON SCREEN** — Rarity score (IDF) bars measured across five complaints:
`the` 1.00 (red) · `was` 1.18 (red) · `loan` 1.69 (amber) · `card` 1.69 (amber) ·
`fraud` 2.10 (green) · `stolen` 2.10 (green).

**ANIMATION** — Bars grow from zero, top to bottom.

> **SAY**
>
> Bag of words has a second problem, and it is arithmetic rather than
> philosophical. If you just count, then the most frequent word wins — and the
> most frequent word is always "the". Your most important feature is a word that
> means nothing.
>
> TF-IDF fixes it with one idea: **weight every word by how rare it is across all
> your documents.**
>
> The name is two halves. TF, term frequency — how often does this word appear in
> *this* document. IDF, inverse document frequency — how rare is it across *all*
> documents. Multiply them together.
>
> These bars are the second half, IDF, measured across five real complaint
> documents in file ten. Watch them grow.
>
> *[Pause.]*
>
> "The" appears in five documents out of five. It is in everything, so it
> distinguishes nothing, and its score is crushed to the floor — one point zero
> zero, the minimum.
>
> "Fraud" appears in one document out of five. It is rare, so when it shows up it
> tells you a great deal about which document you are looking at. It is lifted to
> the top — two point one zero.
>
> And here is the part I want you to appreciate: nobody wrote a rule saying
> "fraud is important and 'the' is not". Nobody maintained a list. The maths
> worked it out from the distribution of the documents themselves. Point the same
> code at insurance claims and it will discover the important words in insurance
> claims, with no changes.
>
> That property — deriving importance from data instead of from a rulebook — is
> the first genuinely modern idea in this session.
>
> And one caution: TF-IDF is smarter counting, but it is still counting. It still
> matches spelling. "Car loan" and "vehicle finance" still score zero against
> each other. The wall from slide ten is still standing.

**CUE** — Advance.

---

## Slide 13 · Embeddings

**ON SCREEN** — A scatter map: *loan*, *mortgage*, *credit* clustered in the
"finance district"; *apple*, *mango*, *banana* in the "fruit district". A short
amber line labelled 0.85 between loan and mortgage; a long red dashed line
labelled 0.08 out to banana. Measured closeness bars: loan/mortgage **0.85** ·
fraud/theft **0.71** · bank/finance **0.67** · loan/banana **0.08**. Green panel:
query "my card got blocked" retrieves "Steps to unblock your debit card" at
**0.73**.

**ANIMATION** — Points appear, then the two measuring lines draw between them.

> **SAY**
>
> Rung four. Meaning. And this is the idea that clears the wall.
>
> Stop thinking of a word as a string of letters. Think of it as a *position on a
> map*. And build the map so that distance means something: words close together
> on the map are close in meaning.
>
> Look at the map. Loan, mortgage and credit have landed in one part of it. Apple,
> mango and banana in another. Nobody drew those districts; they emerged.
>
> Now the measurements on the right, all from file eight. Loan and mortgage:
> zero point eight five — very close. Fraud and theft: zero point seven one.
> Bank and finance: zero point six seven. Loan and banana: zero point zero eight
> — the far side of the map.
>
> These are numbers. You can sort by them, threshold them, put them in a
> database. "How similar are these two ideas" has become a subtraction.
>
> And now the payoff. *[Point to the green panel.]* A customer types "my card got
> blocked". Our help centre has an article called "Steps to unblock your debit
> card". Read those two carefully — "my card got blocked" and "steps to unblock
> your debit card". As far as keyword matching is concerned they share nothing
> useful; the customer's exact phrasing does not appear in the article.
>
> Embeddings score that pair at zero point seven three, and it comes back as the
> top result.
>
> That is the wall cleared. And I want to be precise about what this unlocks,
> because it is the direct ancestor of everything in this course: on Day 6, when
> we build retrieval-augmented generation, *this* is the retrieval. You embed the
> question, you embed every document, and you fetch the nearest ones. Every
> vector database on the market is an efficient implementation of the map you are
> looking at.

**CUE** — Advance.

---

## Slide 14 · Word2Vec

**ON SCREEN** — "You shall know a word by the company it keeps." A window slides
along *the price of crude oil rose sharply in asian trading*, highlighting a
centre word and its neighbours. Three panels: nearest to "oil" — crude 0.69, gas
0.63, petroleum 0.62 · nearest to "dollar" — currencies 0.70, yen 0.69, guilder
0.65 · word arithmetic — japan + dollar − america = tokyo · yen.

**ANIMATION** — The highlight window slides continuously along the sentence.
Point at it while you explain the training idea.

> **SAY**
>
> The obvious question about the last slide is: who made that map?
>
> Nobody. And that is the beautiful part.
>
> The quote at the top is from the linguist J.R. Firth in 1957 — "you shall know
> a word by the company it keeps". The claim is that a word's meaning is fully
> determined by the words that tend to appear around it. Word2Vec turns that
> claim into an algorithm.
>
> Watch the window sliding along the sentence. At every position, the model plays
> fill-in-the-blank: hide the middle word, try to guess it from the neighbours,
> see how wrong you were, nudge the numbers. Then slide one word along and do it
> again.
>
> We ran that over Reuters financial news — one point seven million words, in
> file nine. No labels. Nobody annotated anything. There is no training data in
> the usual sense; the text is its own answer key.
>
> Here is what fell out. Ask it what is nearest to "oil" and it says crude, gas,
> petroleum. Ask it what is nearest to "dollar" and it says currencies, yen,
> guilder.
>
> Nobody wrote a rule saying oil and crude are the same commodity. It was
> inferred, purely from the fact that those words keep turning up in the same
> sentences.
>
> And then there is this. *[Point to the third panel.]* You can do arithmetic on
> the words themselves. Take japan, add dollar, subtract america — and the
> nearest points to where you land are tokyo and yen.
>
> Sit with that for a second. The model has, with no supervision at all,
> separated the concept "country" from the concept "that country's capital and
> currency" cleanly enough that you can subtract one and add the other. That is
> not a lookup table. That is structure it discovered.
>
> One honest note before we move on. Word2Vec gives each word *one* fixed vector.
> So "bank" has a single position on the map — and the river bank and the
> financial bank have to share it. Fixing that is exactly what the transformer
> architecture does, and that is where we start tomorrow morning.

**CUE** — Advance.

---

## Slide 15 · The three tasks

**ON SCREEN** — Three panels. **Classification**: confidence on four unseen
messages — card 70% (green), loan 59%, fraud 60%, card 61%; the note "all four
guesses were correct — yet three fell under the 70% bar and were routed to a
human"; learned clues card·atm·pin·reset / account·stolen·misused /
loan·home·rate·repay. **Sentiment**: "is good" +0.44, "is not good" −0.34; then
the red block — −0.49 "waited 40 minutes… frustrating" versus −0.22 "extremely
angry, my money has vanished". **Entities**: HDFC Bank/ORG, Priya Sharma/PERSON,
Mumbai/GPE, 12th June 2026/DATE.

**ANIMATION** — All three panels populate together; bars grow, entity chips slide
in.

> **SAY**
>
> So what is all this actually *for*? Three jobs, and a bank needs all three.
>
> **Classification** — route a message to the right team.
>
> Look first at what the model learned to key on, at the bottom of that panel:
> card, ATM, PIN, reset for one class; account, stolen, misused for another; loan,
> home, rate, repay for the third. Nobody wrote those rules. It read labelled
> examples and worked out the clues itself — which means when the language in your
> inbox drifts, you retrain rather than rewrite.
>
> Now the bars, and these are the interesting part. This is file eleven's
> confidence on four messages it had never seen. Seventy per cent. Fifty-nine.
> Sixty. Sixty-one.
>
> Every single one of those four guesses was **correct**. And three of the four
> fell below our seventy per cent bar, so they were routed to a human anyway.
>
> That is what a model trained on twenty-five examples looks like: right, but not
> confident. And I am showing you the confidences rather than the accuracy score
> deliberately, because the accuracy score on that run was one hundred per cent —
> and one hundred per cent means nothing here. It means our three categories used
> very different words and we only had eleven test messages. On real customer
> messages, where "my card EMI bounced" belongs to two categories at once, expect
> eighty to ninety. Be suspicious of any score that looks too good.
>
> The threshold pattern is the thing to take to a client. The model handles the
> easy majority; anything it is unsure of goes to a person. That is how these
> systems stay safe, and it is why confidence matters more than accuracy.
>
> **Sentiment** — find the angriest customer first, so a human looks at them
> first. "Is good" scores plus zero point four four. Add one word — "is not good"
> — and it swings to minus zero point three four. It handles negation properly,
> which after slide eight you will appreciate is not free.
>
> And now the most valuable thing on this slide. *[Point to the red block.]*
>
> Look at these two real messages from file twelve. "Waited forty minutes on the
> phone, quite frustrating" scores minus zero point four nine. "I am extremely
> angry, my money has vanished and nobody will help me" scores minus zero point
> two two.
>
> The furious customer whose money has disappeared ranks *below* the mild
> forty-minute-wait complaint. Why? Because VADER counts words, and the words
> "help" and "money" are positive words. They cancel out much of the anger.
>
> The tool is genuinely useful and it just misranked your most urgent customer.
> Both of those are true at once, and holding both is the professional skill. In
> production you never let one number decide alone — you combine it with keywords
> like "vanished" or "fraud", with account value, with how many times this person
> has contacted you already.
>
> **Entities** — turn prose into database rows. Out of a paragraph of free text
> you get an organisation, a person, a place, a date, each with its type. Ten
> thousand loan agreements become a table nobody had to read.
>
> And that is the same technique that leaked Chennai on slide two. Same tool,
> same run. It is very good and it is not complete, and if you deploy it as if it
> were complete you get the redaction failure.

**CUE** — Advance.

---

## Slide 16 · N-grams — the ancestor of ChatGPT

**ON SCREEN** — "After 'the bank', the next word was…" with bars: of 52%, said
13%, was 2%, holding 2%. Below, a red panel where generated text types itself out
word by word: *brooklyn union gas co qtr feb net shr cts. donald houston
administrator of usda inspection functions voids the law…*

**ANIMATION** — Bars grow, then the drift text types itself. Let a good chunk of
it appear before you deliver the punchline.

> **SAY**
>
> Last technique, and it is the direct ancestor of everything we will build for
> the next nine days.
>
> Here is the whole algorithm. Read a lot of text. Every time you see two words
> in a row, write down what came next. That is it — that is the model.
>
> These are real counts from file fifteen. After the phrase "the bank", the next
> word was "of" fifty-two per cent of the time, "said" thirteen per cent, "was"
> two per cent, "holding" two per cent. That table is the model's entire
> knowledge of English.
>
> To generate text: look at your last two words, look up the table, pick a next
> word by those probabilities, add it, and repeat. Predict the next word, repeat.
>
> Now — that sentence, "predict the next word, repeat" — is also a completely
> accurate description of GPT-5 and Claude. The objective is identical. What
> changed is what the model is allowed to look at when it predicts.
>
> Watch what this one produces.
>
> *[Pause. Let several lines type out.]*
>
> Read it. Every individual phrase is grammatical. "Justin Silverton, equity
> economist at Morgan Grenfell, said the lower dollar" — that is a plausible
> fragment of financial news. But the passage as a whole is nonsense. It starts
> with a gas company earnings report, wanders into a USDA inspector, and ends up
> at Boeing.
>
> Here is exactly why, and it is the single most important sentence in this
> session. When this model chooses word forty, it can see words thirty-eight and
> thirty-nine. That is all. Everything before that is gone. It has a memory of
> two words.
>
> So it cannot stay on topic, because it does not know what the topic is.
>
> **Fixing that memory is what attention was invented for.** That is tomorrow
> morning. The objective does not change at all — still predict the next word.
> The only thing that changes is that the model gets to look at the whole passage
> instead of the last two words. That one change is the difference between what
> is on this screen and ChatGPT.

**CUE** — Advance.

---

## Slide 17 · Where each technique breaks

**ON SCREEN** — Eight rows, each with a red left border: Stemming · Stop words ·
Bag of words · TF-IDF · Embeddings · Sentiment · NER · N-grams, each with its
measured failure.

**ANIMATION** — Rows slide in from the left in sequence. Read down them as they
land.

> **SAY**
>
> This is the honest slide, and if you photograph one thing today, photograph
> this one.
>
> Every row is something we *measured* in the files in this folder. Not a caveat
> I invented to sound balanced — an actual output.
>
> Stemming merges universe and university into one stub. Stop words delete "not",
> and a complaint reads as praise. Bag of words scores two opposite sentences as
> identical, one point zero zero. TF-IDF matches spelling, not meaning, so "car
> loan" misses "vehicle finance". Embeddings give a single fixed vector, so a
> river bank and a high-street bank share one position. Sentiment reads sarcasm
> as positive and ranked our angriest customer third. NER silently leaked Chennai
> and twelve and a half thousand rupees. And n-grams have a two-word memory, so
> long text drifts off topic.
>
> Notice that this list is not a reason to avoid these techniques. Every one of
> them is in production somewhere earning money right now.
>
> The point is different. When a client asks "will this work?", the amateur
> answer is yes or no. The professional answer is "here is where it will break,
> here is how I will detect that, and here is what we do when it does". You now
> have that answer for fifteen techniques.
>
> And every failure on this list is silent. Not one of them raised an exception.
> That is why "it ran without errors" is not a test, and why the working practice
> for this whole course is: read the output, do not trust the exit code.

**CUE** — Advance.

---

## Slide 18 · Four things people get wrong

**ON SCREEN** — Four cards: "Clean the text as hard as possible." · "A bigger
model is always the better model." · "Accuracy is the metric." · "Classical NLP
is obsolete."

**ANIMATION** — Cards rise in one at a time.

> **SAY**
>
> Four misconceptions, because you will hear all four in client meetings.
>
> **One — "clean the text as hard as possible."** No. Every removal is a bet that
> you did not need that information. Strip "not" before sentiment analysis and
> you have destroyed the very answer you were looking for. Clean for the specific
> job, not on principle.
>
> **Two — "a bigger model is always the better model."** Our little Word2Vec,
> trained on nothing but financial news, knows the words "fhlbb" and "offtake".
> The big general-purpose English model has never met either of them. Our model
> has also never heard of a guitar — and for a bank, that is a perfectly good
> trade. When your field has its own private language, a small model that speaks
> it beats a large one that does not.
>
> **Three — "accuracy is the metric."** Take fraud detection. Missing a fraud
> costs a customer their money. Flagging an honest customer wastes their afternoon
> and damages your relationship. Those are different costs and one number cannot
> hold both. Read precision and recall separately, and decide deliberately which
> error you would rather make — because you are choosing one whether you think
> about it or not.
>
> **Four — "classical NLP is obsolete, we have LLMs now."** This is the one I
> most want to correct, and the rest of this course is the argument. TF-IDF is
> the keyword half of hybrid search when we build RAG on Day 6 — pure vector
> search alone is measurably worse. Named entity recognition supplies the
> metadata filters that make retrieval accurate. Tokenization is how you work out
> what an API call costs before you make it. None of this was replaced. It was
> absorbed.

**CUE** — Advance.

---

## Slide 19 · Recap

**ON SCREEN** — The ladder again, all five rungs. Below it: "Tokenize. Embed.
Predict the next token. — Those three ideas are still the whole of a modern
language model."

**ANIMATION** — The rungs rebuild bottom to top, exactly as on slide 4.

> **SAY**
>
> Back to the ladder we started with, and now you have climbed it.
>
> Characters — raw text. Tokens — we cut it up properly, and found out that
> splitting on spaces is a trap. Structure — we recovered who did what to whom.
> Numbers — counting, then weighting by rarity, and we discovered that counting
> throws away word order. Meaning — words became positions on a map, and distance
> became similarity, and the wall came down.
>
> Now read the panel at the bottom.
>
> Tokenize. Embed. Predict the next token.
>
> Those three ideas — all three of which you met today, in files one, eight and
> fifteen — are still the whole of a modern language model. Not an analogy for
> it. Literally what it does. When you send a prompt to Claude tomorrow, it is
> tokenized, it is embedded, and the next token is predicted. Repeatedly.
>
> What is missing from today is the memory. Our n-gram model could see two words
> back, and you saw what that produced.
>
> So tomorrow we replace the counting with attention — a mechanism that lets the
> model look at the entire passage when it predicts. Same three ideas, one
> change, and it scales all the way to ChatGPT.
>
> Take a break, and when we come back we are going to run all eighteen of these
> files, one at a time, and I want you to break them.

---

## Appendix — figures spoken in this deck, and where to reproduce them

Every number above is reproducible from this folder. Run any file with:

```bash
uv run python day_01/01_nlp_and_text_processing/<file>.py
```

| Figure quoted | Source file |
|---|---|
| Redaction leaks `Chennai`, `Rs.12,500`; PERSON and DATE hidden | `13_ner.py` |
| Naive vs proper tokens for the EMI sentence | `01_tokenization.py` |
| `business→busi`, `universe`/`university` both → `univers` | `02_stemming.py` |
| `policies→policy`, `was→be`, `better→well` (spaCy) | `03_lemmatization.py` |
| 14 words → 4 kept = 71% smaller; both `not`s deleted | `04_stop_word_removal.py` |
| Dependency direction on the two "rejected" sentences | `05_linguistic_analysis.py` |
| Overlap A/B = 0.00, A/C = 0.14 (shared word "want") | `06_semantic_similarities.py` |
| Identical bag-of-words rows, cosine 1.00 | `07_vectorization.py` |
| loan/mortgage 0.85 · fraud/theft 0.71 · bank/finance 0.67 · loan/banana 0.08 · retrieval at 0.73 | `08_embeddings.py` |
| oil→crude 0.69 · dollar→currencies 0.70 · japan+dollar−america = tokyo, yen · 1.7M-word corpus | `09_Word2Vec.py` |
| IDF: `the` 1.00 (5 of 5 docs) … `fraud` 2.10 (1 of 5) | `10_tf_idf.py` |
| Confidences 70 / 59 / 60 / 61% on unseen messages, all correct; the learned clues | `11_nlp_tasks_classification.py` |
| +0.44 / −0.34; the −0.49 vs −0.22 misranking | `12_sentiment_analysis.py` |
| Entity types ORG / PERSON / GPE / DATE | `13_ner.py` |
| Parts of speech mapped to business questions | `14_pos_tagging.py` |
| After "the bank": of 52% · said 13% · was 2% · holding 2%; the drift passage | `15_text_generation_using_n_grams.py` |

The only values on the deck that are **not** measured are the illustrative vectors
on slide 3, and the slide says so on screen.

---

<sub>HERE AND NOW AI · *AI is Good* · [hereandnowai.com](https://hereandnowai.com)</sub>
