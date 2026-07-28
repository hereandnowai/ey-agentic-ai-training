# All 31 Concepts, Told as One Story

Every idea from Day 1 and Day 2, explained the way you would explain it to a
ten-year-old. No maths, no jargon until it has been earned.

Read it start to finish and it is one continuous story. Each chapter names the
grown-up word at the end, so when the real word appears in class it already
means something.

**How to use this:** read a chapter aloud before you open the matching file.
Two minutes of story, then the code. The story is the hook; the file is the
proof.

---

## Meet Robo

Imagine a robot called **Robo**.

Robo has just been switched on. He has never spoken to anyone, never read a
book, never met a person. He is not stupid — he is *empty*.

You have a job for him. Every day, thousands of people write letters to a bank.
*"My card doesn't work."* *"Where is my money?"* *"Please help."* Far too many
for people to read. You want Robo to read them and help.

This is the story of how you teach him.

---

# PART ONE — Teaching Robo to Read

## 1. Cutting the sentence up · *tokenization*

You show Robo his first letter:

> `mycarddoesnotwork`

Robo stares. To him it is one long smear of letters, because that is genuinely
all it is. Robo cannot see the gaps you see.

So the very first thing you teach him is where one word ends and the next
begins. You give him scissors and he snips:

> `my` `card` `does` `not` `work`

Easy? Not quite. Try this one: *"Priya didn't pay."* If Robo cuts only where
there are spaces he gets `didn't` as one lump, and hidden inside it is the word
**not** — the most important word in the whole sentence. He has just lost the
complaint.

**Robo's first lesson: cutting things up sounds simple and it is not.**

> Grown-ups call each little piece a **token**, and the cutting **tokenization**.

---

## 2. Trimming the endings · *stemming*

Robo now reads: *"I invested. I am investing. My investment."*

He shrugs. Three different words, he says. Nothing in common.

You sigh, because obviously they are all about the same thing. So you teach him
a rough trick: **chop the ends off.**

> `invested` → `invest`
> `investing` → `invest`
> `investment` → `invest`

Three words become one. Robo can suddenly see they belong together.

But the chopping is blind. It has no idea what words mean, so it also does this:

> `business` → `busi`

That is not a word. Robo does not care — he only needs the stubs to match each
other. But watch what else happens:

> `universe` → `univers`
> `university` → `univers`

Two completely different things have just become the same thing, and **nobody
told you**. That is the danger with blind chopping.

> Grown-ups call this **stemming**.

---

## 3. Looking it up properly · *lemmatization*

You decide Robo needs a dictionary instead of scissors.

Now when he meets a word, he *looks it up* rather than hacking at it:

> `was` → `be`
> `policies` → `policy`
> `paid` → `pay`

Every answer is a real word. Much nicer.

But there is a catch, and it is a good one. Ask Robo about the word **banking**:

- If it is a *thing* — "I work in banking" — the answer is `banking`
- If it is an *action* — "I'm banking the cheque" — the answer is `bank`

Same spelling. Two different answers. **Robo has to know what job the word is
doing in the sentence before he can look it up.**

Which means he needs to understand grammar. Hold that thought.

> Grown-ups call this **lemmatization**.

---

## 4. Throwing away the boring words · *stop words*

Robo notices something. Some words turn up in *every single letter*: `the`,
`is`, `at`, `and`, `my`. They are the glue holding sentences together, and they
tell him nothing about what any letter is *about*.

So he throws them away.

> *"The customer has applied for a home loan at our branch"*
> becomes `customer applied home loan branch`

Shorter, faster, and it still says what it is about. Excellent.

Then Robo does it to this letter:

> *"I did **not** receive my refund and I am **not** happy with this service"*

And out comes:

> `receive refund happy service`

Read that again. **An angry complaint has just turned into a compliment.**

Because `not` was on the list of boring words. Robo threw it away — twice — and
nothing went wrong, nothing beeped, no red light came on. He just quietly
deleted the meaning.

**Robo's hardest lesson: throwing something away is always a bet that you did
not need it. Sometimes you lose that bet, and nobody tells you.**

> Grown-ups call these **stop words**.

---

## 5. Who did what to whom · *linguistic analysis*

You give Robo two sentences:

> *"The bank rejected the customer."*
> *"The customer rejected the bank."*

Robo counts the words. Identical! he announces. Same five words in both!

He is right, and he is completely wrong. One of those is a bank saying no to a
person. The other is a person walking away from a bank. They would go to
different teams in different buildings.

So you teach Robo to see the *shape* of a sentence, not just its ingredients —
to draw an arrow from the doer, through the action, to the one it was done to.

> `bank` → *rejected* → `customer`

Now he can tell them apart.

> Grown-ups call this **parsing**, or **linguistic analysis**.

---

## 6. The wall Robo cannot climb · *semantic similarity*

Here is where Robo gets properly stuck.

A customer writes: *"I want to apply for a home loan."*
The bank's help page says: *"I need to request a housing mortgage."*

Those mean **exactly the same thing**. You knew that instantly.

Robo compares the words. `want` `apply` `home` `loan` against `need` `request`
`housing` `mortgage`. Not one word in common. He scores them **zero**.

Now here is the part that should make you sit up. Someone else writes something
completely unrelated: *"I want to close my savings account."* Nothing to do with
loans. But it happens to contain the word `want`.

Robo scores that one **higher**.

**The perfect match scored nothing. The wrong answer won.** Not by a little — the
ranking is exactly backwards, and it is backwards because of the least important
word in the sentence.

This is the wall. Matching *spelling* is not matching *meaning*. Everything that
comes next exists to get over it.

> Grown-ups call the goal **semantic similarity**.

---

## 7. Turning words into numbers · *vectorization*

Robo can only really do one thing well: arithmetic. So if he is going to compare
things properly, words have to become numbers.

The simplest way: make a column for every word you know, and count.

> *"my loan payment failed"* → `1 1 1 1 0 0 0 0`

Every letter becomes a row of numbers, all the same length. Now Robo can add,
compare and sort them. Real progress.

But try our two sentences again:

> *"the bank rejected the customer"* → `1 1 1 2`
> *"the customer rejected the bank"* → `1 1 1 2`

**Identical.** By turning them into counts, Robo threw the word order in the bin.
He climbed one step and fell off another.

The name is honest, at least: it is a **bag** of words. You tip them all in and
shake.

> Grown-ups call this **vectorization**, or **bag of words**.

---

## 8. A map of meaning · *embeddings*

Now the beautiful idea.

Stop thinking of a word as letters. Think of it as **a place on a map.**

Build the map so that *distance means something*. Words that mean similar things
live near each other:

    finance district              fruit district
      loan  mortgage                banana  mango
         credit                        apple

`loan` and `mortgage` are neighbours. `loan` and `banana` are on opposite sides
of town.

Now watch. Someone writes *"my card got blocked."* The help page is called
*"Steps to unblock your debit card."* Those two share almost no words — but on
the map they are **standing right next to each other**, so Robo finds it.

The wall from chapter 6 is gone. "How similar are these two ideas?" has become
"how far apart are these two places?" — and distance is just subtraction, which
Robo is very good at.

> Grown-ups call a word's place on the map its **embedding**.

---

## 9. Robo draws the map himself · *Word2Vec*

Obvious question: who drew that map?

**Nobody did.** That is the wonderful part.

You give Robo a mountain of old newspapers and one instruction: *cover up a word
and try to guess it from its neighbours.* Get it wrong, adjust slightly, try
again. Millions of times.

Nobody labels anything. Nobody explains anything. The newspapers are their own
answer key.

And out of that, all by himself, Robo works out that `oil` belongs next to
`crude` and `petroleum` — because those words keep turning up in the same
sentences. Nobody ever told him they were the same commodity.

He even learns to do sums with meaning:

> `japan` + `dollar` − `america` = **`tokyo`, `yen`**

Sit with that for a second. Robo has separated the idea of "a country" from the
idea of "that country's money", cleanly enough that you can subtract one and add
the other. He was never taught either idea.

> A linguist wrote the rule in 1957: *"You shall know a word by the company it
> keeps."* Grown-ups call Robo's method **Word2Vec**.

---

## 10. Rare words matter more · *TF-IDF*

Back to counting for a moment, because there is a fix worth having.

If Robo simply counts words, the winner is always `the`. His most important clue
is a word that means nothing.

So you teach him: **the rarer a word is, the more it tells you.**

> `the` appears in all 5 letters → almost worthless
> `fraud` appears in 1 letter → tells you a great deal

And here is the lovely bit: nobody writes the list of important words. Robo works
it out from the letters themselves. Show him insurance claims instead and he
discovers the important words in insurance claims, with no changes at all.

> Grown-ups call this **TF-IDF**.

---

## 11. Sorting the post · *classification*

Now Robo can finally do a real job.

You show him a few hundred letters that people have already sorted into three
piles: **loans**, **cards**, **fraud**. He studies them.

Then a new letter arrives and he puts it on the right pile.

You never gave him rules. You never said "if it says ATM then it's a card". He
worked out the clues himself — `card`, `atm`, `pin` for one pile; `stolen`,
`unauthorised` for another.

Which means when people start writing differently next year, you do not rewrite
his rules. You just show him newer letters.

**One thing to notice:** Robo is sometimes *right but unsure* — 60% confident. A
good system knows the difference between a confident answer and a guess, and
sends the guesses to a human.

> Grown-ups call this **classification**.

---

## 12. Is this person cross? · *sentiment analysis*

Now a different job: read the morning's letters and put the **angriest person at
the top**, so a human helps them first.

Robo is good at this. He knows `terrible` is bad and `wonderful` is good, and he
correctly notices that adding `not` flips everything around.

But look what happens with this one:

> *"I am extremely angry, my money has vanished and nobody will help me."*

Robo ranks it **third**. Below someone who waited forty minutes on the phone.

Why? Because he sees the words `help` and `money`, and those are *nice* words, so
they cancel out the anger. **Robo counts words. He does not understand
situations.**

He is genuinely useful and he just put your most desperate customer third.

**Both of those are true at the same time, and knowing that is the whole skill.**

> Grown-ups call this **sentiment analysis**.

---

## 13. Finding the facts · *named entity recognition*

New job. Robo reads:

> *"HDFC Bank approved a loan of Rs.45,00,000 to Priya Sharma in Mumbai on 12th
> June 2026."*

And pulls out:

| | |
|---|---|
| Priya Sharma | a person |
| HDFC Bank | a company |
| Mumbai | a place |
| 12th June 2026 | a date |

A messy paragraph has become tidy rows in a table. Do that to ten thousand
contracts and you have a database nobody had to type.

**But now the scary bit.** You ask Robo to hide the private details before a
letter goes to an outsider. He hands back:

> *"Please contact `[PERSON]` at the **Chennai** branch about her overdue payment
> of **Rs.12,500** due on `[DATE]`."*

It *looks* hidden. It has those square brackets in it. It would pass a glance.

But the town is still there. The amount is still there. Robo did not spot them,
so he did not hide them — and he did not mention it, because he did not know.

**Robo is guessing, not looking things up in a list. And when a guesser misses
something, it misses silently.**

> Grown-ups call this **named entity recognition**, or **NER**.

---

## 14. What job is each word doing? · *part-of-speech tagging*

Remember chapter 3, where Robo needed to know a word's job before he could look
it up? Here it is.

Robo learns to label every word: this is a *thing*, this is an *action*, this is
a *describing word*.

And it turns out each kind answers a different question about a letter:

- the **things** tell you what it is about — *loan, card, branch*
- the **actions** tell you what happened — *failed, rejected, delayed*
- the **describing words** tell you how they feel — *slow, unfair, brilliant*

Same letter, three questions, three answers.

> Grown-ups call this **part-of-speech tagging**.

---

## 15. Robo writes something · *n-grams*

Last job of the day, and it is the one that matters most.

You teach Robo to write, using the simplest possible method:

> Read lots of text. Every time you see two words together, **write down what came
> next.** To write something new: look at your last two words, look up what
> usually follows, pick one, and repeat.

That is it. That is the whole thing. And it works — sort of:

> *"brooklyn union gas co qtr feb net shr cts. donald houston administrator of
> usda inspection functions voids the law..."*

Every little bit sounds right. The whole thing is nonsense. It starts on a gas
company, wanders off to a food inspector, ends up somewhere else entirely.

**Here is exactly why, and it is the most important sentence in this whole
story.** When Robo picks word number forty, he can see words thirty-eight and
thirty-nine. **That is all.** Everything before that is gone.

He has a memory of two words. So he cannot stay on the subject, because he does
not know what the subject *is*.

Now — hold on to this: *"predict the next word, then repeat"* is also an
completely accurate description of ChatGPT. Same idea. The only thing that
changed is **how much the machine is allowed to remember**.

Fixing Robo's memory is the whole of Part Two.

> Grown-ups call this an **n-gram model**.

---

# PART TWO — Teaching Robo to Think

## 16. The guessing machine · *the neuron*

Time to stop giving Robo rules and let him work things out.

Here is the smallest possible learner. It looks at a few facts about a person —
their income, their debts, their history — and guesses whether to approve a loan.

At first it knows nothing and guesses randomly. You tell it: **wrong.** It shifts
its opinion the tiniest bit. You show it another. **Wrong again.** Shift again.

Do that three hundred times and something remarkable happens: it starts getting
them right. Nobody ever gave it a rule. It was simply corrected, over and over,
until it stopped being wrong.

**That is the entire idea behind every AI in this course.** Everything else is
more of it.

There is one fussy detail that matters: how *big* a shift to make each time. Too
big and it flails about. Too small and after three hundred tries it has barely
moved — and it will hand you a confident answer that is completely backwards.

> Grown-ups call one guessing machine a **neuron**, and the shift size the
> **learning rate**.

---

## 17. Lots of them together · *a neural network*

One guesser is not much. So you stack up hundreds and let them work together, and
you point them at the letters from chapter 11.

They learn to sort the post. Good.

Then you check properly, and find something uncomfortable. On letters they had
already seen: **100% right.** On brand-new letters: **69%.**

That gap is the machine having **memorised the answers instead of learning the
subject** — exactly like a pupil who learned last year's exam paper by heart. Ask
them last year's questions and they are brilliant. Ask this year's and they are
lost.

**Only the second number was ever real.**

And one more thing worth knowing. You race the big fancy network against the
simple little method from chapter 11 — and **the simple one wins**, using a tenth
as many moving parts.

Bigger is not automatically better. Try the simple thing first.

> Grown-ups call the memorising problem **overfitting**.

---

## 18. Reading in order · *RNN*

Everything so far has been order-blind, and here is why that is fatal.

An account has six transactions: −300, −200, −100, +100, +200, +300. Did it ever
go overdrawn?

- Money out first: −300, −500, −600 … **badly overdrawn**
- Money in first: +300, +500, +600 … **never once**

Same six numbers. Opposite answers. **Only the order is different.**

No machine that ignores order can *ever* tell those apart. Not a bigger one, not
a better-trained one. It is impossible, not difficult.

So you teach Robo to read **one thing at a time, remembering as he goes** — like
reading a story rather than glancing at a shopping list. Now order matters, and
he solves it easily.

> Grown-ups call this a **recurrent neural network**, or **RNN**.

---

## 19. Remembering the important bit · *LSTM*

Robo's new memory has a flaw: he writes everything on **one sticky note**. Every
new fact means rubbing out the old one.

By the end of a long letter, the first thing it said — which might have been the
whole point — has been rubbed out fifty times over.

So you give him three switches he can learn to flick:

- **Should I keep what I already remember?**
- **Should I write this new thing down?**
- **Should I act on it right now?**

Now he can hang on to *"this customer was flagged for fraud"* through fifty
sentences of small talk.

**An honest note:** when we measured this in class, the fancy version did **not**
beat the simple one. That contradicts the textbook, and we said so rather than
quietly rigging the test. Noticing when your measurement disagrees with the book
is worth more than memorising the book.

> Grown-ups call this an **LSTM**, and the switches **gates**.

---

## 20. The forger and the detective · *GAN*

A short detour, for a genuinely clever idea.

How do you teach a machine to *create* something, when there is no single right
answer to check against?

You use **two** machines and set them against each other.

- A **forger** makes fakes and tries to fool the other one
- A **detective** sees real and fake mixed together and tries to spot the fakes

Neither is ever told what "good" looks like. Every time the detective sharpens
up, the forger has to improve. Every time the forger improves, the detective
must sharpen up again.

Ours learned to invent realistic customer spending **without ever seeing a single
real amount**. That is genuinely useful in a bank: you cannot hand real customer
data to an outside company, but you can hand over convincing fakes.

It never caught on for language, though — you can nudge a number from 4.01 to
4.02, but there is nothing halfway between `loan` and `loans`.

> Grown-ups call this a **GAN**.

---

## 21. Everybody looks at everybody · *the transformer*

Here is the invention that changed everything. One paper, 2017, twelve pages.

The problem with reading one word at a time is not just forgetting. It is that
**word two cannot start until word one has finished**. A thousand-word document
means a thousand steps, in order, one after another. You could own the fastest
computer on earth and it would not help.

So somebody asked: what if we stop passing the message along a line, and let
**every word look at every other word directly, all at the same time?**

    Old way:  word1 → word2 → word3 → word4   (a relay race)
    New way:  everybody sees everybody         (one go)

Nothing is forgotten, because nothing has to travel. And it can all happen at
once, so a machine with ten thousand tiny brains can finally be put to work.

One problem: if everyone looks at once, **nobody knows who came first**. So each
position gets its own little name tag, and word order is handed back.

> Grown-ups call this a **transformer**, and the name tags **positional
> encoding**.

---

## 22. Looking things up in a library · *self-attention*

This is the heart of it. If you understand this chapter you understand modern AI.

Read this sentence and answer instantly:

> *"The bank approved the loan because **it** had a strong credit history."*

Does **it** mean the bank, or the loan?

You knew. **The loan.** And you knew by glancing back at the other words and
deciding which ones mattered. You paid *attention* to some and ignored the rest.

That is exactly what the machine does, and it works like looking something up in
a library:

- **What am I looking for?** — "I'm the word *it*, what do I refer to?"
- **What does each book advertise?** — every word says what it has to offer
- **What does the book actually say?** — the bit you take away

You compare what you want against what everything offers, then take a blend of
the contents, weighted by how well each one matched.

When we ran it, **it** pointed at **loan** with 45% of its attention, against 3%
for the runner-up. It got the pronoun right.

And here is the bit that matters practically: **you can read that.** You can look
at what the machine paid attention to. When it gets something wrong, this is one
of the very few windows into why.

> Grown-ups call this **self-attention**.

---

## 23. A committee, not one person · *multi-head attention*

One attention has one budget of 100% to spend. But understanding a sentence needs
several things at once — the grammar, the topic, the timing, who "it" refers to.
Spend 90% on grammar and you have 10% left for everything else.

So instead of one reader, you send **four**, each looking for something
different. Like giving the same contract to a lawyer, an accountant, a risk
officer and a customer-service manager. Each notices different things. Then they
meet and combine what they found.

**And the clever part: it costs nothing extra.** The four share the same amount of
attention between them rather than each getting their own. Four points of view
for the price of one.

> Grown-ups call this **multi-head attention**.

---

## 24. The reader and the writer · *encoder vs decoder*

Same machinery, arranged two ways, and the only difference is **what each word is
allowed to look at**.

- Let every word see **both sides** and you get a brilliant *reader*. It can fill
  in a blank using the words that come *after* it. Wonderful for sorting and
  searching, useless for writing.
- Let every word see **only what came before** and you get a *writer*. It cannot
  peek ahead — which is the point, because its whole job is guessing what comes
  next. If it could see the answer, it would learn nothing.

That single restriction is the entire difference between the two big families of
AI you have heard of.

> Grown-ups call them **encoder** and **decoder**.

---

## 25. Spelling anything with pieces · *sub-word tokens*

Back to chapter 1 for a moment, because there was a problem we ignored.

English has millions of words and new ones appear daily — brand names, typos,
product codes. A machine cannot have a slot for each one, and it would *still*
meet something new on its first day at work.

So it keeps common words whole and breaks rare ones into pieces:

> `loan` → `loan`
> `unaffordable` → `una` `ff` `ord` `able`

Fifty thousand pieces can now spell **any** word ever written, including your
surname. Nothing is ever unknown again.

**And this is the one that costs money.** You are charged per *piece*, not per
word. Which leads somewhere uncomfortable: the same sentence in Hindi costs
**seven times** as many pieces as in English, because the pieces were mostly
learned from English. Identical meaning, seven times the bill, and nothing warns
you.

> Grown-ups call these **tokens**, and the recipe **BPE**.

---

## 26. Studying versus sitting the exam · *training vs inference*

Two completely different activities, and people muddle them constantly.

- **Training** is studying. Slow, expensive, you do it once.
- **Using** it is sitting the exam. Fast, cheap, you do it thousands of times.

Studying costs about three times as much per go and needs four times the desk
space, because while you learn you must also keep track of *how* you were wrong.

Here is why it matters to a bank: training is a project with an end date.
**Using** it is a bill that arrives every month, for ever, and grows with every
customer who touches it.

> Grown-ups call the second one **inference**.

---

## 27. School, then job training · *pretraining and fine-tuning*

Nobody hires a graduate and starts by teaching them the alphabet.

- **School** is where a machine reads an enormous pile of ordinary text and learns
  what language *is*. Terribly expensive. **Somebody else already paid for it.**
- **Job training** is where you take that educated machine and teach it *your*
  work — your products, your categories, your way of writing.

We proved it costs almost nothing. Two machines, the same twelve examples, the
same maths. The one starting from scratch got **3 out of 6**. The one starting
from somebody else's education got **6 out of 6**.

What you borrow is not the answers. **It is the map from chapter 8.** Your twelve
examples only had to point at parts of a map that already existed.

> Grown-ups call these **pretraining** and **fine-tuning**.

---

## 28. Learning to be helpful · *instruction tuning and RLHF*

A freshly-schooled machine has read half the internet. So why can it not answer a
simple question?

Because it only ever learned **one** thing: *what text usually comes next?* And on
the internet, a question is very often followed by… another question. An FAQ
page. A quiz. So that is what you get. It is not broken — it is doing its job
perfectly.

So you show it thousands of examples of *"someone asks, someone answers well"*
until it learns that a request is meant to be **obeyed**.

Then one more round. For lots of questions there is no single right answer, only
better and worse ones. You cannot write down the target — but a person can point
at the better of two. Do that enough and it learns what people *prefer*.

**And now the warning, which is the most important thing in Part Two.**

We asked our machine what an EMI is. It answered beautifully — clear, confident,
nicely laid out. It said EMI stands for *"Equity Minimum Payment."*

It does not. It stands for Equated Monthly Instalment.

We asked again, slightly differently. This time it said *"Equity Mobilization
Mortgage."*

**Two different inventions, from one machine, in one run, both delivered with
total confidence.** It is not misremembering a fact — there is no fact in there to
misremember. It is producing text *shaped like* a definition, which is a
completely different thing.

Nobody ever trained it to be *true*. They trained it to be *helpful*, *fluent*
and *liked*. Those are not the same, and only one of them was ever measured.

> Grown-ups call these **instruction tuning** and **RLHF**.

---

## 29. Big brains and small brains · *LLM vs SLM*

The only difference between a "large" and a "small" model is how many adjustable
numbers it holds. There is no agreed line between them, and the line has moved
twice in two years.

What actually decides which you use:

- **Where can it run?** A phone, a laptop, or a room full of expensive machines
- **What does it cost every time somebody uses it?**
- **Is your customers' data even allowed to leave the building?**

That last one settles more arguments in a bank than any test score. **A small
model you are allowed to use beats a brilliant one you are not.**

And a genuine surprise: in a small model, most of those numbers are not doing
any thinking at all. They are the *dictionary* — one row for every word-piece it
knows. In one model we opened up, **over 60%** was dictionary.

> Grown-ups call them **LLM** and **SLM**.

---

## 30. Choosing your helper · *model selection*

You would not hire a barrister to answer the phone.

We priced the exact same job — reading one complaint, deciding which team gets
it — across six real machines at real prices. Same task, same words, same number
of customers.

**The dearest cost more than a hundred times the cheapest.**

Nobody notices that when they try it ten times to see if it works. Everybody
notices it three months later.

So the order to decide in:

1. **Is the data allowed to leave the building?** If not, everything else is moot
2. **Can it even read a document this long?** Pass or fail, not a preference
3. **Get fifty real examples with known right answers** — without this, everything
   after is just opinion
4. **Try the cheapest believable one first.** It very often passes
5. **Only pay more where you measured it failing**

Step 3 is the one everybody skips. Skip it and the argument gets won by whoever
is most senior in the room instead of by evidence.

> Grown-ups call this **model selection**.

---

## 31. What Robo is for — and what he must never do · *business use*

The last chapter, and the one to remember.

**Robo is very good at words. He is very bad at truth.**

So put him where the work is *reading, rewriting, summarising, sorting and
drafting* — messy language that nobody enjoys wading through, where a person
still signs the final answer, and where a mistake can be spotted and undone.

And keep him well away from:

- **Deciding who gets a loan.** A customer has a right to know *why* they were
  refused, and "the computer said so" is not a reason.
- **Any number that gets published.** Interest, capital, regulatory figures.
  Arithmetic belongs in code you can test, not in a machine that produces
  plausible-looking digits.
- **Anything a regulator can ask you to reproduce exactly.** Ask twice, get two
  answers.
- **The final call on fraud or sanctions.** He can write up the case for the
  investigator. He cannot *be* the investigator.

Notice the pattern. **Robo may draft, summarise and explain around every one of
those. He simply may not decide.**

Keep that one sentence and you will keep most projects on the right side of the
line.

---

# The end of the beginning

Thirty-one chapters, and it reduces to three ideas:

> **Cut the text into pieces. Turn the pieces into places on a map. Guess the
> next piece, then repeat.**

That is chapters 1, 8 and 15. Everything since has been making those three work
better and faster — and it is still, genuinely, all that ChatGPT does.

What Robo still cannot do is just as short. He cannot see your bank's documents.
He cannot pick up a tool and *act*. He cannot remember yesterday. And nobody has
checked whether he is any good.

**Those four gaps are the rest of the course.**
