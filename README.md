# Titanic Survival Prediction 

I wanted to work with something rooted in actual history instead of just abstract numbers in a CSV, and the Titanic dataset kept coming up. Turns out it's basically the "Hello World" of machine learning — everyone does it, but now I get why. It's messy enough to force you to actually learn data cleaning, but small enough that you're not fighting your laptop for three hours every time you run a cell.

## What this project does

Predicts whether a passenger survived the Titanic disaster based on stuff like their age, sex, ticket class, fare paid, and where they boarded. Classic binary classification — survived (1) or didn't (0).

## The data

Used the standard Kaggle Titanic `train.csv`, split into training and testing sets myself (no separate test.csv used here — just an 80/20 split on the same file).

Columns I kept:
- `Pclass` — ticket class (turns out this matters a LOT, more on that below)
- `Sex` — mapped to 0 (male) / 1 (female)
- `Age`
- `SibSp` / `Parch` — family aboard
- `Fare`
- `Embarked` — port of boarding, mapped to 0 (S) / 1 (C) / 2 (Q)

Columns I dropped:
- `PassengerId` — just an index, no predictive value
- `Name` — raw text, not usable as-is
- `Ticket` — messy, mostly unique strings
- `Cabin` — ~77% missing, not enough there to meaningfully fill in

## Cleaning steps

- Dropped `Cabin` entirely.
- Filled missing `Age` values with the column mean.
- Filled the 2 missing `Embarked` values with the mode (most common port).
- Converted `Sex` and `Embarked` from text to numbers using `.replace()`, so the model can actually work with them.

## Bumps along the way (because there were a few)

- Spent a solid while confused about why `fillna(..., inplace=True)` wasn't actually updating my Age column. Turns out newer pandas doesn't always let inplace ops on a single-column slice stick — reassigning it (`df['Age'] = df['Age'].fillna(...)`) is the safer move now.
- `sns.countplot('Survived')` broke on me — seaborn stopped accepting positional column args at some point, so everything needed to switch to `x='Survived'`.
- Got a `ConvergenceWarning` from logistic regression on the default settings — fixed by bumping `max_iter` up to 1000.
- Mixed up `histplot` and `countplot` for a bit — `histplot` with overlapping colors was giving me a confusing grey blend where male/female bars overlapped, switched to `multiple='stack'` to make it readable.

## What I found

Nothing shocking if you know the history, but seeing it in the data still hits different:
- Being female massively increased your odds of survival.
- Being in first class also helped a lot — money and lifeboat priority apparently went hand in hand.
- Men in third class had it the worst, by a wide margin.

Basically "women and children first" wasn't just a saying — it shows up clearly in the numbers.

## Model

Logistic Regression, trained with an 80/20 train-test split (`random_state=2` for reproducibility). Nothing fancy — wanted to get the fundamentals solid (sigmoid, cross-entropy, gradient descent, all that) before reaching for anything more complex.

Checked accuracy on both the training set and the held-out test set to make sure the model wasn't just memorizing.

## Why I'm doing this

Honestly, building stuff like this beats watching tutorials for me — I learn way faster when I'm the one hitting the errors and figuring out why something silently didn't work (looking at you, `inplace=True`). This is part of a bigger push to get genuinely good at ML from first principles, not just copy-pasting from Stack Overflow.

More projects coming as I go.