# 02 - Rule-Based Systems vs. Machine Learning

## 1. Introduction

In this lesson, we learn the difference between two approaches to building intelligent systems:

1. Rule-Based Systems
2. Machine Learning Systems

We will use an email spam filter as an example to understand how both approaches work.

Imagine you want to build a system that automatically identifies whether an email is:

- Spam: Unwanted or suspicious email.
- Ham: A normal, legitimate email.

There are two ways to solve this problem.

---

## 2. Rule-Based Systems

A rule-based system uses predefined instructions written by a developer to make decisions.

Instead of learning from data, the system follows rules that we explicitly define.

### Example: Building a Spam Filter Using Rules

We can define rules such as:

- If the email contains the word "FREE", classify it as spam.
- If the email contains "WIN MONEY", classify it as spam.
- If the sender is suspicious, classify it as spam.
- If the email contains "deposit", classify it as spam.

### Python Example

```python
def spam_filter(email):
    spam_words = ["free", "win money", "deposit"]

    for word in spam_words:
        if word in email.lower():
            return "Spam"

    return "Ham"


email = "Congratulations! You won free money"

result = spam_filter(email)

print(result)
```

Output:

```text
Spam
```

### Problems with Rule-Based Systems

Initially, this approach works well. However, problems appear as the system grows.

For example:

1. Spammers continuously change their messages.
2. New spam patterns appear.
3. Existing rules become outdated.
4. Developers must constantly create and update rules.
5. The system becomes difficult to maintain.

Eventually, we end up in a continuous cycle of modifying rules.

This problem is sometimes called the **rule maintenance problem**.

**Main limitation:** Rule-based systems depend on developers manually defining and maintaining the rules.

---

## 3. Machine Learning Approach

Instead of manually defining every rule, we can use Machine Learning.

Machine Learning allows a system to learn patterns from historical examples.

For our spam filter, we collect many emails that have already been classified as:

- Spam (1)
- Ham (0)

We then train a Machine Learning model using these examples.

The model learns which characteristics are associated with spam emails.

### Machine Learning Workflow

A typical Machine Learning process has five stages:

1. Collect the data.
2. Extract features.
3. Train the model.
4. Apply the trained model.
5. Make predictions.

---

## 4. Step 1: Collect the Data

First, we need historical email data.

We can collect emails using the spam-reporting functionality in an email system.

For example:

| Email                                  | Actual classification |
| -------------------------------------- | --------------------- |
| Congratulations! You won a prize.      | Spam                  |
| Meeting scheduled for tomorrow.        | Ham                   |
| Claim your free money now.             | Spam                  |
| Please review the project report.      | Ham                   |
| Transfer money to receive your reward. | Spam                  |

The collected emails should have known classifications.

These classifications are called **labels** or **targets**.

For this example:

- Spam = 1
- Ham = 0

The more representative and correctly labeled data we collect, the better opportunity the model has to learn useful patterns.

---

## 5. Step 2: Define and Extract Features

After collecting the data, we need to extract useful information from each email.

These characteristics are called **features**.

Instead of giving the entire email directly to our simple model, we can start by extracting information that might help distinguish spam from legitimate emails.

### Example Features

We can define six features:

| Feature   | Description                                            |
| --------- | ------------------------------------------------------ |
| Feature 1 | Is the email title length greater than 10?             |
| Feature 2 | Is the email body length greater than 10?              |
| Feature 3 | Is the sender `promotions@online.com`?                 |
| Feature 4 | Is the sender `hpYOSKmL@test.com`?                     |
| Feature 5 | Is the sender domain `test.com`?                       |
| Feature 6 | Does the email description contain the word `deposit`? |

Each feature produces either:

- True (1)
- False (0)

These are called **binary features** because they have only two possible values.

### Example: Feature Extraction

Suppose we receive this email:

```text
From: promotions@online.com
Subject: Free money available
Body: Deposit money today to receive your reward.
```

After extracting the features, we might get:

```python
features = [1, 1, 1, 0, 0, 1]
```

This means:

| Feature                         | Value | Explanation |
| ------------------------------- | ----: | ----------- |
| Title length > 10               |     1 | True        |
| Body length > 10                |     1 | True        |
| Sender is promotions@online.com |     1 | True        |
| Sender is hpYOSKmL@test.com     |     0 | False       |
| Domain is test.com              |     0 | False       |
| Body contains deposit           |     1 | True        |

Therefore, this email is represented by:

```python
X = [1, 1, 1, 0, 0, 1]
```

Its known classification could be:

```python
y = 1
```

Because it is spam.

### Understanding X and y

Remember our previous lesson:

- X = Features (input information).
- y = Target (the correct output).

For this spam filter:

```python
X = [
    [1, 1, 1, 0, 0, 1],
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 1, 1],
    [1, 1, 0, 0, 0, 0]
]

y = [1, 0, 1, 0]
```

Each row in X represents one email.

Each corresponding value in y represents its actual classification.

---

## 6. Step 3: Training the Model

Now that we have extracted the features and collected the correct labels, we can train a Machine Learning model.

Training is also called **fitting a model**.

During training, the algorithm learns relationships between the features and their corresponding labels.

For example, it may learn that:

- Certain sender addresses are strongly associated with spam.
- Certain words appear frequently in spam emails.
- Some combinations of features are more likely to indicate spam.

### Understanding Model Weights

A model can learn numerical weights that represent how strongly individual features contribute to its prediction.

For example, a simplified mathematical representation could be:

```text
score =
    (feature_1 * weight_1) +
    (feature_2 * weight_2) +
    (feature_3 * weight_3) +
    ...
```

The model learns suitable weights from the training data.

In a logistic regression classifier, the resulting score is transformed into a probability between 0 and 1.

For example:

```text
Spam probability = 0.85
```

This means the model estimates an 85% probability that the email belongs to the spam class.

**Important:** The model does not simply memorize our manually written rules. It learns parameters from examples.

---

## 7. Step 4: Apply the Model

After training, we can use the model to classify new emails.

Suppose a new email arrives:

```text
From: unknown@example.com
Subject: Congratulations, claim your reward
Body: Deposit money to receive your prize.
```

We extract its features and provide them to the trained model.

The model returns a probability:

```text
Spam probability = 0.85
```

But how do we decide whether the email is spam or ham?

We use a **threshold**.

### Understanding the Threshold

A threshold is a decision boundary used to convert a predicted probability into a class.

For example, we choose:

```python
threshold = 0.5
```

Our decision rule:

- If probability >= 0.5, classify as Spam (1).
- If probability < 0.5, classify as Ham (0).

### Examples

| Predicted probability | Classification |
| --------------------: | -------------- |
|                  0.95 | Spam           |
|                  0.85 | Spam           |
|                  0.60 | Spam           |
|                  0.50 | Spam           |
|                  0.30 | Ham            |
|                  0.10 | Ham            |

The threshold is configurable. In a real spam filter, we may adjust it depending on whether we want to reduce false spam detections or catch more spam emails.

---

## 8. Complete Machine Learning Workflow

Let's summarize everything in one diagram.

```text
             COLLECT DATA
                  |
                  v
          HISTORICAL EMAILS
                  |
                  v
          EXTRACT FEATURES
                  |
                  v
            FEATURES (X)
                  +
             LABELS (y)
                  |
                  v
            TRAIN MODEL
                  |
                  v
            TRAINED MODEL
                  |
                  v
          NEW EMAIL ARRIVES
                  |
                  v
          EXTRACT FEATURES
                  |
                  v
          MODEL PREDICTION
                  |
                  v
          SPAM PROBABILITY
                  |
                  v
          APPLY THRESHOLD
                  |
             +----+----+
             |         |
          SPAM        HAM
```

---

## 9. Rule-Based Systems vs. Machine Learning

| Rule-Based Systems                                      | Machine Learning                              |
| ------------------------------------------------------- | --------------------------------------------- |
| Developers define the rules.                            | Algorithms learn patterns from data.          |
| Rules are manually maintained.                          | Model parameters are learned during training. |
| Does not learn automatically from examples.             | Can learn from training examples.             |
| Becomes difficult to maintain with many changing rules. | Can adapt by retraining with new data.        |
| Good for simple, predictable conditions.                | Useful for complex patterns.                  |

### When Should We Use Each Approach?

**Rule-Based Systems:**

- When requirements are simple and clearly defined.
- When decisions must follow explicit business rules.
- When the logic does not need to be learned from data.

**Machine Learning:**

- When patterns are difficult to define manually.
- When sufficient representative training data is available.
- When predictions need to generalize to new examples.

Note: Machine Learning models still require maintenance, monitoring, and sometimes retraining. They do not automatically adapt to every change in the real world.

---

## 10. Key Takeaways

1. Rule-based systems use manually defined instructions.
2. Machine Learning learns patterns from historical data.
3. Collecting quality data is an important part of ML.
4. Features represent the characteristics of an object.
5. Labels represent the correct outputs in a supervised learning dataset.
6. Feature extraction converts raw information into useful model inputs.
7. Training is also called fitting a model.
8. During training, an algorithm learns model parameters such as weights.
9. During prediction, the trained model generates an output for new data.
10. A threshold converts predicted probabilities into class decisions.

---

## 11. Practical Exercises

### Exercise 1: Understand Rule-Based Systems

Create a simple Python spam filter using manually defined rules.

Requirements:

- Detect the word `free`.
- Detect the phrase `win money`.
- Detect the word `deposit`.
- Return `Spam` if any condition matches.
- Otherwise, return `Ham`.

### Exercise 2: Extract Features

Given the following email:

```text
From: promotions@online.com
Subject: Special promotion available
Body: Deposit today to receive your free reward.
```

Identify the six features from this lesson.

Represent them as a binary list.

Example:

```python
features = [1, 1, 1, 0, 0, 1]
```

### Exercise 3: Understand Classification

Suppose your trained model produces these probabilities:

```python
probabilities = [0.95, 0.20, 0.75, 0.40, 0.60]
```

Using a threshold of 0.5:

1. Which emails are spam?
2. Which emails are ham?
3. What happens if we increase the threshold to 0.8?

### Exercise 4: Explain the Difference

Explain in your own words:

1. Why do rule-based systems become difficult to maintain?
2. Why does Machine Learning need historical data?
3. What is feature extraction?
4. What happens during model training?
5. Why do we use a threshold?
