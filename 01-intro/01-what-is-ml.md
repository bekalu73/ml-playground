# 01 - What Is Machine Learning?

## 1. What Is Machine Learning?

Machine Learning (ML) is a field of Artificial Intelligence (AI) that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed with rules for every situation.

In traditional programming, we write instructions that tell a computer exactly what to do.

In Machine Learning, instead of manually writing all the rules, we provide examples (data), and an algorithm learns patterns from those examples.

### Real-World Example: Car Price Prediction

Imagine you want to predict the selling price of a used car.

An experienced car dealer can estimate a car's price by looking at its characteristics:

- Brand
- Model
- Year
- Mileage
- Engine size
- Condition

The dealer uses experience and knowledge to identify patterns and estimate the price.

Machine Learning does something similar.

Instead of relying on a human expert, we provide historical car data containing car characteristics and their actual selling prices. An ML algorithm learns relationships between these characteristics and prices.

After learning, it can estimate the price of a car it has never seen before.

**The main idea:** Machine Learning extracts useful patterns from historical data and uses those patterns to make predictions about new data.

---

## 2. Important Machine Learning Terminologies

To understand Machine Learning, you must understand five fundamental concepts:

1. Features
2. Target
3. Label
4. Model
5. Prediction

### 2.1 Features

Features are the input information or characteristics that describe an object.

In the car price prediction example, features describe the car.

| Feature     | Example   |
| ----------- | --------- |
| Brand       | Toyota    |
| Model       | Corolla   |
| Year        | 2018      |
| Mileage     | 75,000 km |
| Engine size | 1.8 L     |
| Condition   | Good      |

Features are the information we provide to a Machine Learning model to help it make predictions.

**Remember:** Features are the inputs (X).

### 2.2 Target

The target is the value we want our Machine Learning model to predict.

For our car price prediction example:

- Features: Brand, model, year, mileage, engine size.
- Target: Selling price.

For example:

| Brand  | Year | Mileage |   Price |
| ------ | ---: | ------: | ------: |
| Toyota | 2018 |  75,000 | $12,000 |
| Honda  | 2019 |  60,000 | $14,000 |
| BMW    | 2020 |  40,000 | $25,000 |

Our goal is to predict the price using the other columns.

**Remember:** The target is the output we want to predict (y).

### 2.3 Label

A label is another term commonly used for the target value, particularly in classification problems.

For example:

| Email                          | Label    |
| ------------------------------ | -------- |
| You won a free prize!          | Spam     |
| Meeting scheduled for tomorrow | Not Spam |
| Claim your free money          | Spam     |

Here, the label tells us whether an email is spam or not.

**Important distinction:**

- Target: Commonly used for the value we want to predict.
- Label: Often used for the known target in a labeled dataset, especially classification.

The terms are frequently used interchangeably.

### 2.4 Model

A model is the result of the Machine Learning training process.

It contains patterns and relationships learned from the training data.

For example, after training a model with thousands of historical car records, it might learn that:

- Newer cars generally have higher prices.
- Cars with higher mileage generally have lower prices.
- Some brands retain their value better than others.

The model uses these learned relationships to estimate prices for new cars.

**Remember:** A model is the learned result of the training process.

### 2.5 Prediction

A prediction is the output generated when we provide new input data to a trained model.

For example:

We have a new car:

- Brand: Toyota
- Model: Corolla
- Year: 2021
- Mileage: 30,000 km

We provide these features to our trained model.

The model might predict:

**Estimated price: $18,000**

This estimated price is called a prediction.

---

## 3. How Machine Learning Works

Machine Learning generally involves two important stages:

1. Training a model.
2. Using the trained model to make predictions.

### 3.1 Model Training

Training is the process of teaching a Machine Learning algorithm to identify patterns in historical data.

During training, we provide:

- Features (X)
- Target (y)

The algorithm analyzes the relationship between the features and the target and learns a mathematical representation of those relationships.

**Training process:**

Features (X) + Target (y) → Machine Learning Algorithm → Trained Model

Example:

| Year | Mileage | Actual Price |
| ---- | ------: | -----------: |
| 2018 |  75,000 |      $12,000 |
| 2019 |  60,000 |      $14,000 |
| 2020 |  40,000 |      $17,000 |

The algorithm learns how car characteristics relate to selling prices.

The result is a trained model.

### 3.2 Model Prediction

After training, we can use the model to predict the target for new, previously unseen data.

At this stage, we only provide features. We do not provide the target because that is exactly what we want to predict.

**Prediction process:**

New Features (X) + Trained Model → Predicted Target (ŷ)

Example:

| Year | Mileage |
| ---- | ------: |
| 2021 |  30,000 |

The model receives these features and predicts:

Predicted price = $18,000

The actual selling price is unknown when making the prediction.

---

## 4. Training vs. Prediction

Understanding the difference between training and prediction is fundamental.

| Training                         | Prediction                   |
| -------------------------------- | ---------------------------- |
| Learns patterns from data        | Uses learned patterns        |
| Requires features (X)            | Requires features (X)        |
| Requires known target (y)        | Does not require target      |
| Produces a trained model         | Produces predictions         |
| Happens during model development | Happens when using the model |

**The most important difference:**

During training, we provide both features and known targets so the algorithm can learn.

During prediction, we provide only features because we want the model to estimate the unknown target.

---

## 5. A Practical Python Example

Let's understand these concepts using a simple Python example.

```python
import pandas as pd

# Historical training data
data = {
    "year": [2018, 2019, 2020, 2021, 2022],
    "mileage": [75000, 60000, 40000, 30000, 20000],
    "price": [12000, 14000, 17000, 19000, 22000]
}

df = pd.DataFrame(data)

print(df)
```

### Step 1: Identify Features and Target

```python
# Features (inputs)
X = df[["year", "mileage"]]

# Target (output)
y = df["price"]
```

Here:

- X contains the car's characteristics.
- y contains the actual car prices.

### Step 2: Train a Model

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X, y)
```

The `fit()` method trains the model using the features and their corresponding target values.

### Step 3: Make a Prediction

```python
new_car = pd.DataFrame({
    "year": [2023],
    "mileage": [15000]
})

prediction = model.predict(new_car)

print(prediction)
```

The model predicts the estimated price of the new car.

**Important:** This is a simplified educational example. Real-world car price prediction requires more features, better data preparation, and proper model evaluation.

---

## 6. Other Real-World Applications of Machine Learning

| Application               | Features (X)                          | Target (y)          |
| ------------------------- | ------------------------------------- | ------------------- |
| House price prediction    | Location, size, bedrooms              | House price         |
| Email classification      | Email content, sender, subject        | Spam / Not Spam     |
| Customer churn prediction | Customer activity, subscription       | Churn / No Churn    |
| Fraud detection           | Transaction amount, location, history | Fraud / Not Fraud   |
| Movie recommendation      | User preferences, movie history       | Recommended movie   |
| Loan approval prediction  | Income, credit history, debt          | Approved / Rejected |

Machine Learning is useful whenever we have data containing patterns that can help us make predictions or decisions.

---

## 7. Key Takeaways

1. Machine Learning allows computers to learn patterns from data.
2. Features are the input characteristics used to make predictions.
3. The target is the value we want to predict.
4. A label is another term for a known target value.
5. A model is the result of training a Machine Learning algorithm.
6. Training requires features and known targets.
7. Prediction uses a trained model and new features.
8. The goal is to make useful predictions about previously unseen data.

---

## 8. Exercises

Try answering these questions without looking at the notes.

### Exercise 1: Identify Features and Target

You are building a Machine Learning model to predict house prices.

Your dataset contains:

- House size
- Number of bedrooms
- Number of bathrooms
- Location
- House price

**Questions:**

1. What are the features?
2. What is the target?
3. During training, which information do you provide to the algorithm?
4. During prediction, which information do you provide?

### Exercise 2: Customer Churn Prediction

A telecommunications company wants to predict whether customers will leave its service.

The dataset contains:

- Customer age
- Monthly charges
- Contract type
- Internet service
- Number of support calls
- Churn status

**Questions:**

1. Identify the features.
2. Identify the target.
3. Is this a regression or classification problem?
4. What possible labels can the target have?

### Exercise 3: Spam Detection

You want to build an email spam detection system.

**Questions:**

1. What information could be used as features?
2. What is the target?
3. What does the trained model learn?
4. What happens when you provide a new email?

### Exercise 4: Explain in Your Own Words

Without copying the definitions, explain:

1. What is Machine Learning?
2. What is a feature?
3. What is a target?
4. What is a model?
5. What is the difference between training and prediction?

---

## 9. Knowledge Checklist

Before moving to the next lesson, make sure you can explain:

- [ ] What Machine Learning is.
- [ ] The difference between traditional programming and Machine Learning.
- [ ] What features are.
- [ ] What targets and labels are.
- [ ] What a Machine Learning model is.
- [ ] How model training works.
- [ ] How prediction works.
- [ ] The difference between training and prediction.
- [ ] How to identify X and y in a dataset.
- [ ] How to train a simple model using Scikit-learn.

---

**My Learning Goal**

I want to understand the concepts, not just memorize definitions or copy code. I will practice each topic, answer the exercises independently, and explain what I have learned in my own words.
