# ML Zoomcamp – Introduction to Machine Learning

## Part 5: Model Selection Process

## 1. What Is Model Selection?

**Model selection** is the process of comparing different machine learning models and choosing the one that performs best on unseen data.

In machine learning, we rarely know in advance which algorithm will perform best for a particular problem.

For example, suppose we want to predict whether a customer will purchase a product.

We might experiment with:

- Logistic Regression
- Decision Tree
- Random Forest
- Neural Network

We train these models, evaluate their performance, and select the most suitable one.

However, selecting a model based only on its performance on training data is not reliable. We need separate datasets to evaluate how well it generalizes to new data.

### Important terminology

| Term           | Meaning                                    |
| -------------- | ------------------------------------------ |
| Model          | A mathematical function learned from data  |
| Features (X)   | Input variables used to make predictions   |
| Target (y)     | The actual value we want to predict        |
| Prediction (ŷ) | The value predicted by a model             |
| Training       | The process of learning patterns from data |
| Evaluation     | Measuring how well a model performs        |
| Generalization | The ability to perform well on unseen data |

---

## 2. Understanding the Model Selection Process

Suppose we have:

- A dataset containing features X.
- Target values y.
- A machine learning algorithm represented by g.

The model learns a relationship between X and y.

Mathematically:

\[
g(X) = \hat{y}
\]

Where:

- \(g\): Trained model.
- \(X\): Input features.
- \(\hat{y}\): Predicted values.

Our objective is to find a model that makes accurate predictions on data it has never seen before.

### Steps to evaluate a model

1. Extract the training features: `X_train`.
2. Extract the training targets: `y_train`.
3. Train the model using `X_train` and `y_train`.
4. Extract validation features: `X_val`.
5. Use the trained model to predict: `y_pred`.
6. Compare predictions with actual validation targets: `y_val`.
7. Calculate an evaluation metric, such as accuracy.

### Example

Imagine we have a classification model predicting whether customers will purchase a product.

| Predicted probability | Predicted class | Actual class |
| --------------------: | --------------: | -----------: |
|                   0.8 |               1 |            1 |
|                   0.7 |               1 |            0 |
|                   0.6 |               1 |            1 |
|                   0.1 |               0 |            0 |
|                   0.9 |               1 |            1 |
|                   0.6 |               1 |            0 |

The model correctly predicts 4 out of 6 examples.

Accuracy:

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}
\]

\[
Accuracy = \frac{4}{6} = 0.667
\]

Therefore, the model achieves approximately **66.7% accuracy**.

Note: A predicted probability is converted into a class using a threshold. With a threshold of 0.5, probabilities greater than or equal to 0.5 become class 1.

---

## 3. Comparing Different Machine Learning Models

We can train multiple algorithms using the same training dataset and evaluate them using the same validation dataset.

Example:

| Model | Algorithm           | Validation Accuracy |
| ----- | ------------------- | ------------------: |
| g1    | Logistic Regression |                 66% |
| g2    | Decision Tree       |                 60% |
| g3    | Random Forest       |                 67% |
| g4    | Neural Network      |                 80% |

Based on validation accuracy, the Neural Network is the best-performing model.

However, there is an important problem we need to understand before trusting this result.

---

## 4. Multiple Comparison Problem

The **multiple comparison problem** occurs when we evaluate many models on the same validation dataset and select the one with the highest performance.

The winning model might perform well simply because it got lucky on that particular validation dataset.

It does not necessarily mean that the model will perform equally well on new, unseen data.

### Example

Imagine testing 20 different models.

Each model has slightly different predictions. Eventually, one model achieves 95% validation accuracy.

But that model might have benefited from random characteristics of the validation dataset.

When evaluated on another dataset, its accuracy might drop significantly.

### Why is this a problem?

- We may select a model that performs well only on the validation dataset.
- We may overestimate the model's real-world performance.
- Repeated experimentation can indirectly cause overfitting to the validation dataset.

### Solution

Introduce a third dataset called the **test dataset**.

This gives us three separate datasets:

1. Training dataset
2. Validation dataset
3. Test dataset

The test dataset is kept separate during model selection.

---

## 5. Training, Validation, and Test Split

The most common approach is to divide the original dataset into three parts.

A simple example is:

| Dataset    | Percentage | Purpose                                |
| ---------- | ---------: | -------------------------------------- |
| Training   |        60% | Train machine learning models          |
| Validation |        20% | Compare models and select the best one |
| Test       |        20% | Evaluate the final selected model      |

These percentages are examples, not fixed requirements. Other common splits include 70/15/15 and 80/10/10.

### 5.1 Training Dataset

The training dataset is used to teach the model.

The algorithm learns patterns and relationships between features and target values.

Example:

```python
model.fit(X_train, y_train)
```

### 5.2 Validation Dataset

The validation dataset is used to evaluate different models during experimentation.

We use it to:

- Compare algorithms.
- Select the best model.
- Tune hyperparameters.
- Evaluate different feature combinations.

Example:

```python
y_pred = model.predict(X_val)
```

Then calculate accuracy:

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_val, y_pred)

print(accuracy)
```

### 5.3 Test Dataset

The test dataset is used for the final evaluation of the selected model.

It simulates how the model might perform on genuinely unseen data.

Important rules:

- Do not train models using the test dataset.
- Do not use test results to repeatedly select or tune models.
- Evaluate the test dataset after finalizing the model selection process.

Example:

```python
y_test_pred = model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

print(test_accuracy)
```

---

## 6. Comparing Validation and Test Performance

Suppose we evaluate four different models.

| Model               | Validation Accuracy | Test Accuracy |
| ------------------- | ------------------: | ------------: |
| Logistic Regression |                 66% |             - |
| Decision Tree       |                 60% |             - |
| Random Forest       |                 67% |             - |
| Neural Network      |                 80% |           79% |

The Neural Network achieves:

- Validation accuracy: 80%
- Test accuracy: 79%

The results are very close.

This suggests that the model performs consistently on both datasets and that its validation performance was not simply the result of getting lucky.

However, similar accuracy does not guarantee perfect generalization. We should also consider the dataset size, class distribution, and other evaluation metrics.

### What if validation and test accuracy are very different?

For example:

- Validation accuracy: 90%
- Test accuracy: 65%

This may indicate:

- Overfitting to the validation dataset through repeated experimentation.
- Distribution differences between validation and test datasets.
- A dataset splitting problem.
- Unstable model performance.

We should investigate before trusting the model.

---

## 7. The Complete Model Selection Process

Here are the six main steps:

### Step 1: Split the dataset

Divide the original dataset into:

- 60% training
- 20% validation
- 20% testing

### Step 2: Train different models

Train multiple algorithms using the training dataset.

### Step 3: Evaluate models

Apply each trained model to the validation dataset.

Compare their predictions with the actual validation targets.

Repeat this process for different models and configurations.

### Step 4: Select the best model

Choose the model that performs best according to the selected evaluation metric.

### Step 5: Evaluate on the test dataset

Apply the selected model to the test dataset.

### Step 6: Analyze the results

Compare validation and test performance.

If the results are reasonably consistent, we have stronger evidence that the model generalizes well.

---

## 8. Alternative Approach: Combining Training and Validation Datasets

There is another approach that allows us to use more data for the final model.

Instead of keeping the original training dataset unchanged, we combine the training and validation datasets after selecting the best model.

### Why do this?

The validation dataset was used to select the model, but we no longer need it for model selection once that decision is finalized.

By combining the training and validation datasets, we provide more examples to the final model.

### Steps

1. Split the original dataset into training, validation, and test sets.
2. Train different models using the training dataset.
3. Evaluate the models using the validation dataset.
4. Select the best-performing model.
5. Combine the training and validation datasets.
6. Retrain the selected algorithm using the combined dataset.
7. Evaluate the final model using the untouched test dataset.

### Python example

```python
import numpy as np

# Combine training and validation features
X_train_full = np.concatenate(
    [X_train, X_val]
)

# Combine training and validation targets
y_train_full = np.concatenate(
    [y_train, y_val]
)

# Train the selected model again
best_model.fit(
    X_train_full,
    y_train_full
)

# Final evaluation
y_test_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

print("Test Accuracy:", test_accuracy)
```

### Important consideration

Any preprocessing steps, such as scaling, imputation, and feature selection, must also be fitted correctly using the combined training and validation data.

The test dataset must remain untouched until final evaluation.

This approach can improve the final model by allowing it to learn from more examples.

---

## 9. Important Concepts to Remember

| Concept                     | Explanation                                                                 |
| --------------------------- | --------------------------------------------------------------------------- |
| Model Selection             | Choosing the best-performing model among alternatives                       |
| Training Set                | Data used to train the model                                                |
| Validation Set              | Data used to compare models and tune parameters                             |
| Test Set                    | Data used for final evaluation                                              |
| Multiple Comparison Problem | Risk of selecting a model that got lucky on validation data                 |
| Generalization              | Ability to perform well on unseen data                                      |
| Overfitting                 | Learning training-specific patterns instead of general patterns             |
| Accuracy                    | Percentage of correct predictions                                           |
| Data Leakage                | Using information during training or selection that should not be available |

### Training vs Validation vs Test

Remember this simple distinction:

- Training: Learn.
- Validation: Choose.
- Testing: Verify.

---

## 10. Practical Example Using Scikit-learn

Let's implement a simple classification experiment using the Iris dataset.

### Step 1: Import libraries

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
```

### Step 2: Load the dataset

```python
iris = load_iris()

X = iris.data
y = iris.target
```

### Step 3: Split into training, validation, and test sets

First, separate the test set.

```python
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Then split the remaining 80% into training and validation.

```python
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)
```

We now have:

- 60% training data.
- 20% validation data.
- 20% test data.

### Step 4: Define different models

```python
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    )
}
```

### Step 5: Train and evaluate models

```python
results = {}

for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict on validation data
    y_pred = model.predict(X_val)

    # Evaluate
    accuracy = accuracy_score(y_val, y_pred)

    results[name] = accuracy

    print(f"{name}: {accuracy:.2%}")
```

### Step 6: Select the best model

```python
best_model_name = max(
    results,
    key=results.get
)

best_model = models[best_model_name]

print("Best Model:", best_model_name)
```

### Step 7: Evaluate the selected model on test data

```python
y_test_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

print("Test Accuracy:", f"{test_accuracy:.2%}")
```

We now have a complete basic model selection workflow.

---

## 11. Key Takeaways

1. Model selection means comparing different algorithms and choosing the most suitable one.
2. Training data teaches the model.
3. Validation data helps us compare models and tune hyperparameters.
4. Test data provides the final evaluation on unseen examples.
5. Selecting a model using only validation performance can lead to the multiple comparison problem.
6. The test dataset must remain separate during model selection.
7. Similar validation and test performance provides evidence of good generalization.
8. Combining training and validation data can help train the final model on more examples.

### Final Mental Model

Think of selecting a machine learning model like preparing for an exam:

- Training set: Study and practice.
- Validation set: Take practice exams to decide which learning strategy works best.
- Test set: Take the final exam to evaluate your actual performance.

**The goal is not to build a model that memorizes the training data. The goal is to build a model that performs well on data it has never seen before.**

---

## 12. Self-Assessment Questions

1. What is model selection in machine learning?
2. Why do we need a validation dataset?
3. What is the difference between validation and test datasets?
4. What is the multiple comparison problem?
5. Why should we not repeatedly evaluate models using the test dataset?
6. What does it mean when a model achieves 90% validation accuracy but only 65% test accuracy?
7. Why might we combine training and validation datasets?
8. What is generalization, and why is it important?

### Quick Review

| Question                                                              | Answer                             |
| --------------------------------------------------------------------- | ---------------------------------- |
| Which dataset trains a model?                                         | Training                           |
| Which dataset selects a model?                                        | Validation                         |
| Which dataset evaluates the final model?                              | Test                               |
| What problem can arise from comparing many models on validation data? | Multiple comparison problem        |
| What is the final objective?                                          | Good generalization to unseen data |

**End of Part 5: Model Selection Process**
