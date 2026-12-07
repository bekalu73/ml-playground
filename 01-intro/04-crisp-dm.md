# CRISP-DM: The Machine Learning Project Process

## 1. Introduction to CRISP-DM

Building a Machine Learning model is not just about writing Python code or choosing an algorithm. A successful ML project requires a structured process, starting with understanding the problem and ending with deploying and monitoring the model.

**CRISP-DM** stands for:

**Cross-Industry Standard Process for Data Mining**

It is a widely used methodology that provides a structured approach to planning, developing, evaluating, and deploying Data Science and Machine Learning projects.

CRISP-DM helps us understand:

- What problem are we trying to solve?
- What data do we need?
- How should we prepare the data?
- Which model should we use?
- How do we measure success?
- How do we deploy and maintain the solution?

### The Six Phases of CRISP-DM

CRISP-DM consists of six main phases:

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment

These phases are not strictly linear. Machine Learning projects are iterative, meaning we can move backward or repeat previous phases whenever necessary.

---

## 2. The Six Phases Explained

Let's understand each phase using a practical example.

### Example: Customer Churn Prediction

Imagine you work for a telecommunications company.

The company is losing customers every month. Management wants to understand which customers are likely to cancel their subscriptions.

You are assigned to build a Machine Learning model that predicts customer churn.

Customer churn means a customer stops using a company's products or services.

We will use this example throughout the six CRISP-DM phases.

---

## Phase 1: Business Understanding

**Objective: Understand the business problem before building a Machine Learning model.**

This is the first and one of the most important phases.

Before collecting data or training a model, we need to understand what the business wants to achieve.

Important activities:

- Identify and clearly define the business problem.
- Understand the organization's objectives.
- Identify available data sources.
- Understand business requirements and constraints.
- Identify potential risks and uncertainties.
- Determine whether Machine Learning is actually necessary.
- Define how success will be measured.
- Analyze the expected costs and benefits.

### Practical Example: Customer Churn

Business problem:

A telecommunications company is losing customers because many subscribers cancel their services.

Business objective:

Identify customers who are likely to leave so the company can take preventive action.

Possible ML solution:

Build a classification model that predicts whether a customer will churn.

Business success metric:

Reduce customer churn by 20% over a defined period.

### Important Questions

Before starting, ask:

1. What problem are we solving?
2. Why is this problem important?
3. Who will use the solution?
4. What data is available?
5. What does success look like?
6. Is Machine Learning the right solution?

**Important concept: Not every problem requires Machine Learning.**

Sometimes a simple rule-based system, SQL query, or traditional software solution is sufficient.

Do not use ML just because it is available. Use it when it provides meaningful value.

---

## Phase 2: Data Understanding

**Objective: Understand the available data and determine whether it is suitable for solving the problem.**

After understanding the business problem, the next step is to explore the available data.

Machine Learning models learn patterns from data. Therefore, understanding the data is essential.

Important activities:

- Identify available data sources.
- Collect the required data.
- Explore the dataset.
- Understand the meaning of each column.
- Identify missing values.
- Detect duplicate records.
- Identify incorrect or inconsistent values.
- Explore data distributions.
- Check whether the dataset is sufficiently large and reliable.
- Determine whether additional data is required.

### Practical Example: Customer Churn

Suppose the company provides the following dataset:

| Customer ID | Tenure | Monthly Charges | Contract | Churn |
| ----------- | -----: | --------------: | -------- | ----- |
| 1001        |     12 |              50 | Monthly  | Yes   |
| 1002        |     36 |              70 | Yearly   | No    |
| 1003        |      5 |              85 | Monthly  | Yes   |
| 1004        |     48 |              45 | Yearly   | No    |

We need to understand what each column represents.

- Customer ID: Unique customer identifier.
- Tenure: How long the customer has used the service.
- Monthly Charges: Amount paid monthly.
- Contract: Type of subscription.
- Churn: Whether the customer left the company.

The `Churn` column is our target variable.

### Questions to Investigate

- Are there missing values?
- Are there duplicate customers?
- Are the values accurate?
- Are there unexpected values?
- How many customers have churned?
- What percentage of customers have churned?
- Does customer tenure relate to churn?

### Exploratory Data Analysis (EDA)

Exploratory Data Analysis is the process of investigating and summarizing data to understand its characteristics.

Common Python libraries:

- Pandas: Data manipulation and analysis.
- NumPy: Numerical operations.
- Matplotlib: Data visualization.
- Seaborn: Statistical data visualization.

Example:

```python
import pandas as pd

df = pd.read_csv("customer_churn.csv")

# Display the first five rows
print(df.head())

# Understand dataset dimensions
print(df.shape)

# Check column information
print(df.info())

# Statistical summary
print(df.describe())

# Check missing values
print(df.isnull().sum())

# Check duplicate records
print(df.duplicated().sum())

# Examine target distribution
print(df["Churn"].value_counts())
```

**Important:** Data understanding helps us discover problems before they affect model training.

---

## Phase 3: Data Preparation (Feature Engineering)

**Objective: Transform raw data into a clean and suitable format for Machine Learning algorithms.**

Data collected from real-world systems is rarely ready for direct use.

It may contain:

- Missing values.
- Duplicate records.
- Incorrect data types.
- Inconsistent formats.
- Irrelevant columns.
- Categorical variables.
- Outliers.

Data preparation involves cleaning, transforming, and organizing the data.

### 3.1 Data Cleaning

Data cleaning means identifying and correcting problems in the dataset.

Common activities:

- Handle missing values.
- Remove duplicate records.
- Fix incorrect data types.
- Correct inconsistent values.
- Investigate unusual observations.
- Remove irrelevant information when appropriate.

Example:

```python
# Check missing values
df.isnull().sum()

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values
df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
    df["MonthlyCharges"].median()
)
```

The appropriate cleaning method depends on the dataset and the problem.

### 3.2 Feature Engineering

Feature Engineering is the process of creating, transforming, or selecting input variables to help a Machine Learning model learn useful patterns.

Features are the input variables that a model uses to make predictions.

Good features can significantly improve model performance.

Example:

Suppose we have:

| Total Charges | Tenure |
| ------------: | -----: |
|           600 |     12 |
|          1800 |     36 |
|           250 |      5 |

We could create a new feature:

`Average Monthly Spending = Total Charges / Tenure`

This new feature may provide useful information about customer spending behavior.

### Types of Feature Engineering

**A. Feature Creation**

Create new features from existing columns.

Example:

- Extract customer age from date of birth.
- Calculate average monthly spending.
- Calculate customer lifetime.

**B. Feature Transformation**

Change the representation of existing features.

Examples:

- Log transformation.
- Scaling numerical features.
- Converting dates into numerical features.

**C. Categorical Encoding**

Machine Learning algorithms often require numerical inputs.

For example:

| Contract | Encoded Value |
| -------- | ------------: |
| Monthly  |             0 |
| Yearly   |             1 |

For categories without a natural order, one-hot encoding is often appropriate.

**D. Feature Selection**

Select the most relevant features and remove unnecessary or redundant ones.

For example, a unique customer ID may not provide useful predictive information and could introduce noise.

### 3.3 Build Data Pipelines

A data pipeline is a sequence of operations that automatically transforms raw data into prepared data.

Example:

Raw Data → Cleaning → Missing Value Handling → Encoding → Scaling → Model Input

Pipelines help ensure that the same transformations are applied consistently during training and prediction.

**Important:**

Feature engineering is one of the most important parts of practical Machine Learning.

A complex model cannot automatically compensate for poor-quality data or uninformative features.

A useful principle is:

**Garbage In, Garbage Out (GIGO).**

If we provide poor-quality data, we should not expect reliable predictions.

---

## Phase 4: Modeling

**Objective: Train Machine Learning models using the prepared data.**

This is where we actually train Machine Learning algorithms.

The model learns relationships and patterns from the prepared dataset.

Important activities:

- Select an appropriate algorithm.
- Split data into training and testing sets.
- Train the model.
- Adjust model parameters.
- Compare different algorithms.
- Evaluate model performance.
- Select the best-performing model.

### 4.1 Select a Model

The algorithm depends on the problem we want to solve.

For customer churn prediction, we have a classification problem.

Possible algorithms include:

- Logistic Regression.
- Decision Trees.
- Random Forest.
- Gradient Boosting.
- Neural Networks.

For regression problems, we might use:

- Linear Regression.
- Decision Tree Regressor.
- Random Forest Regressor.

### 4.2 Train the Model

We provide the training data to the algorithm.

The model learns the relationship between the input features (X) and target variable (y).

Example:

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Features and target
X = df[["tenure", "MonthlyCharges"]]
y = df["Churn"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create the model
model = LogisticRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

Here:

- `X_train`: Features used for training.
- `y_train`: Correct target values used for training.
- `X_test`: Features reserved for testing.
- `y_test`: Actual answers used to evaluate predictions.
- `model.fit()`: Trains the model.
- `model.predict()`: Generates predictions.

### 4.3 Model Parameters

Parameters are values learned by the model during training.

For example, in Linear Regression, the model learns coefficients and an intercept.

### 4.4 Hyperparameters

Hyperparameters are settings configured before or during model training.

Examples:

- Number of trees in a Random Forest.
- Maximum tree depth.
- Learning rate.
- Regularization strength.

We can experiment with different hyperparameter values to improve model performance.

### 4.5 Model Selection

We can train several algorithms and compare their performance.

The goal is to select a model that performs well on unseen data and satisfies the business requirements.

Sometimes, we need to return to data preparation to:

- Create better features.
- Fix data quality problems.
- Remove irrelevant features.
- Change transformations.

**Remember:** Model quality depends heavily on data quality.

---

## Phase 5: Evaluation

**Objective: Determine whether the trained model solves the original business problem.**

A model that makes predictions is not automatically a successful model.

We must measure its performance and determine whether it meets the business objectives.

There are two important perspectives:

1. Technical evaluation: How accurately does the model predict?
2. Business evaluation: Does the model create value for the organization?

### 5.1 Technical Evaluation

For classification problems, common evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

For regression problems, common metrics include:

- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R-squared (R²).

### Example: Customer Churn

Suppose our model predicts which customers are likely to leave.

We evaluate the predictions using actual customer outcomes.

We should ask:

- How many customers did the model correctly identify?
- How many customers did it incorrectly classify?
- How many customers who actually churned did it miss?
- Is the model good enough for the business objective?

For churn prediction, recall can be particularly important because missing customers who are about to leave may result in lost revenue.

However, precision also matters because contacting too many customers unnecessarily can increase retention costs.

### 5.2 Business Evaluation

Suppose the business objective was to reduce customer churn by 20%.

After deploying a model and launching retention campaigns, we need to investigate:

- Did customer churn actually decrease?
- Did the company retain more customers?
- Did the additional revenue justify the campaign costs?
- Did we achieve the original business objective?

A technically accurate model does not guarantee business success.

### 5.3 Evaluation and Decision-Making

After evaluation, we can decide to:

1. Approve the model for deployment.
2. Improve the model and repeat training.
3. Collect additional data.
4. Change the business objective.
5. Stop the project if the solution is not valuable or feasible.

**Important:** Evaluate the model using data that was not used to train it. This helps estimate how well it will perform on unseen data.

---

## Phase 6: Deployment

**Objective: Make the trained model available for real-world use.**

After the model has been evaluated and approved, we need to integrate it into a production environment.

A model that only works inside a Jupyter Notebook is not necessarily useful to the business.

Deployment makes the model accessible to applications, users, or other systems.

### 6.1 Model Deployment

For our customer churn example, we could deploy the model as an API.

A customer management system sends customer information to the API.

The API returns a prediction:

```json
{
  "customer_id": 1001,
  "churn_probability": 0.87,
  "prediction": "Yes"
}
```

The company can use this prediction to identify customers who may need attention.

### 6.2 Online Evaluation

After deployment, we can initially release the model to a limited number of users or a controlled portion of the business workflow.

We then monitor its behavior using real-world data.

This is called online evaluation.

For example:

- Deploy the model to a small group.
- Observe its predictions.
- Compare predictions with actual outcomes when available.
- Collect user and business feedback.
- Identify unexpected behavior.

Online evaluation helps us understand how the model performs outside the development environment.

### 6.3 Production Deployment

After successful testing and online evaluation, we can gradually roll out the model to the remaining users or systems.

Important deployment considerations:

- Reliability.
- Performance.
- Scalability.
- Security.
- Maintainability.
- Integration with existing systems.
- Monitoring and logging.

### 6.4 Model Monitoring

Deployment is not the end of a Machine Learning project.

We need to continuously monitor the model.

Important things to monitor:

- Prediction quality.
- API response time.
- System errors.
- Changes in incoming data.
- Changes in prediction distributions.
- Changes in business performance.

Two important concepts:

**Data Drift:** The distribution of incoming data changes over time.

Example: Customer behavior changes significantly compared with the data used during training.

**Concept Drift:** The relationship between input features and the target variable changes over time.

Example: Customers begin canceling subscriptions for different reasons than before.

These changes may cause a previously accurate model to become less effective.

---

## 3. CRISP-DM Is an Iterative Process

One of the most important things to understand about CRISP-DM is that it is not a one-way process.

We do not always complete one phase and permanently move to the next.

Machine Learning projects require experimentation and continuous improvement.

For example:

- During modeling, we discover that some features are missing.
- We return to data preparation to create better features.
- After evaluation, we discover that the model does not meet business requirements.
- We try another algorithm.
- After deployment, monitoring reveals that customer behavior has changed.
- We return to data understanding and improve the model.

This continuous cycle is called iteration.

### CRISP-DM Workflow

Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment

But the process can move backward whenever necessary.

The ultimate goal is to continuously improve the solution.

---

## 4. General Best Practices for Machine Learning Projects

### 4.1 Start Simple

Do not immediately choose complicated algorithms.

Start with a simple baseline model.

A baseline provides a reference point for comparing more advanced models.

### 4.2 Understand the Business Problem

A model can achieve excellent technical performance but still fail to solve the actual business problem.

Always connect model performance to business objectives.

### 4.3 Focus on Data Quality

Good data is essential for reliable Machine Learning.

Poor data can lead to inaccurate and misleading predictions.

### 4.4 Learn from Feedback

Use evaluation results, user feedback, and production monitoring to identify opportunities for improvement.

### 4.5 Iterate and Improve

Experiment with different features, algorithms, and hyperparameters.

Do not expect the first model to be the best model.

### 4.6 Avoid Data Leakage

Data leakage happens when information that would not legitimately be available at prediction time is used during training.

This can make a model appear more accurate than it really is.

For example, using a customer's actual cancellation date as an input when predicting whether that customer will cancel is data leakage.

Split the data carefully and ensure preprocessing is learned only from training data.

---

## 5. Summary of CRISP-DM

| Phase                     | Main Objective                | Key Activities                              |
| ------------------------- | ----------------------------- | ------------------------------------------- |
| 1. Business Understanding | Understand the problem        | Define objectives and success metrics       |
| 2. Data Understanding     | Understand the data           | Collect, explore, and analyze data          |
| 3. Data Preparation       | Prepare the data              | Clean data and engineer features            |
| 4. Modeling               | Train the model               | Select algorithms and fit models            |
| 5. Evaluation             | Measure success               | Evaluate technical and business performance |
| 6. Deployment             | Put the model into production | Integrate, release, and monitor             |

## 6. Key Terminology

| Term                   | Definition                                                     |
| ---------------------- | -------------------------------------------------------------- |
| CRISP-DM               | Cross-Industry Standard Process for Data Mining                |
| Business Understanding | Identifying the problem and business objectives                |
| Data Understanding     | Exploring and analyzing available data                         |
| Data Preparation       | Cleaning and transforming raw data                             |
| Feature Engineering    | Creating and transforming useful input features                |
| Modeling               | Training Machine Learning algorithms                           |
| Evaluation             | Measuring model performance and business value                 |
| Deployment             | Making a trained model available in production                 |
| Data Pipeline          | A sequence of operations that transforms data                  |
| Hyperparameter         | A model configuration set before or during training            |
| Data Leakage           | Using information that should not be available during training |
| Data Drift             | Changes in the distribution of incoming data                   |
| Concept Drift          | Changes in the relationship between features and target        |
| Iteration              | Repeating or revisiting project phases to improve results      |

---

## 7. Practice Questions

Try answering these questions without looking at the notes.

1. What does CRISP-DM stand for?
2. Why do we need a structured process for Machine Learning projects?
3. What are the six phases of CRISP-DM?
4. What is the difference between Business Understanding and Data Understanding?
5. Why should we understand the business problem before selecting an ML algorithm?
6. What is Exploratory Data Analysis (EDA)?
7. What is Feature Engineering, and why is it important?
8. What does Garbage In, Garbage Out mean?
9. What is the difference between model parameters and hyperparameters?
10. Why do we need to evaluate a model before deployment?
11. What is the difference between technical evaluation and business evaluation?
12. Why is deployment not the final step of a Machine Learning project?
13. What does it mean that CRISP-DM is iterative?
14. What is Data Leakage?
15. What is the difference between Data Drift and Concept Drift?

## 8. Practical Exercise: Customer Churn Prediction

Imagine you are working as a Data Scientist for a telecommunications company.

The company wants to predict which customers are likely to cancel their subscriptions.

Your task is to plan the project using CRISP-DM.

### Exercise Tasks

**Task 1: Business Understanding**

- Describe the business problem.
- Define the business objective.
- Decide how success should be measured.
- Explain why Machine Learning could help.

**Task 2: Data Understanding**

- Identify the features you need.
- Identify the target variable.
- List potential data quality problems.
- Explain how you would explore the dataset.

**Task 3: Data Preparation**

- Explain how you would handle missing values.
- Identify possible useful features.
- Explain how you would encode categorical variables.
- Describe the data preparation pipeline.

**Task 4: Modeling**

- Identify whether this is regression or classification.
- Choose two possible classification algorithms.
- Explain how you would train and compare them.

**Task 5: Evaluation**

- Select appropriate evaluation metrics.
- Explain how you would determine whether the model is good enough.
- Connect model performance to the business objective.

**Task 6: Deployment**

- Explain how the company could use the model.
- Describe how you would monitor it.
- Explain what you would do if its performance decreased.

### Learning Objective

Understand that Machine Learning is an end-to-end engineering process, not simply training an algorithm.

A successful ML project starts with a real problem, depends on good-quality data, requires careful evaluation, and continues improving after deployment.
