# Machine Learning for Regression – Part 1: Data Preparation

These notes cover the first part of the ML Zoomcamp Regression module. The focus is on understanding the car price prediction project, preparing raw data, cleaning inconsistent values, and making a dataset ready for machine learning.

## 1. Introduction to the Car Price Prediction Project

The goal of this project is to build a machine learning model that predicts the price of a car based on its characteristics.

We will use the [Car Features and MSRP Dataset](https://www.kaggle.com/datasets/CooperUnion/cardataset) from Kaggle.

**MSRP** stands for Manufacturer's Suggested Retail Price. It is the recommended selling price set by the manufacturer.

### Project objectives

We will follow these steps throughout the project:

1. Data preparation
2. Exploratory Data Analysis (EDA)
3. Building a Linear Regression model
4. Understanding the internals of Linear Regression
5. Model evaluation using RMSE
6. Feature Engineering
7. Regularization
8. Using the trained model for predictions

### Machine Learning Workflow

```text
Raw Dataset
     |
     v
Data Preparation
     |
     v
Exploratory Data Analysis (EDA)
     |
     v
Model Training
     |
     v
Model Evaluation
     |
     v
Prediction
```

## 2. Data Preparation

Data preparation is the process of converting raw data into a clean, consistent, and usable format before training a machine learning model.

Real-world datasets are rarely perfect. They may contain missing values, inconsistent column names, incorrect data types, duplicate records, and unusual values.

### 2.1 Main Steps of Data Preparation

| Step                        | Description                                                |
| --------------------------- | ---------------------------------------------------------- |
| Data Cleaning               | Handle missing values, duplicates, and inconsistencies.    |
| Data Integration            | Combine multiple datasets when necessary.                  |
| Data Transformation         | Convert data into appropriate formats.                     |
| Feature Scaling             | Bring numerical features to comparable scales when needed. |
| Train-Validation-Test Split | Divide data for training and unbiased evaluation.          |

### 2.2 Data Cleaning

Identify and fix problems in the dataset.

Examples:

- Remove duplicate records.
- Handle missing values.
- Correct inconsistent text values.
- Detect and investigate outliers.

### 2.3 Data Integration

Combining data from different sources into one dataset.

For example:

- Car specifications dataset.
- Car manufacturer dataset.
- Car market price dataset.

### 2.4 Data Transformation

Changing data into a format suitable for machine learning.

Examples:

- Converting text to lowercase.
- Replacing spaces with underscores.
- Encoding categorical variables.
- Creating new features.

### 2.5 Feature Scaling

Adjusting numerical features to comparable scales.

Two common techniques:

- **Standardization:** Transforms values to have a mean of 0 and standard deviation of 1.
- **Normalization:** Commonly scales values into a range such as 0 to 1.

### 2.6 Train-Validation-Test Split

Divide the dataset into three subsets:

| Dataset    | Purpose                              |
| ---------- | ------------------------------------ |
| Training   | Used to train the model.             |
| Validation | Used to evaluate and tune the model. |
| Testing    | Used for final model evaluation.     |

A common split is:

- 60% Training
- 20% Validation
- 20% Testing

The exact proportions depend on the dataset and problem.

## 3. Loading the Dataset Using Pandas

Before preparing the dataset, we need to load it and understand its structure.

### 3.1 Import Libraries

```python
import pandas as pd
import numpy as np
```

- `pandas`: Used for data manipulation and analysis.
- `numpy`: Used for numerical operations and mathematical calculations.

### 3.2 Load the CSV File

```python
df = pd.read_csv('data.csv')
```

`pd.read_csv()` loads a CSV file into a Pandas DataFrame.

A **DataFrame** is a two-dimensional tabular data structure containing rows and columns.

### 3.3 Get the First Overview

```python
df.head()
```

Displays the first five rows by default.

Other useful methods:

```python
df.head(10)       # First 10 rows
df.tail()         # Last 5 rows
df.shape          # Number of rows and columns
df.columns        # Column names
df.dtypes         # Data types of columns
df.info()         # Dataset structure and non-null counts
df.describe()     # Statistical summary of numerical columns
```

### Understanding the Dataset

Suppose our dataset contains:

| Make   | Model    | Year | Engine HP |  MSRP |
| ------ | -------- | ---: | --------: | ----: |
| BMW    | 1 Series | 2011 |       300 | 46135 |
| Audi   | A3       | 2015 |       200 | 36900 |
| Toyota | Camry    | 2018 |       203 | 24000 |

Here:

- Each row represents one car.
- Each column represents a feature or attribute.
- `MSRP` is the target variable we want to predict.
- Other columns can be used as input features.

## 4. Data Cleaning

One of the first problems we may encounter is inconsistent column naming.

For example:

```python
df.columns
```

Possible output:

```python
Index([
    'Make',
    'Model',
    'Year',
    'Engine HP',
    'Transmission Type',
    'Driven_Wheels'
])
```

Notice the inconsistencies:

- Some column names use uppercase letters.
- Some contain spaces.
- Others use underscores.

We should standardize these names.

### 4.1 Cleaning Column Names

Pandas provides the `.str` accessor to perform string operations on Series and Index objects.

```python
df.columns = df.columns.str.lower()
```

This converts all column names to lowercase.

However, spaces still exist.

We can replace spaces with underscores:

```python
df.columns = df.columns.str.lower().str.replace(' ', '_')
```

Now the column names become:

```python
[
    'make',
    'model',
    'year',
    'engine_hp',
    'transmission_type',
    'driven_wheels'
]
```

**Why use underscores?**

Because column names without spaces are easier to access using dot notation when valid Python identifiers.

For example:

```python
df.engine_hp
```

Instead of:

```python
df['Engine HP']
```

Note: Dot notation only works when the column name is a valid Python attribute and does not conflict with existing DataFrame attributes or methods.

### 4.2 Understanding Pandas `.str` Accessor

The `.str` accessor allows us to perform string operations on Pandas Series and Index objects.

Common string operations:

| Method            | Purpose                            |
| ----------------- | ---------------------------------- |
| `.str.lower()`    | Convert strings to lowercase       |
| `.str.upper()`    | Convert strings to uppercase       |
| `.str.strip()`    | Remove leading/trailing whitespace |
| `.str.replace()`  | Replace specific text              |
| `.str.contains()` | Check whether a pattern exists     |
| `.str.len()`      | Get string lengths                 |

Example:

```python
df['make'].str.lower()
```

Converts all values in the `make` column to lowercase.

## 5. Cleaning Categorical Values

Cleaning column names is not enough. The actual values inside the columns may also be inconsistent.

For example:

```text
BMW
bmw
Bmw
TOYOTA
Toyota
toyota
```

Although these values represent the same manufacturers, Python treats them as different strings.

This can create unnecessary categories in machine learning.

We need to standardize them.

### 5.1 Understanding Data Types with `dtypes`

```python
df.dtypes
```

Example output:

```text
make                 object
model                object
year                  int64
engine_hp           float64
transmission_type    object
msrp                  int64
```

Common Pandas data types:

| Data type    | Meaning                                 |
| ------------ | --------------------------------------- |
| `int64`      | Integer numbers                         |
| `float64`    | Decimal numbers                         |
| `object`     | Usually strings or mixed Python objects |
| `bool`       | True or False                           |
| `datetime64` | Date and time values                    |

In this dataset, we are interested in columns with the `object` data type because they commonly contain categorical text values.

### 5.2 Selecting Object Columns

We can identify columns containing the `object` data type:

```python
df.dtypes == 'object'
```

This returns a Boolean Series.

Example:

```text
make                  True
model                 True
year                 False
engine_hp            False
transmission_type     True
msrp                 False
```

To select only object columns:

```python
df.dtypes[df.dtypes == 'object']
```

This returns a Series containing the selected column names and their data types.

### 5.3 Understanding `.index`

In Pandas, a Series contains:

- **Index:** Labels identifying each element.
- **Values:** The actual data stored in the Series.

Example:

```python
object_columns = df.dtypes[df.dtypes == 'object']

object_columns.index
```

Output:

```text
Index(['make', 'model', 'transmission_type'], dtype='object')
```

We only need the column names, so we can convert the index into a Python list.

```python
strings = list(object_columns.index)

strings
```

Output:

```python
['make', 'model', 'transmission_type']
```

**Important:** `.index` retrieves the labels, while `.values` retrieves the underlying values.

## 6. Applying String Cleaning to Multiple Columns

We now know how to identify all categorical columns.

Instead of cleaning each column individually, we can use a loop.

### 6.1 Cleaning a Single Column

```python
df['make'] = df['make'].str.lower().str.replace(' ', '_')
```

This performs two operations:

1. `.str.lower()` converts text into lowercase.
2. `.str.replace(' ', '_')` replaces spaces with underscores.

### 6.2 Cleaning All Categorical Columns

First, identify all string columns:

```python
strings = list(df.dtypes[df.dtypes == 'object'].index)
```

Then iterate through them:

```python
for col in strings:
    df[col] = df[col].str.lower().str.replace(' ', '_')
```

This applies the same cleaning operations to every categorical column.

### 6.3 Verify the Results

```python
df.head()
```

Now the categorical values should be more consistent.

For example:

| Before            | After             |
| ----------------- | ----------------- |
| BMW               | bmw               |
| TOYOTA            | toyota            |
| Front Wheel Drive | front_wheel_drive |
| Automatic         | automatic         |

**Important:** This code assumes the selected columns contain strings or missing values. For mixed-type columns, additional type handling may be required.

## 7. Complete Data Cleaning Code

Here is the complete implementation from this lesson.

```python
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('data.csv')

# Explore dataset
print(df.head())
print(df.shape)
print(df.dtypes)
print(df.info())

# Clean column names
df.columns = df.columns.str.lower().str.replace(' ', '_')

# Identify categorical columns
strings = list(df.dtypes[df.dtypes == 'object'].index)

# Clean categorical values
for col in strings:
    df[col] = df[col].str.lower().str.replace(' ', '_')

# Verify cleaned dataset
print(df.head())
print(df.dtypes)
```

## 8. Important Pandas Concepts to Remember

| Concept      | Explanation                                |
| ------------ | ------------------------------------------ |
| `df`         | Pandas DataFrame                           |
| `df.head()`  | Displays first rows                        |
| `df.shape`   | Returns rows and columns                   |
| `df.columns` | Returns column names                       |
| `df.dtypes`  | Returns column data types                  |
| `.str`       | Provides string operations                 |
| `.index`     | Returns Series or Index labels             |
| `list()`     | Converts an iterable into a Python list    |
| `for` loop   | Iterates through elements                  |
| `object`     | Usually represents strings in CSV datasets |

## 9. Key Takeaways

1. Data preparation is an essential step before training a machine learning model.
2. Raw datasets often contain inconsistent column names and categorical values.
3. Pandas makes it easy to inspect and clean datasets.
4. Use `.str.lower()` to standardize text capitalization.
5. Use `.str.replace()` to replace unwanted characters.
6. Use `df.dtypes` to identify the data types of columns.
7. Use `.index` to retrieve column names from a filtered Series.
8. Use loops to apply the same cleaning operations to multiple columns.

**The main lesson:** Before building a machine learning model, understand your dataset and make sure its structure and values are consistent.

## 10. Practice Exercises

Test your understanding with these questions.

### Question 1

Which Pandas function loads a CSV file?

- A. `pd.read_excel()`
- B. `pd.read_csv()`
- C. `pd.load_csv()`
- D. `pd.read()`

### Question 2

What does `df.shape` return?

- A. Column names
- B. Data types
- C. Number of rows and columns
- D. Statistical summary

### Question 3

What does `.str.lower()` do?

- A. Removes spaces
- B. Converts strings to lowercase
- C. Converts strings to numbers
- D. Sorts strings

### Question 4

What does `df.dtypes == 'object'` return?

- A. A list of rows
- B. A Boolean Series
- C. A DataFrame copy
- D. A numerical array

### Question 5

What does `.index` return from a Pandas Series?

- A. The underlying values
- B. The column data types
- C. The labels of the Series
- D. The number of elements

## 11. Next Topic

**Machine Learning for Regression – Part 2: Exploratory Data Analysis (EDA)**

In the next lesson, we will explore the dataset, understand numerical and categorical variables, and investigate relationships between car features and their prices.
