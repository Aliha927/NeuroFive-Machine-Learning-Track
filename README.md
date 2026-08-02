# Titanic Survival Prediction using Logistic Regression

## Overview

This project builds a machine learning classification model to predict whether a passenger survived the Titanic disaster. The model was developed using the Titanic dataset and implemented with the scikit-learn library.

## Dataset

The dataset contains passenger information such as:

* Passenger Class (Pclass)
* Sex
* Age
* Number of Siblings/Spouses (SibSp)
* Number of Parents/Children (Parch)
* Fare
* Embarked Port
* Survival Status (Target Variable)

The target variable is **Survived**, where:

* **0** = Did not survive
* **1** = Survived

## Data Preprocessing

The following preprocessing steps were performed before training the model:

* Removed unnecessary columns:

  * PassengerId
  * Name
  * Ticket
  * Cabin
* Encoded categorical variables (**Sex** and **Embarked**) using `pd.get_dummies()` with `drop_first=True`.
* Split the dataset into training (80%) and testing (20%) sets using `train_test_split()`.
* Standardized the feature values using `StandardScaler`.

## Model

A **Logistic Regression** classifier from scikit-learn was trained on the processed training data.

```python
model = LogisticRegression(max_iter=1000)
```

## Model Evaluation

The model was evaluated using:

* Accuracy Score
* Confusion Matrix

### Final Accuracy

**Accuracy:** `XX.XX%`

*(Replace this with your actual accuracy after running the notebook.)*

## Confusion Matrix

The confusion matrix compares the model's predicted values with the actual values.

* **True Positives (TP):** Correctly predicted passengers who survived.
* **True Negatives (TN):** Correctly predicted passengers who did not survive.
* **False Positives (FP):** Predicted survival when the passenger did not survive.
* **False Negatives (FN):** Predicted non-survival when the passenger actually survived.

A higher number of correct predictions (TP and TN) and fewer incorrect predictions (FP and FN) indicate better model performance.

## Libraries Used

* pandas
* scikit-learn

## Project Workflow

1. Load and clean the dataset.
2. Select features and target variable.
3. Encode categorical features.
4. Split the dataset into training and testing sets.
5. Standardize the features.
6. Train a Logistic Regression model.
7. Make predictions on the test set.
8. Evaluate the model using accuracy and a confusion matrix.

## Conclusion

This project demonstrates a complete machine learning classification workflow, including data preprocessing, feature encoding, model training, prediction, and evaluation. Logistic Regression provides a simple and effective baseline model for predicting passenger survival on the Titanic dataset.
