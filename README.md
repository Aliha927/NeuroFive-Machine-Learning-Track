# Titanic Survival Prediction using Logistic Regression

## Overview

This project builds a machine learning classification model to predict whether a passenger survived the Titanic disaster using the Titanic dataset and the **Logistic Regression** algorithm from scikit-learn. The project covers the complete machine learning workflow, including data preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning.

---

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

### Target Variable

* **0** = Did not survive
* **1** = Survived

---

## Data Preprocessing

The following preprocessing steps were performed before training the model:

* Removed unnecessary columns:

  * PassengerId
  * Name
  * Ticket
  * Cabin
* Encoded categorical variables (**Sex** and **Embarked**) using `pd.get_dummies()` with `drop_first=True`.
* Split the dataset into training (80%) and testing (20%) sets using `train_test_split()`.
* Standardized numerical features using `StandardScaler`.

---

## Model

A **Logistic Regression** classifier was trained using scikit-learn.

```python
model = LogisticRegression(max_iter=1000)
```

---

## Model Evaluation

The model was evaluated using the following metrics:

* Accuracy
* Confusion Matrix
* Precision
* Recall
* F1-Score

### Original Model Performance

| Metric               |    Value |
| -------------------- | -------: |
| Accuracy             |  **81%** |
| Precision (Survived) | **0.79** |
| Recall (Survived)    | **0.74** |
| F1-Score (Survived)  | **0.76** |

### Confusion Matrix

The confusion matrix compares predicted values with the actual passenger outcomes.

* **True Positives (TP):** Correctly predicted survivors.
* **True Negatives (TN):** Correctly predicted non-survivors.
* **False Positives (FP):** Predicted survival when the passenger did not survive.
* **False Negatives (FN):** Predicted non-survival when the passenger actually survived.

---

## Why Accuracy Alone Is Not Enough

Accuracy measures the percentage of correct predictions, but it can be misleading when one class appears much more frequently than another. A model may achieve high accuracy simply by predicting the majority class while performing poorly on the minority class. Precision, Recall, and F1-Score provide a more complete evaluation by measuring how well the model identifies survivors and balances correct positive predictions with missed survivors.

---

## Hyperparameter Tuning

To improve the model, **GridSearchCV** with 5-fold cross-validation was used to search for better hyperparameters.

The following hyperparameters were tuned:

* **C** (Regularization strength)
* **solver** (Optimization algorithm)

The search optimized the **F1-score** instead of accuracy.

---

## Performance Comparison

| Metric               | Original Model | Tuned Model |
| -------------------- | -------------: | ----------: |
| Accuracy             |        **81%** |     **79%** |
| Precision (Survived) |       **0.79** |    **0.76** |
| Recall (Survived)    |       **0.74** |    **0.73** |
| F1-Score (Survived)  |       **0.76** |    **0.74** |

### Observation

Although GridSearchCV searched for better hyperparameters, the tuned model performed slightly worse on the unseen test data than the original model. This demonstrates that hyperparameter tuning does not always improve model performance. The default Logistic Regression settings generalized better for this dataset.

---

## Libraries Used

* pandas
* scikit-learn

---

## Project Workflow

1. Load and clean the dataset.
2. Select features and target variable.
3. Encode categorical features.
4. Split the dataset into training and testing sets.
5. Standardize numerical features.
6. Train a Logistic Regression model.
7. Evaluate the model using Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix.
8. Tune hyperparameters using GridSearchCV.
9. Compare the original and tuned models.

---

## Conclusion

This project demonstrates an end-to-end machine learning classification pipeline using Logistic Regression. In addition to building a predictive model, it highlights the importance of evaluating models with multiple metrics rather than relying solely on accuracy. Hyperparameter tuning using GridSearchCV was also explored, showing that the best cross-validation parameters do not always produce better performance on unseen test data.
