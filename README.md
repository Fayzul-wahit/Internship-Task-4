# Internship Task 4: First Machine Learning Classifier

## Project
Titanic Survival Prediction using a Decision Tree Classifier.

## Objective
Predict passenger survival using passenger class, sex, age, and fare.

## Tools
Python, Pandas, Seaborn, Matplotlib, and Scikit-Learn.

## Workflow
1. Load the Seaborn Titanic dataset and select the five required columns.
2. Remove rows with missing values and encode sex as a numeric feature.
3. Split into 80% training and 20% testing data.
4. Calculate a majority-class baseline.
5. Train `DecisionTreeClassifier(max_depth=4, random_state=42)`.
6. Evaluate test accuracy, MSE, and the confusion matrix.
7. Compare training and test accuracy for tree depths 1 through 12.
8. Review feature importance and model limitations.

## Run
Open `titanic_decision_tree.ipynb` in Google Colab or Jupyter Notebook and run all cells from top to bottom.

## Dataset
Loaded with `seaborn.load_dataset("titanic")`; columns used: `survived`, `pclass`, `sex`, `age`, and `fare`.

## Note
This is an educational model based on a historical dataset, not a tool for real-world decisions.
