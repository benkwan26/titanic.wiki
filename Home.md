# Titanic Survival Prediction Pipeline

## Overview

This Python project provides a complete machine learning workflow for predicting Titanic passenger survival. It combines data preprocessing, feature engineering, and ensemble learning models to create a modular and reusable pipeline. The workflow is designed to handle missing data, transform raw features into meaningful inputs for machine learning models, and optimize model performance using hyperparameter tuning.

## Data Loading

The pipeline begins by loading the training and testing datasets from CSV files using Pandas. The target variable, Survived, is separated from the training features, while passenger IDs are stored for reference. The training and test datasets are then combined into a single DataFrame to ensure consistent preprocessing across all data.

## Preprocessing and Feature Engineering

Preprocessing is handled by a series of custom functions imported from a separate module. Key steps include:

* **Handling missing values:** Median ages are imputed based on passenger class, missing fares and embarkation points are filled using class-specific statistics, and missing or malformed cabin entries are standardized.
* **Name feature processing:** Titles are extracted from passenger names and grouped into categories such as "Military," "Nobility," "Ms," and "Mrs."
* **Age and fare binning:** Passenger ages are grouped into discrete bins, and fare is normalized per ticket. Family size is also calculated from the number of siblings/spouses and parents/children onboard.
* **Column removal:** Raw columns such as Name, Age, Ticket, Fare, and intermediate calculations like Ticket\_Count and Fare\_Per\_Ticket are dropped to avoid redundancy.

## Encoding and Scaling

To prepare the data for modeling:

* Label encoding is applied to all features after converting them to string type to ensure consistency.
* One-hot encoding is applied to categorical features such as Sex, Embarked, and Title.
* Feature scaling using a MinMaxScaler transforms numerical features to a \[0, 1] range.
* The dataset is split into an 80% training set and a 20% testing set using scikit-learn’s `train_test_split`.

## Modeling

The pipeline trains and tunes two ensemble classifiers: Random Forest and AdaBoost.

* Randomized hyperparameter search explores a broad range of parameter combinations for both models.
* Grid search refines the best parameters from the randomized search to optimize performance.

The modeling modules provide dedicated functions for each model. AdaBoost includes `ada_random` and `ada_grid`, while Random Forest includes `rf_random` and `rf_grid`. Each function trains the model, performs hyperparameter search, and reports both training and test accuracy.

## Output

When executed, the script prints the results of each training stage to the console. This allows a direct comparison of the tuned Random Forest and AdaBoost models. Users can visualize distributions, handle missing data intelligently, and apply rigorous hyperparameter tuning to maximize model accuracy.

## Design and Usage

The pipeline is designed for modularity and flexibility:

* It can be run from the command line, assuming `train.csv` and `test.csv` are present in the working directory along with the supporting modules.
* Preprocessing, feature engineering, and modeling components can be easily modified or extended.
* The framework supports structured data modeling and provides a robust approach to classification tasks.

Overall, this project offers a clear, end-to-end solution for predicting Titanic survival, demonstrating best practices in data preprocessing, feature engineering, and ensemble model optimization.