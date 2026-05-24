# 🚢 AI/ML Internship — Week 05  
# Supervised Learning — Classification (Titanic Survival Prediction)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-Titanic-red)

---

# 📌 Project Overview

This project was completed as part of my **AI/ML Internship — Week 05** focused on **Supervised Machine Learning (Classification)** using the famous Titanic Survival dataset.

The main goal of this project was to build multiple classification models capable of predicting whether a passenger survived the Titanic disaster based on passenger information such as gender, age, fare, ticket class, and family size.

The project covers the complete machine learning pipeline including:

✅ Data Cleaning  
✅ Feature Engineering  
✅ Feature Scaling  
✅ Model Training  
✅ Hyperparameter Tuning  
✅ Cross-Validation  
✅ Residual Diagnostics  
✅ ROC & Precision-Recall Analysis  
✅ Learning Curves  
✅ Feature Importance Analysis  
✅ Model Comparison Dashboard  
✅ Saving & Reloading ML Pipelines

---

# 📂 Dataset Information

## Titanic Survival Dataset

The dataset contains passenger information from the Titanic ship disaster.

### Target Variable

| Value | Meaning |
|---|---|
| 0 | Did Not Survive |
| 1 | Survived |

---

# 📊 Dataset Shape

| Rows | Columns |
|---|---|
| 891 | 12 |

---

# ⚙️ Technologies & Libraries Used

## 🖥️ Programming Language
- Python

## 📚 Libraries
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn
- SciPy
- Joblib

---

# 🧹 Data Preprocessing & Feature Engineering

The following preprocessing steps were applied before model training:

## Missing Value Handling
- Filled missing `Age` values using median
- Filled missing `Embarked` values using mode

---

## Feature Removal
The following columns were removed because they contained irrelevant or high-cardinality information:

- PassengerId
- Name
- Ticket
- Cabin

---

## Encoding
### Binary Encoding
```python
male = 1
female = 0
```

### One-Hot Encoding
Applied on:
- Embarked

---

## Engineered Features

### FamilySize
```python
FamilySize = SibSp + Parch + 1
```

### IsAlone
```python
IsAlone = (FamilySize == 1)
```

---

## Feature Transformation
Applied logarithmic transformation on Fare:

```python
np.log1p(Fare)
```

This reduced skewness and improved model learning.

---

## Feature Scaling
Applied using:

```python
StandardScaler()
```

Scaler was:
- Fitted only on training data
- Applied to both training & testing data

This prevented data leakage.

---

# 🤖 Machine Learning Models Implemented

---

# 1️⃣ Logistic Regression

## Purpose
Used as a baseline classification model.

## Key Highlights
- Threshold analysis performed
- Coefficient interpretation completed
- Confusion matrix evaluated
- ROC & PR curves analyzed

## Important Findings
Most influential features:
- Sex
- Pclass
- Age
- Fare

---

# 2️⃣ K-Nearest Neighbours (KNN)

## Experiments Performed
- Tested K values from 1 → 30
- Compared:
  - Accuracy
  - Precision
  - Recall
  - F1-score

## Distance Metrics Compared
- Euclidean
- Manhattan
- Minkowski

## Best Result
KNN achieved the highest test F1-score among all models.

---

# 3️⃣ Decision Tree Classifier

## Analysis Performed
- Depth analysis
- Gini vs Entropy
- Overfitting analysis
- Tree visualization
- Feature importance analysis

## Key Observation
Deeper trees caused significant overfitting.

---

# 4️⃣ Random Forest Classifier

## Experiments Performed
- Tested multiple `n_estimators`
- Hyperparameter tuning using GridSearchCV
- Feature importance analysis
- Cross-validation analysis

## Best Parameters

```python
{
 'max_depth': 10,
 'max_features': 'sqrt',
 'min_samples_split': 5,
 'n_estimators': 100
}
```

---

# 5️⃣ Regularization Models

## Ridge Regression
Used for:
- Coefficient shrinkage analysis
- Regularization path visualization

---

## Lasso Regression
Used for:
- Automatic feature selection
- Coefficient elimination analysis

---

# 📊 Model Evaluation Techniques

The following evaluation techniques were applied:

✅ Confusion Matrix  
✅ ROC Curve  
✅ Precision-Recall Curve  
✅ Cross-Validation  
✅ Learning Curves  
✅ Residual Diagnostics  
✅ Feature Importance Analysis  
✅ Overfitting Analysis  
✅ Coefficient Path Analysis

---

# 📈 Final Model Comparison

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.821 | 0.754 | 0.845 |
| Best KNN | 0.832 | 0.773 | 0.831 |
| Decision Tree | 0.776 | 0.662 | 0.776 |
| Random Forest | 0.816 | 0.729 | 0.835 |

---

# 🏆 Best Performing Model

# ✅ Random Forest Classifier

Although KNN achieved the highest test F1-score, Random Forest provided the best balance between:

- Stability
- Generalization
- Cross-validation consistency
- ROC-AUC performance
- Feature interpretability

---

# 📊 Project Visualizations

---

# 🧠 Final Dashboard

![Week 05 Dashboard](week5_dashboard.png)

---

# 🌲 Decision Tree Visualization

![Decision Tree](decision_tree.png)

---

# 📉 Decision Tree Analysis Dashboard

![Decision Tree Analysis](decision_tree_analysis.png)

---

# 📌 Important Insights

## Most Influential Features

The following features consistently appeared as the strongest predictors across multiple models:

1. Sex
2. Fare
3. Age
4. Pclass
5. FamilySize

---

## Key Survival Insight

Female passengers and passengers from higher ticket classes had significantly higher survival probabilities.

---

# 📊 Cross-Validation Summary

5-Fold Stratified Cross-Validation was applied on all classification models.

## Best Mean CV F1-Score
✅ Random Forest

## Lowest Variance Across Folds
✅ Logistic Regression / KNN

This demonstrated that Random Forest achieved strong generalization while KNN and Logistic Regression showed highly stable behavior.

---

# 📉 Residual Analysis Findings

Residual diagnostics revealed:

- Residuals were not normally distributed
- Some confident misclassifications existed
- Random Forest handled non-linear relationships effectively
- Classification residuals behaved differently from regression assumptions

---

# 💾 Model Saving & Reloading

The best model pipeline was saved using Joblib.

## Save Model

```python
joblib.dump(best_pipeline, 'week5_best_model.pkl')
```

## Reload Model

```python
loaded_model = joblib.load('week5_best_model.pkl')
```

---

# 📁 Repository Structure

```text
📦 AI-ML-Internship-Week05
│
├── week5_dashboard.png
├── decision_tree.png
├── decision_tree_analysis.png
├── week5_best_model.pkl
├── notebook.ipynb
├── README.md
```

---

# 🧠 Major Learnings

This project improved my understanding of:

- Classification Algorithms
- Ensemble Learning
- Hyperparameter Tuning
- Cross-Validation
- Bias vs Variance
- Overfitting vs Underfitting
- Feature Engineering
- Regularization
- Residual Diagnostics
- Model Evaluation Metrics

---

# 🚀 Future Improvements

Possible future enhancements include:

- XGBoost
- LightGBM
- Ensemble Stacking
- SHAP Explainability
- Bayesian Hyperparameter Optimization
- Advanced Feature Engineering

