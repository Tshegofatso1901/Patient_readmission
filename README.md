# 🏥 Predicting 30-Day Patient Readmission | Machine Learning Project

## 📌 Project Overview

This project focuses on developing a Machine Learning model to predict whether a patient will be readmitted to hospital within 30 days after being discharged.

The project is based on a healthcare startup that wants to help hospitals identify patients who may be at risk of readmission.

By analysing historical patient admission data, the objective is to build a predictive model that can support healthcare professionals in identifying high-risk patients and providing appropriate follow-up care.

The project uses Python and Machine Learning techniques to clean data, explore patterns, select important features, train predictive models and evaluate their performance.

## 🎯 Project Objectives

The main objectives of this project are to:

- Analyse historical patient admission data.
- Clean and prepare the dataset for Machine Learning.
- Identify factors associated with patient readmission.
- Explore relationships between patient characteristics and readmission.
- Select the most important predictive features.
- Develop and compare different Machine Learning models.
- Evaluate model performance using appropriate classification metrics.
- Identify the best-performing model for predicting patient readmission.
- Provide recommendations that could help hospitals reduce avoidable readmissions.

## 📂 Dataset Description

The dataset contains **3,000 hospital admission records** with 10 fields.

Each row represents one hospital admission.

| Column | Description |
|---|---|
| Patient ID | Unique patient admission identifier |
| Age | Patient's age at admission |
| Gender | Patient gender |
| Admission Type | Elective or Emergency |
| Length of Stay | Number of days spent in hospital |
| Number of Diagnoses | Number of diagnoses recorded |
| Blood Pressure | Patient's blood pressure at admission |
| Blood Sugar Levels | Patient's blood sugar reading |
| Previous Admissions | Number of previous hospital admissions |
| Readmission | Target variable indicating readmission within 30 days |

**Target Variable:** Readmission (Yes/No)

## 🛠️ Tools and Technologies

The following tools and Python libraries are used in this project:

- **Python:** Main programming language.
- **Pandas:** Data cleaning and manipulation.
- **NumPy:** Numerical calculations.
- **Matplotlib:** Data visualisation.
- **Seaborn:** Statistical visualisation.
- **Scikit-learn:** Machine Learning model development and evaluation.
- **SciPy:** Statistical testing.
- **Jupyter Notebook:** Interactive analysis and documentation.
- **GitHub:** Project documentation and version control.

## 🔍 Project Methodology

The project follows five main stages.

### 1. Data Preprocessing and Cleaning

The first stage focuses on understanding and preparing the dataset.

Activities include:

- Inspecting the dataset structure.
- Checking missing values.
- Identifying duplicate records.
- Checking incorrect and unusual values.
- Validating data types and ranges.
- Handling missing and invalid values.
- Encoding categorical variables.
- Scaling numerical features.
- Splitting the dataset into training and testing sets using stratification.

A preprocessing pipeline is used to prevent data leakage between training and testing data.

### 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand patient characteristics and identify patterns related to readmission.

The analysis includes:

- Distribution of patient ages.
- Gender distribution.
- Admission type distribution.
- Length of hospital stay.
- Number of diagnoses.
- Blood pressure and blood sugar distributions.
- Previous hospital admissions.
- Readmission rates across different patient groups.
- Correlation analysis.

Visualisations are created using Matplotlib and Seaborn to communicate important findings.

### 3. Feature Selection

Feature selection helps identify the variables that contribute most to predicting patient readmission.

The following techniques are considered:

- Chi-square statistical test.
- T-test.
- Point-biserial correlation.
- Mutual information.
- Random Forest feature importance.
- L1 regularisation.
- Permutation importance.

The Patient ID field is excluded because it is an identifier rather than a meaningful predictive feature.

The selected features are used to develop the final predictive models.

### 4. Machine Learning Model Development

Different classification algorithms are developed and compared.

The models include:

**Logistic Regression**

Used as a baseline classification model to estimate the probability of patient readmission.

**Decision Tree Classifier**

Used to identify patterns and relationships between patient characteristics and readmission outcomes.

**Random Forest Classifier**

Used to combine multiple decision trees to improve predictive performance and identify important features.

Model development includes:

- Stratified cross-validation.
- Hyperparameter tuning using GridSearchCV.
- Class imbalance handling.
- Class weighting and threshold adjustments.
- Model comparison using ROC-AUC scores.

### 5. Model Evaluation and Testing

The final selected model is evaluated using the test dataset.

The evaluation metrics include:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness |
| Precision | Measures how many predicted readmissions are actual readmissions |
| Recall | Measures how many actual readmissions are correctly identified |
| F1-Score | Balances precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

Additional evaluation techniques include:

- Confusion Matrix.
- ROC Curve.
- Precision-Recall Curve.
- Training versus testing performance comparison.
- Overfitting assessment.
- Classification threshold analysis.

The test dataset is reserved for final evaluation to ensure an honest assessment of model performance.

## 📊 Data Visualisation

The project includes visualisations to help understand the dataset and communicate findings.

Examples include:

- Patient age distribution.
- Readmission distribution.
- Gender and admission type comparisons.
- Length of stay by readmission status.
- Correlation heatmap.
- Feature importance chart.
- Model performance comparison.
- Confusion matrix.
- ROC curve.
- Precision-Recall curve.

## 💡 Expected Business Insights

The analysis aims to identify:

- Patient characteristics associated with readmission.
- Whether previous admissions influence readmission risk.
- Whether longer hospital stays are associated with readmission.
- Which patient features contribute most to predictions.
- Which Machine Learning model performs best.
- How hospitals could use predictive insights to improve patient follow-up care.

## 🚀 Business Recommendations

The final recommendations will be based on the actual findings from the analysis.

Potential areas of improvement include:

1. **Early Patient Identification:** Use the predictive model to identify patients who may require additional attention before
