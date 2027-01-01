
# Bank Marketing — Term Deposit Subscription Prediction

## Project Overview

This project uses Machine Learning to predict whether a bank customer will subscribe to a term deposit based on their personal and campaign-related information.

The **Logistic Regression** algorithm is used to build a binary classification model that predicts whether a customer will subscribe (`yes`) or not subscribe (`no`).

## Dataset

- **Dataset:** Bank Marketing Dataset
- **Total Records:** 45,211
- **Total Columns:** 17
- **Target Variable:** `y`
- **Prediction Classes:** `yes` and `no`

The dataset contains customer information such as age, job, marital status, education, account balance, previous campaign details, and contact information.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

1. **Data Loading:** Imported the Bank Marketing dataset.
2. **Data Exploration:** Examined dataset structure, statistical information, missing values, and class distribution.
3. **Exploratory Data Analysis:** Visualized numerical and categorical features and their relationships with the target variable.
4. **Data Preprocessing:** Separated features and target, applied feature scaling and one-hot encoding, and split the data into training and testing sets.
5. **Model Training:** Built and trained a Logistic Regression model using balanced class weights.
6. **Model Evaluation:** Evaluated performance using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
7. **Threshold Optimization:** Tuned the classification threshold using validation data to improve the balance between precision and recall.

## Model Performance

### Default Threshold (0.5)

| Metric | Subscribed Class |
|---|---:|
| Precision | 0.42 |
| Recall | 0.81 |
| F1-Score | 0.55 |

**Accuracy:** 85%

### Optimized Threshold

| Metric | Subscribed Class |
|---|---:|
| Precision | 0.48 |
| Recall | 0.72 |
| F1-Score | 0.58 |

**Accuracy:** 88%

### Additional Evaluation

| Metric | Score |
|---|---:|
| ROC-AUC | 0.9079 |
| Average Precision | 0.5376 |

## Key Observations

- The dataset is imbalanced, with approximately 88.3% non-subscribers and 11.7% subscribers.
- Balanced class weights helped the model identify more potential subscribers.
- Threshold optimization improved the F1-score from 0.55 to 0.58.
- The ROC-AUC score of 0.9079 indicates strong class-separation ability.
- The tuned threshold increased precision but reduced recall.

## Conclusion

The Logistic Regression model successfully predicts customer term-deposit subscription with 88% accuracy and a ROC-AUC score of 0.9079. Threshold optimization improved the F1-score of the subscribed class, demonstrating how adjusting the classification threshold can improve model performance for an imbalanced dataset.

## Author

**Ashraful Alam Omi**

## Project Type

Machine Learning | Binary Classification | Logistic Regression
