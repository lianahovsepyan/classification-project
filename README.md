# Heart Disease Prediction – Classification Challenge

## 1. Introduction

This project focuses on predicting the presence of heart disease using machine learning classification algorithms. The models use patient health indicators such as age, sex, chest pain type, resting blood pressure, cholesterol level, maximum heart rate, and other medical features.

The project uses the Heart Disease dataset, which contains 303 patient records and 14 columns, including 13 input features and one target variable.

The main goal is to preprocess the data, explore its characteristics, train three classification models, and compare their performance.

## 2. Dataset

The dataset is stored locally in the project directory as `heart.csv`.

- **Number of records:** 303
- **Number of input features:** 13
- **Target variable:** `target`
- **Target classes:**
  - `0` – No heart disease
  - `1` – Heart disease

The dataset contains:
- 165 records with target class 1 (approximately 54.46%).
- 138 records with target class 0 (approximately 45.54%).

No missing values were found in the dataset.

## 3. Technologies and Libraries

The project was implemented using Python and the following libraries:

- **Pandas:** Data loading and manipulation.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualizations and correlation heatmaps.
- **Scikit-learn:** Data preprocessing, model training, and evaluation.

### Main Scikit-learn functions and classes

- `train_test_split()` – Splits the dataset into training and testing sets.
- `StandardScaler` – Standardizes numerical features.
- `LogisticRegression` – Logistic Regression classification model.
- `GaussianNB` – Gaussian Naive Bayes classification model.
- `KNeighborsClassifier` – K-Nearest Neighbors classification model.
- `accuracy_score()` – Calculates model accuracy.
- `confusion_matrix()` – Displays correct and incorrect predictions.
- `classification_report()` – Provides precision, recall, F1-score, and support.

## 4. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset using Pandas.
2. Checked the dataset structure and missing values.
3. Separated the input features (`X`) from the target variable (`y`).
4. Split the data into training and testing sets:
   - 80% for training (242 records).
   - 20% for testing (61 records).
5. Used stratified splitting to preserve the target class distribution.
6. Applied `StandardScaler` to standardize the features. The scaler was fitted on the training data and then applied to both training and testing data.

## 5. Exploratory Data Analysis

Several visualizations were created to better understand the dataset:

- **Target Distribution:** Shows the number of patients in each target class.
- **Feature Correlation Heatmap:** Illustrates the correlations between the dataset's numerical features.
- **Model Accuracy Comparison:** Compares the accuracy of the three trained classification models.

### Model Accuracy Comparison

| Model | Accuracy |
|---|---:|
| Logistic Regression | 80.33% |
| Naive Bayes | 81.97% |
| KNN | 80.33% |

**Observation:** Naive Bayes achieved the highest accuracy of 81.97%. Logistic Regression and KNN both achieved 80.33%. The difference between the highest and lowest accuracy was approximately 1.64 percentage points, indicating similar overall performance among the three models.

## 6. Model Training and Evaluation

Three classification algorithms were trained and evaluated using the same training and testing datasets.

### 6.1 Logistic Regression

**Accuracy: 80.33%**

Confusion Matrix:

```text
[[19  9]
 [ 3 30]]
```

Classification Report:

```text
              precision    recall  f1-score   support

           0       0.86      0.68      0.76        28
           1       0.77      0.91      0.83        33

    accuracy                           0.80        61
   macro avg       0.82      0.79      0.80        61
weighted avg       0.81      0.80      0.80        61
```

### 6.2 Naive Bayes (GaussianNB)

**Accuracy: 81.97%**

Confusion Matrix:

```text
[[20  8]
 [ 3 30]]
```

Classification Report:

```text
              precision    recall  f1-score   support

           0       0.87      0.71      0.78        28
           1       0.79      0.91      0.85        33

    accuracy                           0.82        61
   macro avg       0.83      0.81      0.81        61
weighted avg       0.83      0.82      0.82        61
```

### 6.3 K-Nearest Neighbors (KNN)

**Accuracy: 80.33%**

Confusion Matrix:

```text
[[19  9]
 [ 3 30]]
```

Classification Report:

```text
              precision    recall  f1-score   support

           0       0.86      0.68      0.76        28
           1       0.77      0.91      0.83        33

    accuracy                           0.80        61
   macro avg       0.82      0.79      0.80        61
weighted avg       0.81      0.80      0.80        61
```

## 7. Model Comparison and Conclusion

The three classification models achieved relatively similar results on the test dataset.

- Logistic Regression achieved an accuracy of 80.33%.
- Naive Bayes achieved the highest accuracy of 81.97%.
- KNN achieved an accuracy of 80.33%.

Based on accuracy, **Naive Bayes was the best-performing model** among the three tested algorithms.

However, the difference in accuracy was small. Therefore, accuracy alone should not be considered sufficient to determine the best model for a medical prediction task. Other evaluation metrics, particularly recall and false negative predictions, are also important.

## 8. Example Patient Prediction

The Naive Bayes model was also used to predict the result for one patient selected from the test dataset.

- **Predicted class:** 0 – No heart disease detected.
- **Actual class:** 0 – No heart disease.

The model correctly classified this individual test sample.

**Note:** This project is intended for educational and machine learning practice purposes only. Its predictions are not medical diagnoses and should not be used as a substitute for professional medical evaluation.

## 9. How to Run

### Step 1. Clone the repository

```bash
git clone https://github.com/lianahovsepyan/classification-project.git
cd classification-project
```

### Step 2. Install the required libraries

```bash
python3 -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Step 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 4. Run the project

1. Open `heart_disease.ipynb`.
2. Make sure `heart.csv` is in the same project directory.
3. Run all notebook cells sequentially to reproduce the data preprocessing, visualizations, model training, and evaluation results.

## 10. Project Structure

```text
classification-project/
│
├── heart.csv
├── heart_disease.ipynb
└── README.md
```
