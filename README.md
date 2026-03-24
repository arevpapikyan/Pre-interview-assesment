# Pre-Interview Acceptance Classifier

A machine learning project that predicts whether a candidate will be accepted for an interview, based on employee attributes. Three classifiers are trained, tuned, and compared: Logistic Regression, Naive Bayes, and K-Nearest Neighbors.

---

## Dataset

**Source:** [Kaggle — Pre-Interview Acceptance](https://www.kaggle.com/datasets/raneemrefaie/pre-interview-acceptance)

| Feature                        | Type        | Description                                              |
| ------------------------------ | ----------- | -------------------------------------------------------- |
| `Age`                        | int         | Candidate's age                                          |
| `BusinessTravel`             | categorical | Travel frequency (e.g. Travel_Rarely, Travel_Frequently) |
| `Education`                  | int         | Education level (numeric)                                |
| `MaritalStatus`              | categorical | Single / Married / Divorced                              |
| `OverTime`                   | binary      | Whether the candidate works overtime (Yes/No)            |
| `EmployeeNumber`             | int         | Unique ID — dropped during preprocessing                |
| `DailyRate`                  | int         | Daily compensation rate                                  |
| `Gender`                     | binary      | Male / Female                                            |
| `accepted for the interview` | bool        | **Target variable**                                |

1,492 rows · No missing values.

---

## Project Structure

```
├── models.ipynb        # Main notebook: preprocessing, training, evaluation
├── requirements.txt    # Python dependencies
├── .gitignore          # Ignores virtual environment folder
└── README.md
```

---

## Methodology

### Preprocessing

* **Dropped:** `EmployeeNumber` (ID column with no predictive value)
* **Binary encoded:** `OverTime` (No→0, Yes→1) and `Gender` (Male→0, Female→1)
* **OneHotEncoded:** `BusinessTravel`, `MaritalStatus` — nominal categories with no natural order
* **StandardScaled:** `Age`, `DailyRate`, `Education`

> Note: `OrdinalEncoder` was intentionally avoided for categorical columns since they lack a clear, meaningful order. `BusinessTravel` could be interpreted as ordinal, but the spacing between categories is ambiguous, making OneHotEncoding the safer choice.

### Train/Test Split

* 80/20 split with `stratify=y` to preserve class balance
* `random_state=42`

### Hyperparameter Tuning

All models are tuned using `GridSearchCV` with 5-fold cross-validation, optimizing for  **F1 score** .

F1 was chosen because the target class is imbalanced (few positive "Accepted" cases). Optimizing accuracy would bias models toward the majority class. F1 balances precision and recall, ensuring meaningful detection of accepted candidates.

---

## Models & Results

### Best Parameters

| Model               | Best Parameters                                            |
| ------------------- | ---------------------------------------------------------- |
| Logistic Regression | `C=10`,`penalty=l2`,`solver=liblinear`               |
| Naive Bayes         | `var_smoothing ≈ 0.055`                                 |
| KNN                 | `metric=manhattan`,`n_neighbors=3`,`weights=uniform` |

### Performance Comparison

| Model               | CV F1 Score | Test F1 Score |
| ------------------- | ----------- | ------------- |
| Logistic Regression | 0.8522      | 0.9699        |
| Naive Bayes         | 0.8531      | 0.9666        |
| KNN                 | 0.7687      | 0.9599        |

CV and test F1 scores are closely aligned across all models, indicating no significant overfitting or underfitting.

### Classification Report (Test Set - "Accepted" class)

| Model               | Precision | Recall | F1   |
| ------------------- | --------- | ------ | ---- |
| Logistic Regression | 0.87      | 0.84   | 0.85 |
| Naive Bayes         | 0.77      | 0.97   | 0.86 |
| KNN                 | 0.85      | 0.74   | 0.79 |

---

## Conclusions

* **Logistic Regression** offers the most balanced behavior ()reliable predictions with no extreme bias toward either false positives or false negatives). It is the recommended default choice.
* **Naive Bayes** achieves the highest recall (0.97) for the Accepted class, meaning it almost never misses a qualified candidate. The trade-off is more false positives (lower precision: 0.77). Preferred when the cost of missing an accepted candidate is high.
* **KNN** is the weakest performer here, with the lowest recall (0.74) and F1 (0.79) for the minority class, showing a bias toward the majority (Rejected) class.

---

## Requirements

Dependencies are listed in `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```

---

## Usage

1. Open `models.ipynb` in Jupyter.
2. Run all cells in order. The notebook will automatically download the dataset via `kagglehub`.
