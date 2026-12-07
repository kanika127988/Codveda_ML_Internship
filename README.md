# Codveda Technology — Machine Learning Internship

Repository for tasks completed during the **Machine Learning Internship** at **Codveda Technology**.

## Project Structure

```text
Codveda_ML_Internship/
├── Level_1_Task_1_Data_Preprocessing.py
├── iris.csv
├── README.md
├── .gitignore
└── outputs/
    ├── X_train_scaled.csv
    ├── X_test_scaled.csv
    ├── y_train.csv
    └── y_test.csv
```

## Setup & Installation

1. Create and activate a virtual environment:
   ```powershell
   uv venv
   ```
2. Install required Python libraries:
   ```powershell
   uv pip install pandas scikit-learn numpy
   ```

---

## Level 1 (Basic)

### Task 1: Data Preprocessing for Machine Learning
- **Dataset:** `iris.csv` (150 rows, 5 columns)
- **Tools:** Python, `pandas`, `scikit-learn`, `numpy`
- **Steps Performed:**
  - Loaded `iris.csv` and inspected dataset dimensions and missing values.
  - Applied missing-value handling (`fillna` median/mode fallback) for numerical and categorical columns.
  - Encoded categorical target labels (`species`: `setosa`, `versicolor`, `virginica`) into numeric codes (`0`, `1`, `2`) using `LabelEncoder`.
  - Split data into training (80%, 120 rows) and testing (20%, 30 rows) sets with stratification (`random_state=42`).
  - Standardized numerical features (`mean ≈ 0`, `std ≈ 1`) using `StandardScaler` after splitting to prevent data leakage.
- **Run Command:**
  ```powershell
  python Level_1_Task_1_Data_Preprocessing.py
  ```

---

## Author & Links
- **Intern:** Kanika Saravanan
- **Tags:** `#CodvedaJourney` `#CodvedaExperience` `#FutureWithCodveda`