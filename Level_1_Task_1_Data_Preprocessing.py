import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 1. Load dataset
df = pd.read_csv("iris.csv")

print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values per column:\n", df.isnull().sum())

# 2. Handle missing values (safe fallback for numeric and categorical columns)
num_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
cat_cols = ["species"]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# 3. Encode categorical target column
label_encoder = LabelEncoder()
df["species_encoded"] = label_encoder.fit_transform(df["species"])
print(
    "\nSpecies encoding:",
    dict(
        zip(
            label_encoder.classes_,
            label_encoder.transform(label_encoder.classes_),
        )
    ),
)

# 4. Split into features/target and train/test sets
X = df[num_cols]
y = df["species_encoded"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Standardize numerical features after splitting to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_df = pd.DataFrame(X_train_scaled, columns=num_cols)
X_test_df = pd.DataFrame(X_test_scaled, columns=num_cols)

print("\nX_train shape:", X_train_df.shape)
print("X_test shape:", X_test_df.shape)
print("Train scaled mean:", np.round(X_train_df.mean().values, 4))
print("Train scaled std:", np.round(X_train_df.std().values, 4))