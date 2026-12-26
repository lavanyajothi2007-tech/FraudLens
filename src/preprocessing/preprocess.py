import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==================================================
# FRAUDLENS - DATA PREPROCESSING
# ==================================================

print("\n========== FRAUDLENS PREPROCESSING ==========\n")


# STEP 1: LOAD DATASET

INPUT_PATH = "data/raw/creditcard.csv"
OUTPUT_DIR = "data/processed"

df = pd.read_csv(INPUT_PATH)

print("STEP 1: DATASET LOADED")
print("Original dataset shape:", df.shape)


# STEP 2: CHECK AND REMOVE DUPLICATES

duplicate_count = df.duplicated().sum()

print("\nSTEP 2: DUPLICATE ANALYSIS")
print("Duplicate records:", duplicate_count)

df = df.drop_duplicates()

print("Dataset after duplicate removal:", df.shape)


# STEP 3: CHECK MISSING VALUES

missing_values = df.isnull().sum().sum()

print("\nSTEP 3: MISSING VALUE ANALYSIS")
print("Total missing values:", missing_values)

if missing_values > 0:
    raise ValueError(
        "Missing values detected. Handle them before training."
    )


# STEP 4: SEPARATE FEATURES AND TARGET

X = df.drop("Class", axis=1)
y = df["Class"]

print("\nSTEP 4: FEATURES AND TARGET")
print("Features shape:", X.shape)
print("Target shape:", y.shape)


# STEP 5: TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nSTEP 5: TRAIN-TEST SPLIT")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# STEP 6: FEATURE SCALING

scaler = StandardScaler()

scale_columns = ["Time", "Amount"]

X_train = X_train.copy()
X_test = X_test.copy()

# Fit only on training data
X_train[scale_columns] = scaler.fit_transform(
    X_train[scale_columns]
)

# Apply training scaler to testing data
X_test[scale_columns] = scaler.transform(
    X_test[scale_columns]
)

print("\nSTEP 6: FEATURE SCALING COMPLETED")

print("\nScaled feature means:")
print(X_train[scale_columns].mean())

print("\nScaled feature standard deviations:")
print(X_train[scale_columns].std())


# STEP 7: CREATE OUTPUT DIRECTORY

os.makedirs(OUTPUT_DIR, exist_ok=True)


# STEP 8: SAVE PROCESSED DATASETS

X_train.to_csv(
    f"{OUTPUT_DIR}/X_train.csv",
    index=False
)

X_test.to_csv(
    f"{OUTPUT_DIR}/X_test.csv",
    index=False
)

y_train.to_csv(
    f"{OUTPUT_DIR}/y_train.csv",
    index=False
)

y_test.to_csv(
    f"{OUTPUT_DIR}/y_test.csv",
    index=False
)


# STEP 9: SAVE SCALER

joblib.dump(
    scaler,
    f"{OUTPUT_DIR}/scaler.pkl"
)


# STEP 10: SAVE FEATURE INFORMATION

joblib.dump(
    scale_columns,
    f"{OUTPUT_DIR}/scale_columns.pkl"
)


# STEP 11: FINAL SUMMARY

print("\n========== FINAL SUMMARY ==========")

print("Original records:", 284807)
print("Cleaned records:", len(df))
print("Removed duplicates:", duplicate_count)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training fraud records:", (y_train == 1).sum())
print("Testing fraud records:", (y_test == 1).sum())

print("\nSAVED FILES:")

print("1. X_train.csv")
print("2. X_test.csv")
print("3. y_train.csv")
print("4. y_test.csv")
print("5. scaler.pkl")
print("6. scale_columns.pkl")

print("\nFRAUDLENS PREPROCESSING COMPLETED SUCCESSFULLY!")