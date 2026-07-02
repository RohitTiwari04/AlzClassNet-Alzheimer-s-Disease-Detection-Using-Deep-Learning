import pandas as pd
from sklearn.model_selection import train_test_split

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv(
    "../processed_data/dataset.csv"
)

# =====================================================
# UNIQUE PATIENTS
# =====================================================

patients = df["patient_id"].unique()

# =====================================================
# PATIENT-LEVEL SPLIT
# =====================================================

train_patients, test_patients = train_test_split(
    patients,
    test_size=0.2,
    random_state=42
)

# =====================================================
# CREATE TRAIN/TEST DATAFRAMES
# =====================================================

train_df = df[
    df["patient_id"].isin(train_patients)
]

test_df = df[
    df["patient_id"].isin(test_patients)
]

# =====================================================
# SAVE CSV FILES
# =====================================================

train_df.to_csv(
    "../processed_data/train.csv",
    index=False
)

test_df.to_csv(
    "../processed_data/test.csv",
    index=False
)

# =====================================================
# VERIFY NO LEAKAGE
# =====================================================

overlap = set(train_patients).intersection(
    set(test_patients)
)

print("Total samples:", len(df))

print(
    "Unique patients:",
    len(patients)
)

print(
    "\nTrain patients:",
    len(train_patients)
)

print(
    "Test patients:",
    len(test_patients)
)

print(
    "\nPatient overlap:",
    len(overlap)
)