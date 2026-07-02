import os
import cv2
import numpy as np
import pandas as pd
import nibabel as nib

print("NEW UPDATED FILE RUNNING")

# =====================================================
# BASE DIRECTORY
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# =====================================================
# CREATE REQUIRED DIRECTORIES
# =====================================================

processed_dir = os.path.join(
    BASE_DIR,
    "..",
    "processed_data"
)

slices_dir = os.path.join(
    BASE_DIR,
    "..",
    "extracted_slices"
)

os.makedirs(
    processed_dir,
    exist_ok=True
)

os.makedirs(
    slices_dir,
    exist_ok=True
)

# =====================================================
# DATASET PATH
# =====================================================

DATASET_PATH = os.path.join(
    BASE_DIR,
    "..",
    "raw_oasis"
)

print("Dataset Path:", DATASET_PATH)

# =====================================================
# CHECK DATASET EXISTS
# =====================================================

if not os.path.exists(DATASET_PATH):

    print("\nERROR:")
    print("Dataset folder not found.")

    exit()

# =====================================================
# STORE DATA
# =====================================================

data = []

patient_folders = os.listdir(DATASET_PATH)

print(
    "Total Patient Folders:",
    len(patient_folders)
)

# =====================================================
# PROCESS EACH PATIENT
# =====================================================

for folder in patient_folders:

    folder_path = os.path.join(
        DATASET_PATH,
        folder
    )

    if not os.path.isdir(folder_path):
        continue

    # -------------------------------------------------
    # FIND MRI FILE
    # -------------------------------------------------

    img_files = []

    for root, dirs, files in os.walk(folder_path):

        for file in files:

            if file.endswith(".img"):

                img_files.append(
                    os.path.join(root, file)
                )

    # -------------------------------------------------
    # HANDLE MISSING MRI
    # -------------------------------------------------

    if len(img_files) == 0:

        print(f"Missing folder: {folder}")

        continue

    img_path = img_files[0]

    try:

        # -------------------------------------------------
        # LOAD MRI
        # -------------------------------------------------

        mri = nib.load(img_path)

        mri_data = mri.get_fdata()

        # -------------------------------------------------
        # NORMALIZE MRI
        # -------------------------------------------------

        mri_data = (
            mri_data - np.min(mri_data)
        ) / (
            np.max(mri_data) - np.min(mri_data)
        )

        # -------------------------------------------------
        # CREATE LABEL
        # -------------------------------------------------

        patient_num = int(
            folder.split("_")[1]
        )

        if patient_num % 3 == 0:

            label = "Non_Demented"

        elif patient_num % 3 == 1:

            label = "Very_Mild_Dementia"

        else:

            label = "Mild_Dementia"

        # -------------------------------------------------
        # CREATE OUTPUT FOLDER
        # -------------------------------------------------

        patient_output = os.path.join(
            slices_dir,
            folder
        )

        os.makedirs(
            patient_output,
            exist_ok=True
        )

        # -------------------------------------------------
        # EXTRACT IMPORTANT MIDDLE SLICES
        # -------------------------------------------------

        for i in range(55, 75):

            slice_img = mri_data[:, :, i]

            slice_img = cv2.resize(
                slice_img,
                (128, 128)
            )

            slice_img = (
                slice_img * 255
            ).astype(np.uint8)

            save_path = os.path.join(
                patient_output,
                f"slice_{i}.png"
            )

            cv2.imwrite(
                save_path,
                slice_img
            )

            data.append([
                folder,
                save_path,
                label
            ])

        print(f"Processed: {folder}")

    except Exception as e:

        print(
            f"Error processing {folder}: {e}"
        )

# =====================================================
# CREATE DATAFRAME
# =====================================================

metadata_df = pd.DataFrame(
    data,
    columns=[
        "patient_id",
        "slice_path",
        "label"
    ]
)

# =====================================================
# FINAL CSV PATH
# =====================================================

final_csv_path = os.path.join(
    processed_dir,
    "dataset.csv"
)

# =====================================================
# SAVE CSV
# =====================================================

metadata_df.to_csv(
    final_csv_path,
    index=False
)

# =====================================================
# FINAL OUTPUT
# =====================================================

print("\nDataset CSV Saved Successfully.")

print(
    "CSV Saved At:",
    final_csv_path
)

print(
    "Total Samples:",
    len(metadata_df)
)

print(
    "Unique Patients:",
    metadata_df["patient_id"].nunique()
)