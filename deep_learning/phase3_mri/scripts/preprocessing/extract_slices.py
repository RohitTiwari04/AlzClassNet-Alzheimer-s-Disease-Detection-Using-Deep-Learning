import os
import cv2
import nibabel as nib
import numpy as np

# MRI path
img_path = r"../raw_oasis/OAS1_0029_MR1/RAW/OAS1_0029_MR1_mpr-1_anon.img"

# Output folder
output_folder = r"../extracted_slices/OAS1_0029_MR1"

os.makedirs(output_folder, exist_ok=True)

# Load MRI
img = nib.load(img_path)
data = img.get_fdata()

print("MRI Shape:", data.shape)

# Remove last singleton dimension
data = data[:, :, :, 0]

# Total slices
num_slices = data.shape[2]

print("Total slices:", num_slices)

# Extract middle useful slices
for i in range(30, 100):

    slice_img = data[:, :, i]

    # Normalize
    slice_img = cv2.normalize(
        slice_img,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    slice_img = np.uint8(slice_img)

    # Resize
    slice_img = cv2.resize(slice_img, (224, 224))

    # Save
    save_path = os.path.join(
        output_folder,
        f"slice_{i}.png"
    )

    cv2.imwrite(save_path, slice_img)

print("Slices extracted successfully.")