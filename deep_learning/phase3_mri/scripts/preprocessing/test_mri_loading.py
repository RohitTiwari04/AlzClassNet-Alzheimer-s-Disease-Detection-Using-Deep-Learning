import nibabel as nib
import matplotlib.pyplot as plt

# =====================================================
# MRI FILE PATH
# =====================================================

MRI_PATH = "../raw_data/ras_oasis/OAS1_0001_MR1/PROCESSED/MPRAGE/T88_111/OAS1_0001_MR1_mpr-1_anon_111_t88_gfc.img"

# =====================================================
# LOAD MRI
# =====================================================

mri = nib.load(MRI_PATH)

mri_data = mri.get_fdata()

print("MRI Shape:", mri_data.shape)

# =====================================================
# SHOW MIDDLE SLICE
# =====================================================

middle_slice = mri_data[:, :, mri_data.shape[2] // 2]

plt.imshow(middle_slice, cmap="gray")

plt.title("Middle MRI Slice")

plt.axis("off")

plt.show()