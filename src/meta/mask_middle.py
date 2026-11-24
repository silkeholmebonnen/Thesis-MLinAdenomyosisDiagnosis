import numpy as np
import nibabel as nib

mask_middle_arr = []
volume_middle_arr = []
offset_arr = []
offset_percent_arr = []

for i in range(1,50):
    if i == 21 or i == 22 or i == 45:
        continue

    filepath= f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/ultrasound_ml/ml/nnUnet/inference_output/fibroma/uterus_{str(i).zfill(4)}.nii.gz"
    vol = nib.load(filepath).get_fdata().astype(np.float32)

    coords = np.argwhere(vol > 0)          # every voxel that is part of the mask
    mask_middle = coords[:, 1].mean()      # average position along axis 1
    volume_middle = (vol.shape[1] - 1) / 2

    offset = mask_middle - volume_middle

    mask_middle_arr.append(mask_middle)
    volume_middle_arr.append(volume_middle)
    offset_arr.append(abs(offset))
    offset_percent_arr.append(abs(offset) / vol.shape[1] * 100)

    # print(f"shape: {vol.shape}")
    # print("mask middle:  ", mask_middle)
    # print("volume middle:", volume_middle)
    # print("offset:       ", offset)
    # print(f"{abs(offset) / vol.shape[1] * 100:.1f}% of the axis length")

for i in range(1,50):
    if i == 36:
        continue

    filepath= f"/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/ultrasound_ml/ml/nnUnet/inference_output/septum/uterus_{str(i).zfill(4)}.nii.gz"
    vol = nib.load(filepath).get_fdata().astype(np.float32)

    coords = np.argwhere(vol > 0)          # every voxel that is part of the mask
    mask_middle = coords[:, 1].mean()      # average position along axis 1
    volume_middle = (vol.shape[1] - 1) / 2

    offset = mask_middle - volume_middle

    mask_middle_arr.append(mask_middle)
    volume_middle_arr.append(volume_middle)
    offset_arr.append(abs(offset))
    offset_percent_arr.append(abs(offset) / vol.shape[1] * 100)


mask_middle_arr = np.array(mask_middle_arr)
volume_middle_arr = np.array(volume_middle_arr)
offset_arr = np.array(offset_arr)
offset_percent_arr = np.array(offset_percent_arr)

print("\n-------------------------")
print(f"Mean mask middle: {mask_middle_arr.mean()}")
print(f"Mean volume middle: {volume_middle_arr.mean()}")
print(f"Mean percentage offset from middle: {offset_percent_arr.mean()}")
print(f"Std percentage offset from middle: {offset_percent_arr.std()}")
print(f"Max percentage offset from middle: {offset_percent_arr.max()}")
print(f"Mean offset from middle: {offset_arr.mean()}")
print(f"Std offset from middle: {offset_arr.std()}")
print(f"Max offset from middle: {offset_arr.max()}")

count_over = len([x for x in offset_percent_arr if x > 10])
percentage = (count_over / len(offset_percent_arr)) * 100
print(f"Percentage over 10%: {percentage}% ")

count_over = len([x for x in offset_percent_arr if x > 5])
percentage = (count_over / len(offset_percent_arr)) * 100
print(f"Percentage over 5%: {percentage}% ")

count_over = len([x for x in offset_arr if x > 30])
percentage = (count_over / len(offset_percent_arr)) * 100
print(f"Percentage over 30 pixels away from center: {percentage} ")

count_over = len([x for x in offset_arr if x > 50])
percentage = (count_over / len(offset_percent_arr)) * 100
print(f"Percentage over 50 pixels away from center: {percentage} ")