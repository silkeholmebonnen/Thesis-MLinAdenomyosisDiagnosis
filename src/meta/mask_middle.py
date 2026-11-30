import numpy as np
import nibabel as nib

mask_middle_arr = []
volume_middle_arr = []
offset_arr = []
offset_percent_arr = []

base_path = (
    "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/"
    "ultrasound_ml/ml/nnUnet/inference_output"
)

folders = {
    "fibroma": [21, 22, 45],
    "septum": [36]
}

for folder, exclude in folders.items():
    for i in range(1, 50):
        if i in exclude:
            continue

        filepath = f"{base_path}/{folder}/uterus_{str(i).zfill(4)}.nii.gz"
        vol = nib.load(filepath).get_fdata().astype(np.float32)

        coords = np.argwhere(vol > 0)

        # Calculate middle along all three axes
        mask_middle = coords.mean(axis=0)
        volume_middle = (np.array(vol.shape) - 1) / 2

        offset = np.abs(mask_middle - volume_middle)
        offset_percent = offset / np.array(vol.shape) * 100

        mask_middle_arr.append(mask_middle)
        volume_middle_arr.append(volume_middle)
        offset_arr.append(offset)
        offset_percent_arr.append(offset_percent)


mask_middle_arr = np.array(mask_middle_arr)
volume_middle_arr = np.array(volume_middle_arr)
offset_arr = np.array(offset_arr)
offset_percent_arr = np.array(offset_percent_arr)

print(f"Number of volumes: {len(offset_arr)}")

for axis in range(3):
    print("\n-------------------------")
    print(f"AXIS {axis}")
    print("-------------------------")

    offsets = offset_arr[:, axis]
    offsets_percent = offset_percent_arr[:, axis]

    print(f"Mean mask middle: {mask_middle_arr[:, axis].mean():.2f}")
    print(f"Mean volume middle: {volume_middle_arr[:, axis].mean():.2f}")

    print(f"Mean percentage offset from middle: {offsets_percent.mean():.2f}%")
    print(f"Std percentage offset from middle: {offsets_percent.std():.2f}%")
    print(f"Max percentage offset from middle: {offsets_percent.max():.2f}%")

    print(f"Mean offset from middle: {offsets.mean():.2f}")
    print(f"Std offset from middle: {offsets.std():.2f}")
    print(f"Max offset from middle: {offsets.max():.2f}")

    print(f"Percentage over 10%: {(offsets_percent > 10).mean() * 100:.2f}%")
    print(f"Percentage over 5%: {(offsets_percent > 5).mean() * 100:.2f}%")

    print(f"Percentage over 30 voxels away from center: {(offsets > 30).mean() * 100:.2f}%")
    print(f"Percentage over 50 voxels away from center: {(offsets > 50).mean() * 00:.2f}%")