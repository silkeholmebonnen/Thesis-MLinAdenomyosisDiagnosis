from itertools import combinations
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd


filepath_to_scans = "/dcai/projects/cu_0014/data/copl/ultrasound_ml/kretz/nifti_kretz_converted2/"
scans = ["00003955_cartesian.nii.gz", "00382961_cartesian.nii.gz", "00234511_cartesian.nii.gz", "00855505_cartesian.nii.gz", "00761968_cartesian.nii.gz", "00613517_cartesian.nii.gz"]

# for scan in scans:
#     filepath = filepath_to_scans + scan

#     vol = nib.load(filepath).get_fdata().astype(np.float32)

#     print(vol.shape)

#     for j in range(0,3):
#         D = vol.shape[j]
#         outdir = Path(f"plots/{scan}/view{j}")
#         outdir.mkdir(parents=True, exist_ok=True)
#         for i in range(0,D,100): 
#             if j == 0:
#                 slice = plt.imshow(vol[i,:,:])
#             elif j == 1:
#                 slice = plt.imshow(vol[:,i,:])
#             else:
#                 slice = plt.imshow(vol[:,:,i])
#             plt.savefig(f"{outdir}/slice{i}.png")



# Load all scans
volumes = {
    scan: nib.load(filepath_to_scans + scan).get_fdata(dtype=np.float32)
    for scan in scans
}

results = []

for scan1, scan2 in combinations(scans, 2):
    vol1 = volumes[scan1]
    vol2 = volumes[scan2]

    if vol1.shape != vol2.shape:
        print(f"Different shapes: {scan1} vs {scan2}")
        continue

    diff = np.abs(vol1 - vol2)

    results.append({
        "Scan 1": scan1[:8],
        "Scan 2": scan2[:8],
        "Identical": np.array_equal(vol1, vol2),
        "Identical voxels (%)": 100 * np.mean(vol1 == vol2),
        "MAE": np.mean(diff),
        "MSE": np.mean(diff ** 2),
        "Max difference": np.max(diff)
    })

df = pd.DataFrame(results)

print(df.to_string(index=False))