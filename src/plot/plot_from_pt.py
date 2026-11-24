import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch

filepath_to_scans = "/dcai/projects/cu_0014/data/copl/ultrasound_ml/kretz/vit_slices_64/"
scans = ["00000561_cartesian.nii.gz","00797675_cartesian.nii.gz","00592842_cartesian.nii.gz", "00176917_cartesian_s64.pt","00602847_cartesian_s64.pt","00788596_cartesian_s64.pt"]

for scan in scans:
    filepath = filepath_to_scans + scan

    vol = torch.load(filepath)
    vol = vol.numpy()
    vol = vol[:,0,:,:]
    print(vol.shape)

    for j in range(0,3):
        D = vol.shape[j]
        outdir = Path(f"plots/{scan}/view{j}")
        outdir.mkdir(parents=True, exist_ok=True)
        for i in range(0,D,20): 
            if j == 0:
                slice = plt.imshow(vol[i,:,:])
            elif j == 1:
                slice = plt.imshow(vol[:,i,:])
            else:
                slice = plt.imshow(vol[:,:,i])
            plt.savefig(f"{outdir}/slice{i}.png")