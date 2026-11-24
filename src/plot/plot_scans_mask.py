import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

filepath_to_mask = "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/ultrasound_ml/ml/nnUnet/inference_output/septum/uterus_0001.nii.gz"
# filepath_to_scan = "/dcai/projects/cu_0014/data/copl/ultrasound_ml/kretz/nifti_kretz_converted2/00010356_cartesian.nii.gz"
filepath_to_scan = "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/ultrasound_ml/ml/nnUnet/input_images_fibroma/uterus_0001_0000.nii.gz"

scan = "0001"

for mask in ["mask", "scan"]:
    if mask == "mask":
        filepath = filepath_to_mask
    else: 
        filepath = filepath_to_scan
    
    vol = nib.load(filepath).get_fdata().astype(np.float32)

    print(vol.shape)

    D = vol.shape[1]
    start_idx = (D - 200) // 2
    end_idx = start_idx + 200
    outdir = Path(f"plots/mask2/{scan}/view1")
    outdir.mkdir(parents=True, exist_ok=True)
    for i in range(start_idx, end_idx, 2):  

        slice = plt.imshow(vol[:,i,:])
        plt.savefig(f"{outdir}/slice{i}_{mask}.png")

    # for j in range(1,2):
    #     D = vol.shape[j]
    #     start_idx = (D - 200) // 2
    #     end_idx = start_idx + 200
    #     outdir = Path(f"plots/{scan}/view{j}_fine")
    #     outdir.mkdir(parents=True, exist_ok=True)
    #     for i in range(start_idx, end_idx): 
    #         if j == 0:
    #             slice = plt.imshow(vol[i,:,:])
    #         elif j == 1:
    #             slice = plt.imshow(vol[:,i,:])
    #         else:
    #             slice = plt.imshow(vol[:,:,i])
    #         plt.savefig(f"{outdir}/slice{i}.png")