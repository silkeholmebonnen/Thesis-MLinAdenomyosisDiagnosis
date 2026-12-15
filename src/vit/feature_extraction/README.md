`extract_features_all.py` is the file used in the thesis to extract features with the vision transformer models. It has been updated to run on the demo data in `data/volumes/`.

## 2.5D scripts (not updated for the demo data)

`extract_features_25d.py` and `extract_features_25d_axis.py` were used during model development to test 2.5D approaches. Instead of putting one slice into all three colour channels, they fill the channels with three slices:

- `extract_features_25d.py`: three neighbouring slices along one axis (`i-1`, `i`, `i+1`).
- `extract_features_25d_axis.py`: one slice from each of the three axes, zero-padded to a common square size.

These scripts are kept as they were run on the cluster and have not been changed to work with the demo data. They will not run as they are:

- the data, output and weight paths point to the cluster (`/dcai/...`), and HuggingFace is forced into offline mode with a cluster cache folder,
- they import `mmpretrain` and `mmdet` for UltraSam (see below), so they fail at import without those packages,
- they call `.cuda()` directly, so they need an NVIDIA GPU.

## UltraSam not included

In the thesis, features were also extracted with [UltraSam](https://github.com/CAMMA-public/UltraSam). It has been removed from this version of `extract_features_all.py`. UltraSam is an OpenMMLab model, so running it needs `mmpretrain`, `mmdet`, `mmcv` and `mmengine`. These pin old versions of PyTorch and require `mmcv` to be compiled from source, so they do not install on a current macOS/PyTorch setup. The weights could in principle be ported to timm's SAM ViT (`samvit_base_patch16`), but that needs custom key remapping and SAM-specific preprocessing (resize and pad to 1024×1024), so it was left out. The remaining models (`dinov3`, `usf-mae`, `swin`) run with `timm` alone.
