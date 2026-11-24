import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import distance
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from src.utils import get_data_all_slices
# import umap

job_id = os.getenv("SLURM_JOB_ID", "dev")
ALL_MUSA = ['myometrial cysts','echogenic','globular','asymmetrical', 'fan shaped','irregular jz','interupted jz']
meta_data_path = "/dcai/projects/cu_0014/analysis/copl/ultrasound_ml/masterthesis_silke/data/meta_data_short.csv"

outdir = Path(f"reports/{job_id}/figures")
outdir.mkdir(parents=True, exist_ok=True)

meta_data_df = pd.read_csv(meta_data_path)

feature_ex_model = "dinov3"
feature_path = f"/dcai/projects/cu_0014/data/copl/ultrasound_ml/preextracted_features/{feature_ex_model}_view1_features_all.npz"
features, labels, patient_ids, image_ids, lengths = get_data_all_slices(feature_path)
df = pd.DataFrame(labels)
df.insert(0, "image_id", image_ids)
df.insert(1, "patient_id", patient_ids)
df = df.merge(meta_data_df, how='left', on='image_id')

print(lengths)
idx_of_longest = np.argmax(lengths)
idx_of_shortest = np.argmin(lengths)

slice_group = 50
similarity = "cosine"

for id in [image_ids[idx_of_longest], image_ids[idx_of_shortest], image_ids[0], image_ids[-1]]:
    vol_feature = features.get(id)
    print(vol_feature.shape)

    dis = distance.cdist(vol_feature, vol_feature, similarity)
    dist_df = pd.DataFrame(dis)
    per_plex = 30
    tsne = TSNE(n_components=2, metric="precomputed", init="random", random_state=42, perplexity=per_plex)
    embedding = tsne.fit_transform(dis)

    plt.figure()
    plt.imshow(dist_df, cmap='hot')
    plt.title(f"Heatmap of {similarity} similarity between slice feature vectors in a volume")
    plt.legend()
    plt.xlabel("Slices")
    plt.ylabel("Slices")
    plt.savefig(f"{outdir}/dist_matrix_{similarity}_{id}.png")
    plt.close()
    
    plt.figure(figsize=(8,5)) 

    for i in range(0, vol_feature.shape[0], slice_group):
        stop = min(i+slice_group, vol_feature.shape[0])
        plt.scatter(embedding[i:stop,0], embedding[i:stop,1], label=f"{i}-{stop}")

    plt.title(f"tsne perplexity={per_plex}, split by every {slice_group} slice")
    plt.legend()
    plt.xlabel("tsne 1")
    plt.ylabel("tsne 2")
    plt.savefig(f"{outdir}/embedding_{similarity}_volume_{id}.png")
    plt.close()


    # fit = umap.UMAP()
    # u = fit.fit_transform(vol_feature)
    # plt.figure() 

    # for i in range(0, vol_feature.shape[0], 50):
    #     stop = min(i+50, vol_feature.shape[0])
    #     plt.scatter(u[i:stop,0], u[i:stop,1], label=f"slice {i}-{stop}")

    # plt.title(f"umap split by every 50 slice")
    # plt.legend()
    # plt.xlabel("umap 1")
    # plt.ylabel("umap 2")
    # plt.savefig(f"{outdir}/embedding_umap_volume_{id}.png")
    # plt.close()



