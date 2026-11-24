import hashlib
import nibabel as nib
import numpy as np
import pandas as pd
from pathlib import Path

from src.utils.utils import get_data_paths


def hash_volume(path):
    img = nib.load(str(path))

    # Load and decompress the volume once
    vol = np.asarray(img.dataobj, dtype=np.float32)

    h = hashlib.sha256()
    h.update(str(vol.shape).encode())
    h.update(np.ascontiguousarray(vol).tobytes())

    return h.hexdigest()


def find_duplicate_volumes():
    results = []

    for development in [True, False]:
        split = "Development" if development else "Test"

        image_ids, patient_ids, labels, paths = get_data_paths(
            development=development
        )

        print(f"\nHashing {split} set ({len(paths)} scans)...")

        for i, (image_id, patient_id, path) in enumerate(
            zip(image_ids, patient_ids, paths), start=1
        ):
            if i == 1 or i % 10 == 0:
                print(
                    f"{split}: Processing {i}/{len(paths)} scans",
                    flush=True
                )
                
            results.append({
                "split": split,
                "image_id": image_id,
                "patient_id": patient_id,
                "path": str(path),
                "hash": hash_volume(path)
            })

    df = pd.DataFrame(results)

    output_dir = Path("results/duplicate_scans")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summary per split
    for split in ["Development", "Test"]:
        subset = df[df["split"] == split]

        counts = subset.groupby("hash").size()
        duplicate_groups = counts[counts > 1]

        n_total = len(subset)
        n_unique = len(counts)
        n_redundant = n_total - n_unique
        n_in_duplicate_groups = duplicate_groups.sum()

        print(f"\n{'=' * 40}")
        print(f"{split} set")
        print(f"{'=' * 40}")
        print(f"Total scans:             {n_total}")
        print(f"Unique volumes:          {n_unique}")
        print(f"Duplicate groups:        {len(duplicate_groups)}")
        print(f"Redundant scans:         {n_redundant}")
        print(f"Scans in duplicate groups: {n_in_duplicate_groups}")
        print(f"Redundant percentage:    {100 * n_redundant / n_total:.2f}%")

        # Show each duplicate group
        for i, hash_value in enumerate(duplicate_groups.index, 1):
            group = subset[subset["hash"] == hash_value]

            print(f"\nDuplicate group {i} ({len(group)} scans):")
            print(
                group[["image_id", "patient_id"]]
                .to_string(index=False)
            )

        # Save duplicate scans
        duplicates = subset[
            subset.duplicated("hash", keep=False)
        ].sort_values("hash")

        duplicates.to_csv(
            output_dir / f"{split.lower()}_duplicates.csv",
            index=False
        )

    # Check duplicates across train/test split
    dev_hashes = set(df[df["split"] == "Development"]["hash"])
    test_hashes = set(df[df["split"] == "Test"]["hash"])

    shared_hashes = dev_hashes & test_hashes

    print(f"\n{'=' * 40}")
    print("Cross-split duplicates")
    print(f"{'=' * 40}")
    print(f"Identical volumes in both splits: {len(shared_hashes)}")

    if shared_hashes:
        cross_duplicates = df[
            df["hash"].isin(shared_hashes)
        ].sort_values("hash")

        print(
            cross_duplicates[
                ["split", "image_id", "patient_id"]
            ].to_string(index=False)
        )

        cross_duplicates.to_csv(
            output_dir / "cross_split_duplicates.csv",
            index=False
        )

    df.to_csv(output_dir / "all_volume_hashes.csv", index=False)

    return df


df = find_duplicate_volumes()