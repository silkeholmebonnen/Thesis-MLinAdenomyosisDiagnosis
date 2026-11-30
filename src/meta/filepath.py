import os
import pandas as pd


MAPPING_FILE = '/dcai/projects/cu_0014/data/copl/ultrasound_ml/images_with_labels_nov25.csv'
LABEL_COL = ['myometrial cysts','hyperechogenic','echogenic','globular','asymmetrical','fan shaped','irregular jz','interupted jz']
NII_PATH = '/dcai/projects/cu_0014/data/copl/ultrasound_ml/kretz/nifti_kretz_converted2'

def check_wrong_paths(mapping, nii_base_path):
    # Read directory once instead of once per image ID
    filenames = [
        f for f in os.listdir(nii_base_path)
        if f.endswith(".nii.gz")
    ]

    # Replicate original function
    def old_find_path(image_id):
        img_id_str = str(image_id).zfill(6)
        for fname in filenames:
            if img_id_str in fname:
                return fname
        return None

    # Correct exact matching
    def correct_find_path(image_id):
        fname = f"{str(image_id).zfill(8)}_cartesian.nii.gz"
        return fname if fname in filename_set else None

    filename_set = set(filenames)

    results = []

    for image_id in mapping["image_id"].dropna().unique():
        image_id = int(image_id)

        old_path = old_find_path(image_id)
        correct_path = correct_find_path(image_id)

        if old_path != correct_path:
            results.append({
                "image_id": image_id,
                "old_path": old_path,
                "correct_path": correct_path,
                "wrong_match": old_path is not None,
            })

    df = pd.DataFrame(results)

    print(f"Total unique image IDs: {mapping['image_id'].nunique()}")
    print(f"Incorrect paths returned: {df['wrong_match'].sum() if len(df) else 0}")
    print(f"Missing paths due to old function: {((df['old_path'].isna()) & (df['correct_path'].notna())).sum() if len(df) else 0}")
    print(f"Total differing results: {len(df)}")

    return df

mapping = pd.read_csv(MAPPING_FILE).dropna(subset=LABEL_COL)

df_wrong = check_wrong_paths(mapping, NII_PATH)

print(df_wrong.head(20))

df_wrong.to_csv("results/duplicates/wrong_nii_paths.csv", index=False)