import pandas as pd
from src.utils import get_data_paths

MUSA_FEATURES = [
    "asymmetrical",
    "echogenic",
    "globular",
    "fan shaped",
    "hyperechogenic",
    "irregular jz",
    "interupted jz",
    "myometrial cysts",
]

def load_labels(development):
    image_ids, patient_ids, labels, _ = get_data_paths(
        development=development
    )

    return labels[MUSA_FEATURES].reset_index(drop=True)


dev = load_labels(development=True)
test = load_labels(development=False)
overall = pd.concat([dev, test], ignore_index=True)

# Calculate prevalence (% positive)
prevalence = pd.DataFrame({
    "Overall (%)": overall.mean() * 100,
    "Development (%)": dev.mean() * 100,
    "Test (%)": test.mean() * 100
})

print("\nMUSA feature prevalence:")
print(prevalence.round(1).to_string())