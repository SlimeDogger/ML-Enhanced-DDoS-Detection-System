import pandas as pd


files = [
    r"C:\Users\Tiger\OneDrive\Desktop\CICIDS2019Set\DrDoS_DNS_data_1_per.csv",
    r"C:\Users\Tiger\OneDrive\Desktop\CICIDS2019Set\DrDoS_NTP_data_data_5_per.csv",
    r"C:\Users\Tiger\OneDrive\Desktop\CICIDS2019Set\DrDoS_UDP_data_2_per.csv"
]


LABEL_COLUMN = " Label"

TARGET_CLASSES = ["BENIGN", "DNS", "NTP", "UDP"]

TARGET_PER_CLASS = 20_000

class_data = {label: [] for label in TARGET_CLASSES}

#Read and separate by class
for file in files:
    print(f"Processing {file}...")
    for chunk in pd.read_csv(file, chunksize=100_000, low_memory=False):
        # Normalize label strings
        chunk[LABEL_COLUMN] = chunk[LABEL_COLUMN].str.upper().str.strip()
        for label in TARGET_CLASSES:
            rows = chunk[chunk[LABEL_COLUMN].str.contains(label)]
            if not rows.empty:
                class_data[label].append(rows)

# Combine all chunks for each class
for label in TARGET_CLASSES:
    if class_data[label]:
        class_data[label] = pd.concat(class_data[label], ignore_index=True)
    else:
        class_data[label] = pd.DataFrame()

balanced_samples = []
for label in TARGET_CLASSES:
    df = class_data[label]
    sample_size = min(TARGET_PER_CLASS, len(df))
    print(f"{label}: {len(df)} available, sampling {sample_size} rows")
    balanced_samples.append(df.sample(n=sample_size, random_state=42))

#Combine all classes into final dataset
final_df = pd.concat(balanced_samples, ignore_index=True)

#Shuffle dataset
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

final_df.to_csv("cicddos_sample_1M_copy.csv", index=False)
