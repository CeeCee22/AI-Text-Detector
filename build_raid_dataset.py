import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from text_processing import clean_text
from passage_processing import extract_passage

#load selected RAID metadata
metadata = pd.read_csv("data/raid_selected_metadata.csv")

#retrieve unique source groups
source_groups = metadata[
    ["Domain", "Source_ID"]
].drop_duplicates()

#split source groups into training and temporary sets
train_groups, temp_groups = train_test_split(
    source_groups,
    test_size=0.4,
    random_state=42,
    stratify=source_groups["Domain"]
)

#split temporary groups into validation and testing sets
val_groups, test_groups = train_test_split(
    temp_groups,
    test_size=0.5,
    random_state=42,
    stratify=temp_groups["Domain"]
)

#display source group distribution
print("\nTraining Source Groups:")
print(train_groups["Domain"].value_counts())

print("\nValidation Source Groups:")
print(val_groups["Domain"].value_counts())

print("\nTesting Source Groups:")
print(test_groups["Domain"].value_counts())

#assign a split label to each source group
train_groups["Split"] = "train"
val_groups["Split"] = "validation"
test_groups["Split"] = "test"

#combine source groups with their assigned splits
group_splits = pd.concat(
    [train_groups, val_groups, test_groups],
    ignore_index=True
)

#assign each writing sample to its source group split
metadata = metadata.merge(
    group_splits,
    on=["Domain", "Source_ID"],
    how="left",
    validate="many_to_one"
)

#display sample distribution by split
print("\nWriting Samples by Split:")
print(pd.crosstab(
    metadata["Split"],
    metadata["Author"]
))

#verify all samples have an assigned split
print("\nUnassigned Samples:",
      metadata["Split"].isna().sum())

#verify source groups do not overlap between splits
group_overlap = metadata.groupby(
    ["Domain", "Source_ID"]
)["Split"].nunique()

print("\nOverlapping Source Groups:",
      (group_overlap > 1).sum())

#save metadata with assigned dataset splits
metadata.to_csv(
    "data/raid_split_metadata.csv",
    index=False
)

print("\nRAID dataset splits saved successfully!")

#load RAID dataset without adversarial attacks
raid = load_dataset(
    "csv",
    data_files="https://dataset.raid-bench.xyz/train_none.csv",
    split="train",
    streaming=True
)

#retrieve selected sample IDs
selected_ids = set(metadata["ID"])

#store selected writing samples
writing_samples = []

#retrieve writing samples matching selected IDs
for sample in raid:
    if sample["id"] not in selected_ids:
        continue

    writing_samples.append({
        "ID": sample["id"],
        "Text": clean_text(sample["generation"] or "")
    })

    #stop once all selected samples are retrieved
    if len(writing_samples) == len(selected_ids):
        break

#convert writing samples into a dataframe
writing_data = pd.DataFrame(writing_samples)

#combine writing samples with metadata
raid_data = metadata.merge(
    writing_data,
    on="ID",
    how="left",
    validate="one_to_one"
)

#verify retrieved writing samples
print("\nRetrieved Writing Samples:", len(writing_data))
print("Missing Writing Samples:", raid_data["Text"].isna().sum())
print("Empty Writing Samples:", (raid_data["Text"] == "").sum())

#store shorter writing passages
short_passages = []

#group writing samples by source
for _, group in raid_data.groupby(["Domain", "Source_ID"]):

    #skip groups that already contain shorter samples
    if (group["Word_Count"] <= 100).any():
        continue

    #store shorter passages for the current group
    group_passages = []

    for _, sample in group.iterrows():
        passage = extract_passage(sample["Text"])

        #skip samples without a suitable passage
        if passage is None:
            continue

        #preserve original sample information
        new_sample = sample.to_dict()
        new_sample["Text"] = passage
        new_sample["Word_Count"] = len(passage.split())
        new_sample["Length_Group"] = (
            "1-50" if new_sample["Word_Count"] == 50 else "51-100"
        )
        new_sample["ID"] = str(sample["ID"]) + "_short"

        group_passages.append(new_sample)

    #only retain complete AI and human pairs
    if len(group_passages) == 2:
        short_passages.extend(group_passages)

#convert shorter passages into a dataframe
short_data = pd.DataFrame(short_passages)

#display shorter passage distribution
print("\nShorter Passages by Domain:")
print(pd.crosstab(
    short_data["Domain"],
    short_data["Author"]
))

print("\nShorter Passages by Split:")
print(pd.crosstab(
    short_data["Split"],
    short_data["Author"]
))

print("\nTotal Shorter Passages:", len(short_data))

#combine original and shorter writing samples
combined_raid = pd.concat(
    [raid_data, short_data],
    ignore_index=True
)

#display combined authorship distribution
print("\nCombined Authorship Distribution:")
print(combined_raid["Author"].value_counts())

#display combined dataset split distribution
print("\nCombined Dataset Splits:")
print(pd.crosstab(
    combined_raid["Split"],
    combined_raid["Author"]
))

#display combined word count distribution
print("\nCombined Word Count Distribution:")
print(pd.crosstab(
    combined_raid["Length_Group"],
    combined_raid["Author"]
))

#check for duplicate writing samples
print("\nDuplicate Writing Samples:",
      combined_raid["Text"].duplicated().sum())

#verify source groups do not overlap between splits
group_overlap = combined_raid.groupby(
    ["Domain", "Source_ID"]
)["Split"].nunique()

print("\nOverlapping Source Groups:",
      (group_overlap > 1).sum())

print("\nTotal Combined Samples:", len(combined_raid))

#create unique group IDs for RAID source groups
combined_raid["Group_ID"] = (
    "raid_" +
    combined_raid["Domain"].astype(str) + "_" +
    combined_raid["Source_ID"].astype(str)
)

#save completed RAID dataset
combined_raid.to_csv(
    "data/raid_dataset.csv",
    index=False
)

print("\nRAID dataset saved successfully!")