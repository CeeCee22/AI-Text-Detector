import pandas as pd
from datasets import load_dataset
from text_processing import clean_text

#load RAID dataset 
raid = load_dataset(
    "csv",
    data_files="https://dataset.raid-bench.xyz/train_none.csv",
    split="train",
    streaming=True
)

#select desired writing domains
selected_domains = ["abstracts", "reddit", "reviews", "books"]


records = []

#inspect selected writing domains
for sample in raid:
    if sample["domain"] not in selected_domains:
        continue

    if not sample["source_id"]:
        continue

    author = "Human" if sample["model"] == "human" else "AI"

    text = clean_text(sample["generation"] or "")

    #skip empty writing samples
    if not text:
        continue

    records.append({
        "ID": sample["id"],
        "Source_ID": sample["source_id"],
        "Domain": sample["domain"],
        "Author": author,
        "Model": sample["model"],
        "Word_Count": len(text.split())
    })

#convert records into a dataframe
data = pd.DataFrame(records)

#group samples by word count
data["Length_Group"] = pd.cut(
    data["Word_Count"],
    bins=[0, 50, 100, 200, 300, 500, float("inf")],
    labels=["1-50", "51-100", "101-200",
            "201-300", "301-500", "501+"]
)

#count samples by source, length, and author
group_counts = data.groupby(
    ["Domain", "Source_ID", "Length_Group", "Author"],
    observed=True
).size().unstack(fill_value=0)

#identify groups with matching word count categories
matched_groups = group_counts[
    (group_counts["Human"] > 0) &
    (group_counts["AI"] > 0)
]

#display compatible source groups
print("\nMatched Source Groups by Domain and Length:")
print(matched_groups.groupby(
    level=["Domain", "Length_Group"],
    observed=True
).size())

#display unique compatible source groups
print("\nTotal Matched Source Groups:")
print(
    matched_groups.reset_index()
    .drop_duplicates(subset=["Domain", "Source_ID"])
    .groupby("Domain").size()
)

#establish sampling targets for each domain
domain_targets = {
    "abstracts": 1300,
    "reddit": 800,
    "reviews": 500,
    "books": 1300
}

#prepare unique matched source groups
eligible_groups = matched_groups.reset_index()
eligible_groups = eligible_groups.drop_duplicates(
    subset=["Domain", "Source_ID"]
)

#store selected source groups
selected_groups = []

#randomly select source groups from each domain
for domain, target in domain_targets.items():
    domain_groups = eligible_groups[
        eligible_groups["Domain"] == domain
    ]

    selected_groups.append(
        domain_groups.sample(
            n=min(target, len(domain_groups)),
            random_state=42
        )
    )

#combine selected source groups
selected_groups = pd.concat(
    selected_groups, ignore_index=True
)

#display selected group distribution
print("\nSelected Source Groups:")
print(selected_groups["Domain"].value_counts())

print("\nTotal Selected Groups:", len(selected_groups))

#retrieve samples from selected source groups
eligible_samples = data.merge(
    selected_groups[["Domain", "Source_ID", "Length_Group"]],
    on=["Domain", "Source_ID", "Length_Group"],
    how="inner"
)

#randomly select one sample per author in each group
selected_samples = (
    eligible_samples.groupby(
        ["Domain", "Source_ID", "Author"],
        observed=True
    ).sample(n=1, random_state=42)
)

#display selected sample distribution
print("\nSelected Writing Samples:")
print(pd.crosstab(
    selected_samples["Domain"],
    selected_samples["Author"]
))

#display AI model distribution
print("\nSelected AI Models:")
print(
    selected_samples[
        selected_samples["Author"] == "AI"
    ]["Model"].value_counts()
)

print("\nTotal Selected Samples:", len(selected_samples))

#display selected word count distribution by domain
for domain in selected_domains:
    domain_data = selected_samples[
        selected_samples["Domain"] == domain
    ]

    print(f"\n{domain.upper()} Selected Word Count Distribution:")
    print(pd.crosstab(
        domain_data["Length_Group"],
        domain_data["Author"]
    ))

#verify selected samples are unique
print("\nDuplicate Sample IDs:",
      selected_samples["ID"].duplicated().sum())

#verify each source group contains two samples
print("\nSamples Per Source Group:")
print(
    selected_samples.groupby(
        ["Domain", "Source_ID"]
    ).size().value_counts()
)

#save selected sample metadata
selected_samples.to_csv(
    "data/raid_selected_metadata.csv",
    index=False
)

print("\nSelected RAID metadata saved successfully!")