import pandas as pd
import joblib
import numpy as np
import os
from text_features import extract_features
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
from text_processing import clean_text
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report



#load datasets
data = pd.read_csv("data/ai_human_dataset.csv")
daigt_data = pd.read_csv("data/daigt_v2_dataset.csv")
hc3_data = pd.read_json("data/hc3_reddit_dataset.jsonl", lines=True)
raid_data = pd.read_csv("data/raid_dataset.csv")

#display RAID dataset information
print("\nRAID Dataset:")
print("Total Samples:", len(raid_data))
print(raid_data["Author"].value_counts())

print("\nRAID Dataset Splits:")
print(pd.crosstab(
    raid_data["Split"],
    raid_data["Author"]
))

#create a unique group ID for each question
hc3_data["Group_ID"] = "hc3_" + hc3_data.index.astype(str)

#extract individual human-written answers
hc3_human = hc3_data[["Group_ID", "human_answers"]].explode(
    "human_answers"
)

hc3_human = hc3_human.rename(columns={"human_answers": "Text"})
hc3_human["Author"] = "Human"

# Extract individual AI-generated answers
hc3_ai = hc3_data[["Group_ID", "chatgpt_answers"]].explode(
    "chatgpt_answers"
)

hc3_ai = hc3_ai.rename(columns={"chatgpt_answers": "Text"})
hc3_ai["Author"] = "AI"

#combine human and AI answers
hc3_data = pd.concat([hc3_human, hc3_ai], ignore_index=True)

#remove missing values 
hc3_data = hc3_data.dropna(subset=["Text"])

#clean text in HC3 dataset
hc3_data["Text"] = hc3_data["Text"].apply(clean_text)


#remove empty and duplicate text
hc3_data = hc3_data[hc3_data["Text"] != ""]
hc3_data = hc3_data.drop_duplicates(subset=["Text"])

#display dataset information
print("HC3 total samples:", len(hc3_data))
print(hc3_data["Author"].value_counts())

#calculate word counts for HC3 samples
hc3_data["Word_Count"] = hc3_data["Text"].apply(
    lambda text: len(text.split())
)

#display word count statistics
print("\nHC3 Word Count Statistics:")
print(hc3_data.groupby("Author")["Word_Count"].describe())

#group HC3 samples by word count
hc3_data["Length_Group"] = pd.cut(
    hc3_data["Word_Count"],
    bins=[0, 50, 100, 200, 300, 500, float("inf")],
    labels=[
        "1-50",
        "51-100",
        "101-200",
        "201-300",
        "301-500",
        "501+"
    ]
)

#display word count distribution
print("\nHC3 Word Count Distribution:")
print(pd.crosstab(hc3_data["Length_Group"], hc3_data["Author"]))


#select sources for the educational training 
allowed_sources = [
    "persuade_corpus",
    "chat_gpt_moth",
    "kingki19_palm",
    "falcon_180b_v1",
    "radek_500",
    "radekgpt4"
]

#filter dataset to include only selected sources
daigt_data = daigt_data[
    daigt_data["source"].isin(allowed_sources)
]


#removes unnecessary index column for dataset 1
data = data.drop(columns=["Unnamed: 0"])

#clean text in original dataset
data["Text"] = data["Text"].apply(clean_text)

#assign unique group ID to each original sample
data["Group_ID"] = "original_" + data.index.astype(str)


#keeps only necessary columns for training
daigt_data = daigt_data[["text", "label"]]

daigt_data = daigt_data.rename(columns={
    "text": "Text",
    "label": "Author"
})

#converts numerical label to AI and Human
daigt_data["Author"] = daigt_data["Author"].map({
    0: "Human",
    1: "AI"
})

#remove missing values
daigt_data = daigt_data.dropna()


daigt_data["Text"] = daigt_data["Text"].apply(clean_text)

#remove empty and duplicate text
daigt_data = daigt_data[daigt_data["Text"] != ""]
daigt_data = daigt_data.drop_duplicates(subset=["Text"])

#randomly selects 5000 human-written samples
daigt_human = daigt_data[daigt_data["Author"] == "Human"].sample(
    n=5000, random_state=42
)

#randomly selects 5000 AI-generated samples
daigt_ai = daigt_data[daigt_data["Author"] == "AI"].sample(
    n=5000, random_state=42
)

#combine selected samples
daigt_data = pd.concat([daigt_human, daigt_ai], ignore_index=True)

#assign unique group ID to each DAIGT samples
daigt_data["Group_ID"] = "daigt_" + daigt_data.index.astype(str)

# Combine all three datasets
data = pd.concat([
    data[["Text", "Author", "Group_ID"]],
    daigt_data[["Text", "Author", "Group_ID"]],
    hc3_data[["Text", "Author", "Group_ID"]]
], ignore_index=True)

#remove missing values, empty, and duplicate text
data = data.dropna()
data = data[data["Text"] != ""]
data = data.drop_duplicates(subset=["Text"])

#check for duplicate writing between RAID and existing datasets
raid_duplicates = raid_data[
    raid_data["Text"].isin(data["Text"])
]

#display cross-dataset duplicate information
print("\nRAID Cross-Dataset Duplicates:")
print("Duplicate Samples:", len(raid_duplicates))

print("Affected Source Groups:",
      raid_duplicates["Group_ID"].nunique())

print("\nDuplicates by Domain:")
print(raid_duplicates["Domain"].value_counts())

#identify source groups containing duplicate writing
duplicate_groups = raid_duplicates["Group_ID"].unique()

#remove affected RAID source groups
raid_data = raid_data[
    ~raid_data["Group_ID"].isin(duplicate_groups)
].copy()

#display remaining RAID samples
print("\nRemaining RAID Samples:", len(raid_data))

print("\nRemaining RAID Authorship Distribution:")
print(raid_data["Author"].value_counts())

print("\nRemaining RAID Dataset Splits:")
print(pd.crosstab(
    raid_data["Split"],
    raid_data["Author"]
))

#shuffle combined dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

#display combined dataset info
print("Total samples:", len(data))
print(data["Author"].value_counts())

#calculate the word count for each text sample
data["Word_Count"] = data["Text"].apply(
    lambda text: len(text.split())
)

#display word count statistics for each classification
print("\nWord Count Statistics:")
print(data.groupby("Author")["Word_Count"].describe())

#group text samples by word count
data["Length_Group"] = pd.cut(
    data["Word_Count"],
    bins=[0, 50, 100, 200, 300, 500, float("inf")],
    labels=[
        "1-50",
        "51-100",
        "101-200",
        "201-300",
        "301-500",
        "501+"
    ]
)

#display sample counts for each length group
print("\nWord Count Distribution:")
print(pd.crosstab(data["Length_Group"], data["Author"]))

#check for missing values
print("Missing values:")
print(data.isnull().sum())

#check for duplicate text
print("Duplicate text samples:", data["Text"].duplicated().sum())

#split data into training and testing groups
splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

train_index, test_index = next(
    splitter.split(data, groups=data["Group_ID"])
)

train_data = data.iloc[train_index]
test_data = data.iloc[test_index]

#split training data to create a validation set
splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=42
)

train_index, val_index = next(
    splitter.split(train_data, groups=train_data["Group_ID"])
)

val_data = train_data.iloc[val_index]
train_data = train_data.iloc[train_index]

#separate RAID samples using assigned dataset splits
raid_train = raid_data[raid_data["Split"] == "train"]
raid_val = raid_data[raid_data["Split"] == "validation"]
raid_test = raid_data[raid_data["Split"] == "test"]

#select necessary columns for training
columns = ["Text", "Author", "Group_ID",
           "Word_Count", "Length_Group", "Domain"]

#combine existing training data with RAID training data
train_data = pd.concat(
    [train_data, raid_train[columns]],
    ignore_index=True
)

#combine existing validation data with RAID validation data
val_data = pd.concat(
    [val_data, raid_val[columns]],
    ignore_index=True
)

#combine existing testing data with RAID testing data
test_data = pd.concat(
    [test_data, raid_test[columns]],
    ignore_index=True
)

#display updated dataset sizes
print("\nDataset Sizes Before Training Balance:")
print("Training Samples:", len(train_data))
print("Validation Samples:", len(val_data))
print("Testing Samples:", len(test_data))

#temporarily separate RAID from training data
raid_training = train_data[
    train_data["Group_ID"].str.startswith("raid_")
].copy()

train_data = train_data[
    ~train_data["Group_ID"].str.startswith("raid_")
].copy()

#store balanced training samples
balanced_samples = []

#balance AI and Human samples within each word count group
for length_group, group in train_data.groupby(
    "Length_Group", observed=True
):
    ai_samples = group[group["Author"] == "AI"]
    human_samples = group[group["Author"] == "Human"]

    # Determine the smaller sample count
    sample_count = min(len(ai_samples), len(human_samples))

    # Select an equal number of samples
    balanced_samples.append(
        ai_samples.sample(n=sample_count, random_state=42)
    )

    balanced_samples.append(
        human_samples.sample(n=sample_count, random_state=42)
    )

#combine balanced training samples
train_data = pd.concat(
    balanced_samples,
    ignore_index=True
)

#add RAID training samples back into training data
train_data = pd.concat(
    [train_data, raid_training],
    ignore_index=True
)

#shuffle final training data
train_data = train_data.sample(
    frac=1, random_state=42
).reset_index(drop=True)

#display balanced training distribution
print("\nBalanced Training Distribution:")
print(pd.crosstab(train_data["Length_Group"], train_data["Author"]))

#separate training text and classification labels
X_train = train_data["Text"]
y_train = train_data["Author"]

#separate validation text and classification labels
X_val = val_data["Text"]
y_val = val_data["Author"]

#separate testing text and classification labels
X_test = test_data["Text"]
y_test = test_data["Author"]

#display number of samples in each set
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

#verify that groups don't overlap between datasets
assert not set(train_data["Group_ID"]) & set(test_data["Group_ID"])
assert not set(train_data["Group_ID"]) & set(val_data["Group_ID"])
assert not set(val_data["Group_ID"]) & set(test_data["Group_ID"])

print("No overlapping groups found!")

#verify that identical writing doesn't overlap between datasets
assert not set(train_data["Text"]) & set(test_data["Text"])
assert not set(train_data["Text"]) & set(val_data["Text"])
assert not set(val_data["Text"]) & set(test_data["Text"])

print("No overlapping writing samples found!")

#verify that all datasets contain valid authorship labels
for dataset in [train_data, val_data, test_data]:
    assert dataset["Author"].isin(["AI", "Human"]).all()

print("All authorship labels are valid!")

#verify that training data is balanced by authorship
assert (
    len(train_data[train_data["Author"] == "AI"]) ==
    len(train_data[train_data["Author"] == "Human"])
)

print("Training authorship is balanced!")


#convert text into numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)


X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

#extract additional features from training data
X_train_features = np.array([
    extract_features(text) for text in X_train
])

#extract additional features from validation data
X_val_features = np.array([
    extract_features(text) for text in X_val
])

#extract additional features from testing data
X_test_features = np.array([
    extract_features(text) for text in X_test
])

#standardize additional numerical features
scaler = StandardScaler()

X_train_features = scaler.fit_transform(X_train_features)
X_val_features = scaler.transform(X_val_features)
X_test_features = scaler.transform(X_test_features)

#combine TF-IDF and additional numerical features
X_train_combined = hstack([X_train_tfidf, X_train_features])
X_val_combined = hstack([X_val_tfidf, X_val_features])
X_test_combined = hstack([X_test_tfidf, X_test_features])


#display shape of combined features
print("Training combined shape:", X_train_combined.shape)
print("Validation combined shape:", X_val_combined.shape)
print("Testing combined shape:", X_test_combined.shape)

#create and train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_combined, y_train)

print("Model training complete!")

#get prediction probabilities for validation data
val_probabilities = model.predict_proba(X_val_combined)

ai_index = list(model.classes_).index("AI")

#compare different classification thresholds
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    predictions = [
        "AI" if probability[ai_index] >= threshold else "Human"
        for probability in val_probabilities
    ]

    accuracy = accuracy_score(y_val, predictions)

    missed_ai = sum(
        actual == "AI" and predicted == "Human"
        for actual, predicted in zip(y_val, predictions)
    )
    false_ai = sum(
        actual == "Human" and predicted == "AI"
        for actual, predicted in zip(y_val, predictions)
    )

    print(f"Threshold: {threshold:.0%} | Accuracy: {accuracy:.2%} | Missed AI: {missed_ai} | False AI: {false_ai}")


#use training model to predict testing data
y_pred = model.predict(X_test_combined)

#calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy: ", round(accuracy * 100, 2), "%")

#display detailed classification results
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#identify RAID and existing testing samples
raid_mask = test_data["Group_ID"].str.startswith("raid_")
existing_mask = ~raid_mask

#evaluate performance on existing datasets
existing_accuracy = accuracy_score(
    y_test[existing_mask],
    y_pred[existing_mask]
)

print("\nExisting Dataset Accuracy:",
      round(existing_accuracy * 100, 2), "%")

print("\nExisting Dataset Classification Report:")
print(classification_report(
    y_test[existing_mask],
    y_pred[existing_mask]
))

#evaluate performance on RAID dataset
raid_accuracy = accuracy_score(
    y_test[raid_mask],
    y_pred[raid_mask]
)

print("\nRAID Dataset Accuracy:",
      round(raid_accuracy * 100, 2), "%")

print("\nRAID Dataset Classification Report:")
print(classification_report(
    y_test[raid_mask],
    y_pred[raid_mask]
))

#evaluate performance by RAID writing domain
for domain in ["abstracts", "books", "reddit", "reviews"]:

    #identify testing samples from the current domain
    domain_mask = raid_mask & (test_data["Domain"] == domain)

    #skip domains without testing samples
    if not domain_mask.any():
        continue

    #calculate domain accuracy
    domain_accuracy = accuracy_score(
        y_test[domain_mask],
        y_pred[domain_mask]
    )

    #display domain evaluation results
    print(f"\n{domain.upper()} Accuracy:",
          round(domain_accuracy * 100, 2), "%")

    print(classification_report(
        y_test[domain_mask],
        y_pred[domain_mask]
    ))

#create Version 5 model folder if it doesn't exist
os.makedirs("model/v5_local", exist_ok=True)

#save trained classifier
joblib.dump(model, "model/v5_local/ai_detector.pkl")

#save Version 5 TF-IDF vectorizer
joblib.dump(vectorizer, "model/v5_local/tfidf_vectorizer.pkl")

#save Version 5 feature scaler
joblib.dump(scaler, "model/v5_local/feature_scaler.pkl")

print("Version 5 model, vectorizer, and scaler saved successfully!")