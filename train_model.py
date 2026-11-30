import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

#load dataset
data = pd.read_csv("data/ai_human_dataset.csv")

#removes unnecessary index column
data = data.drop(columns=["Unnamed: 0"])

print(data.head())

#separate text and author labels
X = data["Text"]
y = data["Author"]

print(y.value_counts())

#splits dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#split training data to create validation set
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

#display number of samples in each set
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

#check for missing values
print("Missing values:")
print(data.isnull().sum())

#check for duplicate text
print("Duplicate text samples:", data["Text"].duplicated().sum())

#convert text into numbers using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)


X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)


#display shape of transformed data
print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

#create and train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("Model training complete!")

#get prediction probabilities for validation data
val_probabilities = model.predict_proba(X_val_tfidf)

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

    print(f"Threshold: {threshold: .0%} | Accuracy: {accuracy:.2%} | Missed AI: {missed_ai} | False AI: {false_ai}")


#use training model to predict testing data
y_pred = model.predict(X_test_tfidf)

#calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy: ", round(accuracy * 100, 2), "%")

#display detailed classification results
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#save trained classifier
joblib.dump(model, "model/ai_detector.pkl")

#save trained TF-IDF vectorizer for Flask app
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")