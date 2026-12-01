from flask import Flask, render_template, request
from text_processing import clean_text
import joblib

app = Flask(__name__)

#load trained model and TF-IDF vectorizer
model = joblib.load("model/ai_detector.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

#display home page
@app.route("/")
def home():
    return render_template("index.html")

#analyze submitted text
@app.route("/results", methods=["POST"])
def results():

    # Retrieve and clean user-submitted text
    text = request.form.get("text", "")
    text = clean_text(text)

    if not text:
        return render_template(
            "index.html",
            error="Please enter text to analyze."
        )

    #convert text to TF-IDF
    text_tfidf = vectorizer.transform([text])

    prediction = model.predict(text_tfidf)[0]

    probabilities = model.predict_proba(text_tfidf)[0]

    #find probability for each category
    ai_index = list(model.classes_).index("AI")
    human_index = list(model.classes_).index("Human")

    ai_score = round(probabilities[ai_index] * 100, 1)
    human_score = round(probabilities[human_index] * 100, 1)

    #send prediction to result page
    return render_template(
        "results.html",
        prediction=prediction,
        ai_score=ai_score,
        human_score=human_score
        )

if __name__ == "__main__":
    app.run(debug=True)