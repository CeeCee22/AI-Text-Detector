from flask import Flask, render_template, request
from text_processing import clean_text
import joblib
import numpy as np
from text_features import extract_features
from scipy.sparse import hstack
from docx import Document

app = Flask(__name__)

#limit submission size to 5 MB
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

#load trained model, TF-IDF vectorizer, and scaler
model = joblib.load("model/v5_local/ai_detector.pkl")
vectorizer = joblib.load("model/v5_local/tfidf_vectorizer.pkl")
scaler = joblib.load("model/v5_local/feature_scaler.pkl")

#extract text from an uploaded document
def extract_document_text(file):

    filename = file.filename.lower()

    #extract text from a plain text document
    if filename.endswith(".txt"):
        return file.read().decode("utf-8-sig")

    #extract text from a Word document
    elif filename.endswith(".docx"):
        document = Document(file.stream)

        #combine text from all paragraphs
        return "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    else:
        raise ValueError("Unsupported file type.")

#handle submissions that exceed the size limit
@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        error="Submission is too large. Maximum size is 5 MB."
    ), 413


@app.route("/")
def home():
    return render_template("index.html")

#analyze submitted text
@app.route("/results", methods=["POST"])
def results():

    #retrieve submitted text and uploaded document
    text = request.form.get("text", "")
    file = request.files.get("document")

    #check if both text and a document were submitted
    if text.strip() and file and file.filename:
        return render_template(
            "index.html",
            error="Please enter text or upload a document, not both."
        )

    #extract text from uploaded document
    if file and file.filename:
        try:
            text = extract_document_text(file)
        except Exception:
            return render_template(
                "index.html",
                error="Unable to read document. Please upload a valid .txt or .docx file."
            )


    text = clean_text(text)

    #check for empty text
    if not text:
        return render_template(
            "index.html",
            error="Please enter text or upload a document containing text."
        )

    #convert text to TF-IDF
    text_tfidf = vectorizer.transform([text])

    text_features = np.array([extract_features(text)])

    #standardize numerical features
    text_features = scaler.transform(text_features)

    #combine TF-IDF and numerical features
    text_combined = hstack([text_tfidf, text_features])

    prediction = model.predict(text_combined)[0]
    probabilities = model.predict_proba(text_combined)[0]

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
    app.run(debug=False)