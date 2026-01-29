from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    email_text = ""

    if request.method == "POST":
        email_text = request.form["email"]
        cleaned = clean_text(email_text)
        vectorized = vectorizer.transform([cleaned])
        result = model.predict(vectorized)[0]

        prediction = "🚨 This is a Spam Email" if result == 1 else "✅ This is a Safe Email"

    return render_template("index.html", prediction=prediction, email=email_text)

if __name__ == "__main__":
    app.run(debug=True)
