import joblib
import re

# Load trained model and vectorizer
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

def predict_email(email_text):
    email_text = clean_text(email_text)
    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)[0]

    return "🚨 Spam Email" if prediction == 1 else "✅ Not Spam (Ham)"

# Interactive testing
print("\nSpam Detection System Ready! 🚀")
print("Type your email text below (type 'exit' to stop):\n")

while True:
    msg = input("Email: ")
    if msg.lower() == "exit":
        print("Exiting...")
        break
    print("Prediction:", predict_email(msg), "\n")
