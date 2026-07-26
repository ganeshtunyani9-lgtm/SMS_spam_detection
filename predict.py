import nltk
import joblib

from utils import preprocess_text

nltk.download("stopwords")

# Load model
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf.pkl")

while True:

    message = input("\nEnter SMS (type exit to quit): ")

    if message.lower() == "exit":
        break

    processed = preprocess_text(message)

    vector = tfidf.transform([processed])

    prediction = model.predict(vector)

    print("Prediction:", prediction[0])