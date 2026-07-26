import pandas as pd
import nltk
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

from utils import preprocess_text

nltk.download("stopwords")

# Load dataset
df = pd.read_csv(
    "Collection",
    sep="\t",
    names=["label", "message"]
)

# Preprocess
df["processed_message"] = df["message"].apply(preprocess_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["processed_message"])
y = df["label"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = SVC(kernel="linear")

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save Model
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "tfidf.pkl")

print("\nModel Saved Successfully!")