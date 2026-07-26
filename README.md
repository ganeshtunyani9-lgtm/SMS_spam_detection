# SMS Spam Detection using Machine Learning

This project is a simple SMS Spam Detection system built using **Python**, **Natural Language Processing (NLP)**, and **Machine Learning**. The model classifies incoming SMS messages as either **Spam** or **Ham (Not Spam)**.

The text data is first preprocessed by converting it to lowercase, removing special characters, removing stopwords, and applying stemming. The processed text is then transformed into numerical features using **TF-IDF Vectorization**. Finally, a **Support Vector Machine (SVM)** classifier is trained to predict whether a message is spam or not.

The trained model and TF-IDF vectorizer are saved using **Joblib**, allowing new SMS messages to be classified without retraining the model.

### Technologies Used
- Python
- Pandas
- Scikit-learn
- NLTK
- Joblib

### Features
- Text preprocessing using NLP
- TF-IDF feature extraction
- Spam/Ham classification using SVM
- Model evaluation with accuracy and classification metrics
- Predict new SMS messages using the saved model
