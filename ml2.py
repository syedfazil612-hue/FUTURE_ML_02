# ==========================================
# 📌 TASK 2: Support Ticket Classification
# ==========================================

import pandas as pd
import re
import nltk
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords (only first time)
nltk.download('stopwords')
from nltk.corpus import stopwords

# ==============================
# 📌 Step 1: Sample Dataset
# ==============================

data = {
    "text": [
        "Payment failed but money deducted",
        "Unable to login to my account",
        "App is crashing frequently",
        "Need refund for my order",
        "Password reset not working",
        "How to change my email?",
        "Technical issue in app loading",
        "Billing issue in last invoice",
        "Account suspended without reason",
        "App is very slow"
    ],
    "category": [
        "Billing",
        "Account",
        "Technical",
        "Billing",
        "Account",
        "Account",
        "Technical",
        "Billing",
        "Account",
        "Technical"
    ]
}

df = pd.DataFrame(data)

print("\n📊 Dataset:\n", df)

# ==============================
# 📌 Step 2: Text Cleaning
# ==============================

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ==============================
# 📌 Step 3: Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"], test_size=0.2, random_state=42
)

# ==============================
# 📌 Step 4: TF-IDF Vectorization
# ==============================

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==============================
# 📌 Step 5: Model Training
# ==============================

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ==============================
# 📌 Step 6: Prediction
# ==============================

y_pred = model.predict(X_test_vec)

print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# ==============================
# 📌 Step 7: Test Custom Input
# ==============================

def predict_ticket(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    return prediction

# Test
test_ticket = "My payment is not processed"
print("\n🎯 Test Ticket:", test_ticket)
print("👉 Predicted Category:", predict_ticket(test_ticket))