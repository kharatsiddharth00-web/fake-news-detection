# ================================
# Fake News Detection (No NLTK)
# ================================

import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ================================
# 1. Load Dataset
# ================================
print("Loading dataset...")

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake['label'] = 0
real['label'] = 1

data = pd.concat([fake, real], axis=0)
data = data.sample(frac=1).reset_index(drop=True)

# ================================
# 2. Data Cleaning
# ================================
print("Cleaning data...")

data['content'] = data['title'] + " " + data['text']
data = data[['content', 'label']]
data = data.dropna()

# ================================
# 3. Text Preprocessing (NO NLTK)
# ================================
print("Preprocessing text...")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    return text

data['content'] = data['content'].apply(clean_text)

# ================================
# 4. TF-IDF Vectorization
# ================================
print("Vectorizing text...")

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X = vectorizer.fit_transform(data['content'])
y = data['label']

# ================================
# 5. Train Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 6. Model Training
# ================================
print("Training model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ================================
# 7. Evaluation
# ================================
print("Evaluating model...")

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ================================
# 8. Save Model
# ================================
print("Saving model...")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model saved successfully!")

# ================================
# 9. Test Prediction
# ================================
print("\nTesting with sample input...")

def predict_news(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    result = model.predict(vector)
    return "Real News" if result[0] == 1 else "Fake News"

sample = "Breaking: Government launches new education policy"
print("Sample News:", sample)
print("Prediction:", predict_news(sample))