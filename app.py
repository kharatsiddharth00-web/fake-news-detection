from flask import Flask, render_template, request
import pickle
import re
import numpy as np
from datetime import datetime
import requests

app = Flask(__name__)

# 🔑 Paste your NewsAPI key here
API_KEY = "YOUR_API_KEY"

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

history = []

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text.lower()

# 🔷 Fetch Live News
def get_live_news():
    url = f"https://newsapi.org/v2/top-headlines?country=in&pageSize=5&apiKey={API_KEY}"
    try:
        response = requests.get(url)
        data = response.json()
        articles = data.get("articles", [])
        return [article["title"] for article in articles]
    except:
        return []

@app.route('/')
def home():
    news = get_live_news()
    return render_template('index.html', history=history[::-1], live_news=news)

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['news']

    if text.strip() == "":
        news = get_live_news()
        return render_template('index.html',
                               prediction="⚠️ Please enter news text",
                               history=history[::-1],
                               live_news=news)

    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    result = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]
    confidence = round(np.max(prob) * 100, 2)

    prediction = "🟢 Real News" if result == 1 else "🔴 Fake News"

    feature_names = vectorizer.get_feature_names_out()
    vector_array = vector.toarray()[0]
    top_indices = vector_array.argsort()[-6:][::-1]
    keywords = [feature_names[i] for i in top_indices if vector_array[i] > 0]

    history.append({
        "text": text[:80] + "...",
        "prediction": prediction,
        "confidence": confidence,
        "time": datetime.now().strftime("%H:%M:%S")
    })

    news = get_live_news()

    return render_template('index.html',
                           prediction=prediction,
                           confidence=confidence,
                           keywords=keywords,
                           history=history[::-1],
                           live_news=news)

if __name__ == "__main__":
    app.run(debug=True)