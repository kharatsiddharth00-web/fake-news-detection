# 🧠 AI Fake News Detection System

## 📌 Overview

This project is an **AI-powered Fake News Detection System** that classifies news articles as **Real or Fake** using Machine Learning techniques.
It also provides **confidence scores, keyword insights, and real-time news analysis**, making it an **interactive and explainable AI application**.

---

## 🚀 Features

* 🔍 **Fake vs Real News Classification**
* 📊 **Confidence Score (%)**
* 🧠 **Keyword-Based Explanation**
* 📰 **Live News Integration (Real-Time Headlines)**
* 📜 **Prediction History Tracking**
* 🎨 **Modern UI with Glassmorphism Design**
* 🌐 **Web Application using Flask**

---

## 🏗️ Tech Stack

### 👨‍💻 Backend

* Python
* Flask
* Scikit-learn (Logistic Regression)
* TF-IDF Vectorization

### 🎨 Frontend

* HTML5
* CSS3 (Glass UI + Background Image)

### 📊 Dataset

* Fake & Real News Dataset (Kaggle)

---

## ⚙️ How It Works

1. User enters or selects a news article
2. Text is preprocessed (cleaning, normalization)
3. Converted into numerical features using **TF-IDF**
4. Passed to **Logistic Regression model**
5. Output generated:

   * Prediction (Fake / Real)
   * Confidence Score
   * Important Keywords

---

## 📂 Project Structure

```
Fake-news-detection/
│── app.py
│── model.pkl
│── vectorizer.pkl
│── requirements.txt
│
│── templates/
│     └── index.html
│
│── static/
      └── style.css
```

---

## 🛠️ Installation & Setup

### 1️⃣ Clone Repository

```
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
```

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 3️⃣ Run Application

```
python app.py
```

### 4️⃣ Open in Browser

```
http://127.0.0.1:5000/
```

---

## 🧪 Example Usage

* Paste a news article or click a live headline
* Click **Analyze News**
* View:

  * Prediction result
  * Confidence percentage
  * Keywords used for decision

---

## 📊 Model Performance

* Accuracy: ~98% (on training dataset)
* Algorithm: Logistic Regression
* Feature Extraction: TF-IDF

---

## ⚠️ Limitations

* Model is based on **pattern recognition**, not factual verification
* May misclassify:

  * Short text inputs
  * Unseen writing styles

---

## 🔮 Future Enhancements

* 🤖 Integration with **BERT / Transformer models**
* 📊 Interactive analytics dashboard
* 🌍 Full cloud deployment
* 🧾 PDF report generation
* 🔐 User authentication system

---

## 👨‍🎓 Author

**Siddharth Kharat**
B.Tech AI/ML Student

---

## ⭐ Acknowledgement

* Kaggle dataset providers
* Open-source libraries (Scikit-learn, Flask)

---

## 📌 Note

This project is developed for **educational and research purposes** to demonstrate machine learning applications in misinformation detection.

---
