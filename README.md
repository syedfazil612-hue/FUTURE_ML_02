# 📌 Support Ticket Classification using Machine Learning

## 🚀 Project Overview

This project focuses on automatically classifying customer support tickets into different categories using Natural Language Processing (NLP) and Machine Learning.
The system helps organizations quickly identify the type of issue reported by customers and route it to the appropriate department.

---

## 🎯 Objective

* Automate classification of support tickets
* Reduce manual effort in ticket handling
* Improve response time for customer issues
* Apply NLP techniques for text analysis

---

## 🛠️ Technologies Used

* Python
* Pandas
* Scikit-learn
* Natural Language Processing (NLP)
* TF-IDF Vectorization
* Naive Bayes Algorithm

---

## 📂 Dataset

A sample dataset was created containing support tickets such as:

* Billing Issues
* Account Problems
* Technical Errors
* General Queries

Example Ticket:

```
Payment failed but money deducted
```

Category:

```
Billing
```

---

## ⚙️ Project Workflow

### 1️⃣ Data Collection

Support ticket data is collected and stored in a dataset.

### 2️⃣ Text Preprocessing

* Convert text to lowercase
* Remove special characters
* Clean and prepare text data

### 3️⃣ Feature Extraction

Used **TF-IDF Vectorization** to convert text into numerical features.

### 4️⃣ Model Building

Implemented **Multinomial Naive Bayes** algorithm for classification.

### 5️⃣ Model Training

The model is trained on processed ticket data.

### 6️⃣ Prediction

The trained model predicts the category of new support tickets.

---

## 📊 Output Example

Input Ticket:

```
My payment is not working
```

Predicted Category:

```
Billing
```

---

## 📁 Project Structure

```
FUTURE_ML_02/
│
├── ml2.py
├── README.md
```

---

## ▶️ How to Run the Project

1. Clone the repository:

```
git clone https://github.com/your-username/FUTURE_ML_02.git
```

2. Navigate to the project folder:

```
cd FUTURE_ML_02
```

3. Install required libraries:

```
pip install pandas scikit-learn
```

4. Run the program:

```
python ml2.py
```

---

## 📈 Results

The system successfully classifies support tickets into the correct category based on the content of the message.

This can help companies:

* Improve customer service
* Automatically route tickets
* Reduce response time

---

## 💡 Future Improvements

* Use a larger real-world dataset
* Implement Deep Learning models
* Add web interface for live ticket classification
* Improve model accuracy

---

## 👨‍💻 Author

syed fazil

---

## 📚 Acknowledgment

This project was developed as part of the Machine Learning Internship Program.
