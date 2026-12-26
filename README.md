# Final_Project_Sephora

# From Emotion to Prediction: Using Data to Bridge the Beauty Gap

Welcome to the GitHub repository for my final project at the **WBS Coding School Data Science Bootcamp**. This project explores how machine learning and natural language processing (NLP) can be used to understand and predict consumer sentiment in the beauty industry — moving beyond generic review analysis to a more inclusive, predictive, and human-centered approach.

---

## 🧠 Project Overview

**"From Emotion to Prediction: Using Data to Bridge the Beauty Gap"** is a data science project focused on transforming subjective beauty product reviews into meaningful, actionable insights.

The core goal was to develop and deploy a machine learning model that predicts product ratings based on the emotional and contextual content of user reviews — including important demographic features like **skin tone** and **eye colour** — to support more **personalised and inclusive product recommendations**.

The project combines:
- **Data cleaning & EDA**
- **Sentiment analysis & emotion detection**
- **Feature engineering** (e.g., text length, review title presence)
- **Modeling**: comparing four models — Logistic Regression, XGBoost, Random Forest, and a Deep Neural Network (DNN)
- **Deployment**: building an interactive **Streamlit** web app

---

## 💡 Business Motivation

In the beauty industry, product success depends not just on quality, but on **how users feel** about a product. By analysing emotional tone and incorporating user diversity, we aim to:
- Improve **product discovery** and **customer satisfaction**
- Support **inclusive product development**
- Enable **personalised recommendations** based on real user experiences

---

## 🧪 Key Features

- **Emotion-based NLP**: using textblob and transformer-based models to detect sentiment and emotion
- **Demographic insights**: analysing how skin tone and eye colour correlate with ratings
- **Predictive modeling**: four models compared — Logistic Regression, XGBoost, Random Forest, and a Deep Neural Network (DNN)
- **Streamlit app**: allowing users to input reviews and receive instant rating predictions

---

## 📊 Results

This is a **5-class rating prediction** task on Sephora reviews. Two experiments were run on different samples, so they are reported separately rather than as one leaderboard.

### Deep-learning experiment

- Balanced sample of **44,530 reviews**
- **Test accuracy: 0.543**
- Best validation accuracy: **~0.546**

### Classical ML comparison

Balanced **10,000-review** sample with an **80/20 split**:

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.473 | 0.464 |
| XGBoost | 0.448 | 0.436 |
| Random Forest | 0.407 | 0.389 |

---

## 🚀 Deployment

The final model was deployed via **Streamlit**, providing a user-friendly interface for:
- Entering a product review
- Selecting demographic features
- Receiving a predicted rating in real time

---

## 📁 Repository Contents

- `notebooks/` — Jupyter notebooks for data cleaning, EDA, and modeling
- `app/` — Streamlit application code
- `data/` — (excluded from repo) raw and processed datasets
- `README.md` — project documentation

---

## 🤝 Acknowledgements

Special thanks to the instructors and peers at **WBS Coding School** for their guidance and support throughout this journey.

---

## 📬 Contact

Feel free to connect with me on [LinkedIn](https://www.linkedin.com/in/puyan-golestani/) or reach out via GitHub.

---

> *"Beauty is personal. Data helps us understand it better."*
