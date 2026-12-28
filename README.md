# 🚀 AI-Based Space Mission Failure Risk Analytics

🔗 **Live Demo:** https://space-mission-risk-analysis-kbvny7adxlb7c4rgzko2g4.streamlit.app/

**Tech Stack:** Python · Machine Learning · XGBoost · SHAP · Streamlit

## 📌 Project Overview
An end-to-end machine learning system designed to predict the probability of space mission failure using historical launch data. The project focuses on **risk analytics, transparency, and explainability** to support mission planning and executive decision-making.

## 🎯 Key Features
- AI-based prediction of space mission failure risk
- Reliability analysis for rockets and space organizations
- Explainable AI using SHAP for transparent predictions
- Interactive Streamlit dashboard for decision support
- Cost-aware and scenario-based mission analysis

## 🧠 Machine Learning Highlights
- Engineered reliability metrics for organizations and rockets
- Trained an XGBoost classification model
- Achieved **~90% prediction accuracy** with **AUC = 0.87**
- Supports future-year mission simulation with confidence indicators

## 🔍 Explainable AI (SHAP)
- Identifies key factors driving mission risk
- Shows why risk increased or decreased
- Highlights the most influential features per prediction
- Improves trust and auditability of AI decisions

## 📊 Dashboard Capabilities
- Mission risk simulator
- Rocket and organization comparison
- Historical failure trends
- What-if scenario analysis
- Downloadable PDF risk reports

## 🛠️ Tech Stack
- **Programming:** Python
- **ML & Data:** Pandas, NumPy, Scikit-learn, XGBoost
- **Explainability:** SHAP
- **Visualization & UI:** Streamlit, Matplotlib
- **Model Management:** Joblib
- **Version Control:** Git & GitHub

## 📁 Project Structure
space-mission-risk-analysis/
│── data/
│ ├── raw/
│ └── processed/
│── models/
│── reports/
│── app.py
│── requirements.txt
│── README.md


## 🚀 How to Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
