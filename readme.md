# 🌍 Tourism Experience Analytics

An end-to-end Tourism Analytics Suite built using **SQLite, Python, Machine Learning, and Streamlit**.  
This project transforms raw tourism transaction data into actionable insights using EDA, predictive modeling, and a recommendation system.

---

## 🚀 Project Overview

Tourism Experience Analytics is a complete data science pipeline that includes:

- ✅ Data integration using SQLite
- 📊 Exploratory Data Analysis (EDA)
- 📈 Regression modeling (Rating Prediction)
- 🎯 Classification modeling
- 🤖 Attraction Recommendation System
- 📄 Automated report generation (PDF exports)
- 🌐 Interactive Streamlit Dashboard

The system enables data-driven decision-making for tourism trends, visitor behavior analysis, and personalized attraction recommendations.

---

## 🏗️ Project Architecture

```
Excel Files → SQLite Database → EDA → ML Models → Recommender → Streamlit Dashboard → PDF Reports
```

---

## 📂 Project Structure

```
TourismExperienceAnalytics/
│
├── app.py                      # Streamlit Application
├── sqlite.py                   # SQLite data pipeline
├── eda.py                      # Exploratory Data Analysis module
├── train_regression.py         # Regression models
├── train_classification.py     # Classification models
├── recommender.py              # Recommendation engine
├── report_pdf.py               # PDF report generator
├── tourism.db                  # SQLite database (generated)                  
├── exports/                    # CSV exports and EDA & model outputs
├── artifacts/                  # Saved ML models
├── requirements.txt            # Project dependencies
└── README.md
```

---

## 🛠️ Tech Stack

- Python
- SQLite
- Pandas & NumPy
- Scikit-learn
- Streamlit
- Matplotlib / Seaborn
- Joblib

---

## 📊 Machine Learning Models

### Regression (Rating Prediction)
- Ridge Regression
- Random Forest Regressor
- HistGradientBoosting Regressor

### Classification
- Logistic Regression
- Random Forest Classifier

### Recommendation System
- Popularity-based filtering
- Feature-driven personalized recommendations

---

## ▶️ How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Shyamsr1/TourismExperienceAnalytics.git
cd TourismExperienceAnalytics
```

### 2️⃣ Create Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run Streamlit App

```bash
streamlit run app.py
```

---

## 📌 Key Features

- Modular architecture
- Clean SQLite-based data merging
- 15+ EDA visualizations
- Model comparison reports
- Automated dataset exports
- Production-ready Streamlit UI
- Scalable ML pipeline design

---

## 📈 Business Impact

- Improves tourism experience personalization
- Identifies high-rated attractions
- Predicts visitor ratings
- Enables strategic marketing insights
- Supports data-driven tourism management

---

## 🔮 Future Enhancements

- Deploy on Streamlit Cloud / HuggingFace Spaces
- Add advanced collaborative filtering
- Integrate clustering (DBSCAN / KMeans)
- Add real-time API-based recommendations
- Implement MLflow experiment tracking

---

## 🤝 Contributing

Pull requests are welcome.  
For major changes, please open an issue first to discuss proposed updates.

---

## 📜 License

MIT License
Copyright (c) 2026 Shyam R

---

## 👨‍💻 Author

Shyam R  
AI/ML Enthusiast | Data Science Practitioner  
GitHub: https://github.com/Shyamsr1