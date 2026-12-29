# Student Academic Performance Analysis & Prediction System
## Dashboard Preview

![Student Performance Dashboard](dashboard.png)
## Project Overview
This project uses Machine Learning to analyze student academic performance and predict whether a student is likely to Pass or Fail based on academic and other input features.

The project also provides an interactive dashboard to explore student data and compare machine learning models.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Machine Learning Models
Three classification algorithms were evaluated:
1. Logistic Regression
2. Decision Tree
3. Random Forest

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 97.50% |
| Decision Tree | 96.50% |
| Random Forest | 97.50% |

Both Logistic Regression and Random Forest achieved the highest accuracy in the test-set comparison.

## Features
- Student performance dashboard
- Dataset preview and download
- Pass/Fail filtering
- Student result prediction
- Model performance comparison
- Interactive charts and statistics

## Dataset
The dataset contains 1,000 student records with features such as:
- Study Hours
- Attendance
- Previous Marks
- Assignment Score
- Quiz Score
- Midterm Score
- Sleep Hours
- Class Participation
- Extracurricular Hours

**Note:** The dataset is synthetically generated for educational and demonstration purposes. The model results do not establish real-world predictive performance.

## How to Run the Project

1. Install Python.
2. Open the project folder in VS Code.
3. Open the terminal.
4. Install the required libraries:

```bash
pip install streamlit pandas matplotlib scikit-learn joblib
```

5. Run the application:

```bash
streamlit run app.py
```

6. Open the local URL shown in the terminal.

## Project Files
- `app.py` – Streamlit application
- `student_performance_dataset.csv` – Student dataset
- `student_prediction_model.pkl` – Trained prediction model
- `student_scaler.pkl` – Feature scaler
- `model_metrics.csv` – Model evaluation metrics
- `model_comparison.csv` – Comparison of machine learning models

## Conclusion
This project demonstrates how machine learning can be used for student performance analysis and prediction through an interactive web application.