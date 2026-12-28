
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Student Performance System",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# LOAD MODEL, SCALER AND DATASET
# --------------------------------

model = joblib.load("student_prediction_model.pkl")
scaler = joblib.load("student_scaler.pkl")

df = pd.read_csv("student_performance_dataset.csv")
metrics_df = pd.read_csv("model_metrics.csv")
comparison_df = pd.read_csv("model_comparison.csv")

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Student Analytics")
st.sidebar.markdown("---")

st.sidebar.subheader("About Project")

st.sidebar.write(
    "Machine Learning based student performance "
    "analysis and prediction."
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Student Result",
        "Model Performance"
    ]
)

# --------------------------------
# MAIN TITLE
# --------------------------------

st.title("Student Performance Prediction System")

st.markdown("""
This system analyzes student academic data and predicts
whether a student is likely to pass or fail using Machine Learning.

It also provides student statistics, charts, and dataset analysis.
""")

# ================================================
# DASHBOARD PAGE
# ================================================

if page == "Dashboard":

    st.header("Student Performance Dashboard")

    # Download Dataset
    st.subheader("Download Student Dataset")

    csv_data = df.to_csv(index=False)

    st.download_button(
        label="Download Dataset",
        data=csv_data,
        file_name="student_performance_dataset.csv",
        mime="text/csv"
    )

    # Dataset Preview
    st.subheader("Student Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    # Filter Student Records
    st.subheader("Filter Student Records")

    selected_result = st.selectbox(
        "Select Student Result",
        ["All", "Pass", "Fail"]
    )

    if selected_result == "All":
        filtered_df = df
    else:
        filtered_df = df[df["Result"] == selected_result]

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    # Calculate Statistics
    total_students = len(df)

    pass_students = (df["Result"] == "Pass").sum()
    fail_students = (df["Result"] == "Fail").sum()

    pass_percentage = (pass_students / total_students) * 100
    fail_percentage = (fail_students / total_students) * 100

    average_marks = df["Final_Marks"].mean()

    # Display Metrics
    st.subheader("Overall Student Statistics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", total_students)
    col2.metric("Passed", pass_students)
    col3.metric("Failed", fail_students)
    col4.metric("Average Marks", f"{average_marks:.2f}")

    col1, col2 = st.columns(2)

    col1.metric("Pass Percentage", f"{pass_percentage:.2f}%")
    col2.metric("Fail Percentage", f"{fail_percentage:.2f}%")

    # Pass and Fail Bar Chart
    st.subheader("Pass and Fail Analysis")

    result_counts = df["Result"].value_counts()

    fig, ax = plt.subplots()

    ax.bar(result_counts.index, result_counts.values)

    ax.set_xlabel("Result")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Pass vs Fail")

    st.pyplot(fig)
    plt.close(fig)

    # Pass and Fail Pie Chart
    st.subheader("Pass and Fail Percentage")

    fig, ax = plt.subplots()

    ax.pie(
        result_counts.values,
        labels=result_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Student Pass and Fail Percentage")

    st.pyplot(fig)
    plt.close(fig)

    # Final Marks Distribution
    st.subheader("Student Final Marks Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df["Final_Marks"],
        bins=10,
        edgecolor="black"
    )

    ax.set_xlabel("Final Marks")
    ax.set_ylabel("Number of Students")
    ax.set_title("Distribution of Final Marks")

    st.pyplot(fig)
    plt.close(fig)

    # Study Hours vs Marks
    st.subheader("Study Hours vs Final Marks")

    fig, ax = plt.subplots()

    ax.scatter(
        df["Study_Hours"],
        df["Final_Marks"]
    )

    ax.set_xlabel("Study Hours")
    ax.set_ylabel("Final Marks")
    ax.set_title("Study Hours vs Student Performance")

    st.pyplot(fig)
    plt.close(fig)

    # Performance Categories
    st.subheader("Student Performance Categories")

    def get_category(marks):

        if marks >= 80:
            return "Excellent"

        elif marks >= 60:
            return "Good"

        elif marks >= 40:
            return "Average"

        else:
            return "Poor"

    performance_category = df["Final_Marks"].apply(get_category)

    category_counts = performance_category.value_counts()

    fig, ax = plt.subplots()

    ax.bar(
        category_counts.index,
        category_counts.values
    )

    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Performance Categories")

    st.pyplot(fig)
    plt.close(fig)

    # Student Performance Summary
    st.subheader("Student Performance Summary")

    highest_marks = df["Final_Marks"].max()
    lowest_marks = df["Final_Marks"].min()
    median_marks = df["Final_Marks"].median()

    col1, col2, col3 = st.columns(3)

    col1.metric("Highest Marks", f"{highest_marks:.2f}")
    col2.metric("Lowest Marks", f"{lowest_marks:.2f}")
    col3.metric("Median Marks", f"{median_marks:.2f}")


# ================================================
# PREDICTION PAGE
# ================================================

elif page == "Predict Student Result":

    st.header("Predict Student Result")

    st.write(
        "Enter student details to predict academic performance."
    )

    # Student Inputs
    study = st.number_input(
        "Study Hours", 0.5, 8.0, 5.0, key="study"
    )

    attendance = st.number_input(
        "Attendance (%)", 40.0, 100.0, 85.0, key="attendance"
    )

    previous = st.number_input(
        "Previous Marks", 0.0, 100.0, 75.0, key="previous"
    )

    assignment = st.number_input(
        "Assignment Score", 0.0, 100.0, 80.0, key="assignment"
    )

    quiz = st.number_input(
        "Quiz Score", 0.0, 100.0, 70.0, key="quiz"
    )

    midterm = st.number_input(
        "Midterm Score", 0.0, 100.0, 78.0, key="midterm"
    )

    sleep = st.number_input(
        "Sleep Hours", 4.0, 9.0, 7.0, key="sleep"
    )

    participation = st.number_input(
        "Class Participation", 10.0, 100.0, 80.0,
        key="participation"
    )

    extra = st.number_input(
        "Extracurricular Hours", 0.0, 5.0, 2.0,
        key="extra"
    )

    # Prediction Button
    if st.button("Predict Result"):

        student = pd.DataFrame([[
            study,
            attendance,
            previous,
            assignment,
            quiz,
            midterm,
            sleep,
            participation,
            extra
        ]], columns=[
            "Study_Hours",
            "Attendance",
            "Previous_Marks",
            "Assignment_Score",
            "Quiz_Score",
            "Midterm_Score",
            "Sleep_Hours",
            "Class_Participation",
            "Extracurricular_Hours"
        ])

        # Scale Student Data
        student_scaled = scaler.transform(student)

        # Predict Result
        prediction = model.predict(student_scaled)

        # Calculate Prediction Confidence
        probability = model.predict_proba(student_scaled)

        confidence = probability.max() * 100

        # Display Prediction
        if prediction[0] == 1:
            st.success("Predicted Result: PASS")
        else:
            st.error("Predicted Result: FAIL")

        # Display Confidence
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence represents the model's estimated probability "
            "for its predicted class, not a guarantee of correctness."
        )


# ================================================
# MODEL PERFORMANCE PAGE
# ================================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Evaluate and compare the performance of three "
        "Machine Learning models."
    )

    # --------------------------------
    # LOGISTIC REGRESSION METRICS
    # --------------------------------

    st.subheader("Logistic Regression Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics_df.iloc[0]['Score'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics_df.iloc[1]['Score'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics_df.iloc[2]['Score'] * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{metrics_df.iloc[3]['Score'] * 100:.2f}%"
    )

    # --------------------------------
    # MODEL COMPARISON TABLE
    # --------------------------------

    st.subheader("Comparison of Machine Learning Models")

    st.dataframe(
        comparison_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True
    )

    # --------------------------------
    # MODEL COMPARISON CHART
    # --------------------------------

    st.subheader("Model Performance Comparison")

    chart_data = comparison_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ] * 100

    st.bar_chart(chart_data)

    # --------------------------------
    # BEST MODEL BASED ON ACCURACY
    # --------------------------------

    best_model = comparison_df.loc[
        comparison_df["Accuracy"].idxmax()
    ]

    st.subheader("Best Model Based on Accuracy")

    st.success(
        f"{best_model['Model']} achieved "
        f"{best_model['Accuracy'] * 100:.2f}% accuracy."
    )

    st.caption(
        "These results are from the test-set comparison. "
        "The models were trained using a synthetically generated dataset."
    )
