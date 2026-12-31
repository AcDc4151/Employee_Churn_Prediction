
import streamlit as st
import pandas as pd
import joblib

# =====================================
# 1. Page Configuration
# =====================================

st.set_page_config(
    page_title="Employee Churn Prediction",
    page_icon="👥",
    layout="centered"
)

from pathlib import Path

# =====================================
# 2. Load Trained Model
# =====================================

APP_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():

    model = joblib.load(
        APP_DIR / "employee_churn_model.pkl"
    )

    preprocessor = joblib.load(
        APP_DIR / "preprocessor.pkl"
    )

    model_info = joblib.load(
        APP_DIR / "model_info.pkl"
    )

    return model, preprocessor, model_info


try:
    model, preprocessor, model_info = load_model()

except Exception as e:
    st.error("Unable to load the trained model.")
    st.error(str(e))
    st.stop()


# =====================================
# 3. Application Title
# =====================================

st.title("👥 Employee Churn Prediction System")

st.write(
    "This application predicts whether an employee "
    "is likely to stay in or leave the company "
    "based on their employment information."
)

st.divider()

st.subheader("Employee Information")

st.write(
    "Please enter the employee information below "
    "to generate a prediction."
)


# =====================================
# 4. Employee Input Form
# =====================================

with st.form("employee_form"):

    employee_name = st.text_input(
        "Employee Name",
        placeholder="Enter employee name"
    )

    st.markdown("### Satisfaction and Evaluation")

    col1, col2 = st.columns(2)

    with col1:
        satisfaction_level = st.number_input(
            "Satisfaction Level (0 - 1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    with col2:
        last_evaluation = st.number_input(
            "Last Evaluation (0 - 1)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )

    st.markdown("### Work Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        number_project = st.number_input(
            "Number of Projects",
            min_value=1,
            value=3,
            step=1
        )

    with col2:
        average_montly_hours = st.number_input(
            "Monthly Hours",
            min_value=0,
            value=160,
            step=1
        )

    with col3:
        time_spend_company = st.number_input(
            "Years in Company",
            min_value=1,
            value=3,
            step=1
        )

    st.markdown("### Employee Records")

    col1, col2 = st.columns(2)

    with col1:
        work_accident = st.selectbox(
            "Work Accident",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:
        promotion_last_5years = st.selectbox(
            "Promotion in Last 5 Years",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.markdown("### Department and Salary")

    col1, col2 = st.columns(2)

    departments = [
        "sales", "accounting", "hr", "technical",
        "support", "management", "IT",
        "product_mng", "marketing", "RandD"
    ]

    with col1:
        department = st.selectbox(
            "Department",
            options=departments
        )

    with col2:
        salary = st.selectbox(
            "Salary Level",
            options=["low", "medium", "high"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Employee Churn",
        use_container_width=True
    )

# =====================================
# 5. Prediction
# =====================================

if submitted:

    if not employee_name.strip():
        st.warning("Please enter the employee name.")

    else:

        # Input Range Warning
        if average_montly_hours < 96 or average_montly_hours > 310:
            st.warning(
                "Average Monthly Hours is outside the dataset range (96–310). "
                "The prediction may be unreliable."
            )

        if number_project < 2 or number_project > 7:
            st.warning(
                "Number of Projects is outside the expected range (2–7). "
                "The prediction may be unreliable."
            )

        # Prepare input data
        new_input_df = pd.DataFrame([{
            "satisfaction_level": satisfaction_level,
            "last_evaluation": last_evaluation,
            "number_project": number_project,
            "average_montly_hours": average_montly_hours,
            "time_spend_company": time_spend_company,
            "Work_accident": work_accident,
            "promotion_last_5years": promotion_last_5years,
            "Departments": department,
            "salary": salary
        }])

        # Apply the original preprocessing
        processed_input = preprocessor.transform(new_input_df)

        # Predict employee churn
        prediction = model.predict(processed_input)[0]

        # Get prediction probability
        probabilities = model.predict_proba(processed_input)[0]

        probability_map = dict(zip(model.classes_, probabilities))

        stay_probability = probability_map[0] * 100
        leave_probability = probability_map[1] * 100

        print("Model Classes:", model.classes_)
        print("Raw Probabilities:", probabilities)

        # =====================================
        # 6. Display Prediction Result
        # =====================================

        st.divider()

        st.subheader("Prediction Result")

        st.write(f"Employee Name: **{employee_name}**")

        if prediction == 1:

            st.error(
                "⚠️ Prediction: Employee is likely to LEAVE."
            )

        else:

            st.success(
                "✅ Prediction: Employee is likely to STAY."
            )

        # Display probabilities
        st.markdown("### Prediction Probabilities")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Stay Probability",
                value=f"{stay_probability:.2f}%"
            )

        with col2:
            st.metric(
                label="Leave Probability",
                value=f"{leave_probability:.2f}%"
            )

        st.write("Stay")
        st.progress(float(stay_probability / 100))

        st.write("Leave")
        st.progress(float(leave_probability / 100))

        st.caption(
            "Note: Prediction probabilities are model outputs, "
            "not guarantees of actual employee behaviour."
        )

        # =====================================
        # 7. Display Model Information
        # =====================================

        with st.expander("Model Information"):
            st.write("Model: MLPClassifier")
            st.write(f"Configuration: {model_info['configuration']}")
            st.write(f"Hidden Layers: {model.hidden_layer_sizes}")
            st.write(f"Activation: {model.activation}")
            st.write(f"Optimizer: {model.solver}")
            st.write(f"Maximum Iterations: {model.max_iter}")
            st.write(f"Actual Iterations: {model.n_iter_}")
            st.write(f"Learning Rate: {model.learning_rate_init}")
            st.write(f"Tolerance: {model.tol}")
            st.write(f"Testing Accuracy: {model_info['testing_accuracy']:.3f}%")
