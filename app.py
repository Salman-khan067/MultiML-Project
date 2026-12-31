import textwrap
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import pandas as pd
from pathlib import Path
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Page settings
st.set_page_config(
    page_title="MultiML - AI Projects",
    page_icon="🤖",
    layout="wide"
)

# ==============================
# MULTIML CUSTOM DESIGN
# ==============================

st.markdown("""

<style>

/* Main background */
.stApp {
/* Make Streamlit top header transparent */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Remove the top decoration line */
[data-testid="stDecoration"] {
    display: none;
}
    background: linear-gradient(135deg, #080F20, #101B33);
    color: #F1F5F9;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0B1428;
    border-right: 1px solid #233451;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

/* Headings */
h1, h2, h3 {
    color: #F8FAFC !important;
}

/* Paragraphs */
p {
    color: #CBD5E1;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #2563EB, #3B82F6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #2563EB);
    border: none;
    transform: translateY(-2px);
}

/* Input boxes */
.stTextInput input, .stTextArea textarea {
    background-color: #14213A;
    color: white;
    border: 1px solid #334B70;
    border-radius: 10px;
}

/* Select boxes and other form controls */
[data-baseweb="select"] > div {
    background-color: #14213A;
    border-color: #334B70;
}

/* Cards */

.multiml-card {
    background: linear-gradient(145deg, #192B48, #111D32);
    border: 1px solid #344D70;
    border-radius: 18px;
    padding: 25px 22px;
    min-height: 220px;
    margin-bottom: 20px;
    transition: 0.3s ease;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.18);
}

.multiml-card:hover {
    border-color: #60A5FA;
    transform: translateY(-5px);
    box-shadow: 0 10px 25px rgba(37, 99, 235, 0.15);
}

.multiml-card h3 {
    color: #60A5FA !important;
    font-size: 21px;
    margin-bottom: 15px;
}

.multiml-card p {
    color: #D1DCEB;
    line-height: 1.7;
    font-size: 15px;
}

.multiml-card:hover {
    border-color: #3B82F6;
    transform: translateY(-4px);
}

.multiml-card h3 {
    color: #60A5FA !important;
}

.multiml-card p {
    color: #CBD5E1;
    line-height: 1.6;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #172640;
    border: 1px solid #2B4265;
    padding: 16px;
    border-radius: 12px;
}

/* Sidebar navigation styling */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 10px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #14213A;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 12px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #203657;
    border-color: #3B82F6;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #1D3B68;
    border-color: #3B82F6;
}

[data-testid="stSidebar"] h1 {
    color: #60A5FA !important;
}

</style>
""", unsafe_allow_html=True)


# Load handwritten digit model
@st.cache_resource

# Load handwritten digit model
@st.cache_resource
def load_digit_model():
    possible_paths = [
        BASE_DIR / "digit_model.keras",
        BASE_DIR / "model" / "digit_model.keras",
        BASE_DIR / "models" / "digit_model.keras",
        BASE_DIR / "modules" / "model" / "digit_model.keras"
    ]

    for path in possible_paths:
        if path.exists():
            return tf.keras.models.load_model(path)

    return None


# Load student leave model
@st.cache_resource
def load_leave_model():
    possible_paths = [
        BASE_DIR / "leave_model.pkl",
        BASE_DIR / "model" / "leave_model.pkl",
        BASE_DIR / "models" / "leave_model.pkl"
    ]

    for path in possible_paths:
        if path.exists():
            return joblib.load(path)

    return None


# Load email spam model
@st.cache_resource
def load_email_spam_model():
    possible_paths = [
        BASE_DIR / "email_spam_model.pkl",
        BASE_DIR / "model" / "email_spam_model.pkl",
        BASE_DIR / "models" / "email_spam_model.pkl"
    ]

    for path in possible_paths:
        if path.exists():
            return joblib.load(path)

    return None


# Sidebar
st.sidebar.title("🤖 MultiML")
st.sidebar.write("AI & Machine Learning Projects")

page = st.sidebar.radio(
    "Choose a project",
    [
        "Home",
        "Handwritten Digit Recognition",
        "Student Leave Prediction",
        "Email Spam Detection"
    ]
)

# ==============================
# HOME PAGE
# ==============================

if page == "Home":

    st.markdown("""
        <div style="
            background: linear-gradient(120deg, #142B50, #1D4ED8);
            padding: 40px;
            border-radius: 20px;
            margin-bottom: 30px;
            border: 1px solid #3B82F6;
        ">
            <p style="color:#BFDBFE; font-size:15px; margin-bottom:8px;">
                WELCOME TO YOUR AI WORKSPACE
            </p>
            <h1 style="color:white; font-size:42px; margin:0;">
                MultiML
            </h1>
            <h3 style="color:#DBEAFE; font-weight:400;">
                Intelligent Machine Learning Suite
            </h3>
            <p style="color:#E0EAFF; font-size:16px;">
                Explore three practical machine learning applications
                in one simple platform.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("## Explore Our Projects")
    st.caption("Choose a machine learning application to get started.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div class="multiml-card">
                <h3>🔢 Digit Recognition</h3>
                <p>
                    Draw a handwritten digit from 0 to 9
                    and let our trained AI model recognise it.
                </p>
                <p style="color:#60A5FA;">IMAGE CLASSIFICATION</p>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="multiml-card">
                <h3>🎓 Student Leave</h3>
                <p>
                    Enter student details and estimate
                    the likely outcome of a leave request.
                </p>
                <p style="color:#60A5FA;">PREDICTIVE ANALYSIS</p>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class="multiml-card">
                <h3>📧 Email Spam Detection</h3>
                <p>
                    Check whether an email message is
                    likely to be spam or a normal email.
                </p>
                <p style="color:#60A5FA;">TEXT CLASSIFICATION</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## About MultiML")

    st.markdown("""
        <div class="multiml-card">
            <h3>One Platform. Three ML Applications.</h3>
            <p>
                MultiML brings together image recognition,
                student data prediction and email classification
                through separate trained machine learning models.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<p style='text-align:center; color:#64748B; "
        "padding-top:20px;'>MultiML | Built with Python, "
        "Machine Learning and Streamlit</p>",
        unsafe_allow_html=True
    )




# HANDWRITTEN DIGIT RECOGNITION
elif page == "Handwritten Digit Recognition":

    st.title("🔢 Handwritten Digit Recognition")
    st.write("Draw any digit from 0 to 9 and let our AI model recognize it.")

    st.divider()

    model = load_digit_model()

    if model is None:
        st.error("Digit model not found. Please check your model folder.")

    else:
        # Canvas reset control
        if "digit_canvas_version" not in st.session_state:
            st.session_state.digit_canvas_version = 0

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("✍️ Draw Your Digit")
            st.caption("Draw clearly using your mouse in the box below.")

            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#07111F",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key=f"digit_canvas_{st.session_state.digit_canvas_version}",
                return_image_data=True
            )

            button1, button2 = st.columns(2)

            with button1:
                predict_button = st.button(
                    "🔍 Predict Digit",
                    type="primary",
                    use_container_width=True
                )

            with button2:
                clear_button = st.button(
                    "🧹 Clear Drawing",
                    use_container_width=True
                )

            if clear_button:
                st.session_state.digit_canvas_version += 1
                st.rerun()

        with col2:
            st.subheader("🤖 AI Prediction")
            st.caption("Your AI prediction will appear here.")

            if predict_button:

                if canvas_result.image_data is not None:

                    image = canvas_result.image_data

                    image = Image.fromarray(
                        image.astype("uint8")
                    ).convert("L")

                    image = image.resize((28, 28))

                    image_array = np.array(image)
                    image_array = image_array / 255.0

                    # White digit on black background
                    image_array = image_array.reshape(1, 28, 28)

                    prediction = model.predict(
                        image_array,
                        verbose=0
                    )

                    digit = int(np.argmax(prediction))
                    confidence = float(np.max(prediction) * 100)

                    # Professional prediction result card
                    st.markdown(
                        f'<div style="background:linear-gradient(135deg,#142B4A,#1D4380);'
                        f'border:1px solid #3B82F6;border-radius:16px;padding:25px;'
                        f'text-align:center;margin-top:15px;">'
                        f'<p style="color:#BFDBFE;font-size:16px;">PREDICTED DIGIT</p>'
                        f'<h1 style="color:white;font-size:75px;margin:0;">{digit}</h1>'
                        f'<p style="color:#DBEAFE;font-size:18px;">AI Recognition Result</p>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.write("### 📊 Prediction Confidence")

                    st.markdown(
                        f"""
                        <h2 style="color:#60A5FA; margin-bottom:5px;">
                            {confidence:.2f}%
                        </h2>
                        """,
                        unsafe_allow_html=True
                    )

                    st.progress(confidence / 100)

                    st.caption(
                        "Confidence represents the model's highest predicted class probability."
                    )

                else:
                    st.warning("Please draw a digit first!")

            else:
                st.info("✍️ Draw a digit and click Predict Digit to see the result.")

    # INFORMATION SECTION
    st.divider()
    st.header("📘 Learn About This Model")

    with st.expander("📌 How to Use This Application"):
        st.markdown("""
        1. Draw a number between **0 and 9** in the drawing area.
        2. Make sure your digit is clearly visible.
        3. Click **Predict Digit**.
        4. View the predicted number and confidence score.
        5. Click **Clear Drawing** to try another number.
        """)

    with st.expander("🧠 About Handwritten Digit Recognition"):
        st.write("""
        Handwritten Digit Recognition is a machine learning application
        that identifies handwritten numbers from 0 to 9.

        This project uses a trained neural network to recognize
        patterns and predict the digit drawn by the user.
        """)

    with st.expander("⚙️ How Does the Model Work?"):
        st.markdown("""
        1. The user draws a digit on the canvas.
        2. The image is converted into grayscale.
        3. The image is resized to 28 × 28 pixels.
        4. Pixel values are normalized.
        5. The trained neural network processes the image.
        6. The model predicts the most likely digit.
        """)

    with st.expander("💻 Technologies Used"):
        st.markdown("""
        - **Python:** Main programming language.
        - **TensorFlow & Keras:** Deep learning model.
        - **MNIST Dataset:** Handwritten digit training dataset.
        - **Streamlit:** Web application interface.
        - **NumPy:** Image processing and numerical operations.
        - **Pillow:** Image conversion and resizing.
        """)


# STUDENT LEAVE PREDICTION
elif page == "Student Leave Prediction":

    st.title("🎓 Student Leave Prediction")
    st.write(
        "Analyze student details and estimate the likely outcome "
        "of a leave request using machine learning."
    )

    st.divider()

    saved_data = load_leave_model()

    if saved_data is None:

        st.error(
            "Student leave model not found. "
            "Please check the model/leave_model.pkl file."
        )

    else:

        trained_model = saved_data["model"]
        trained_encoder = saved_data["encoder"]
        features = saved_data["features"]

        st.subheader("📝 Enter Student Details")
        st.caption(
            "Fill in the details below to generate a leave prediction."
        )

        with st.form("leave_form"):

            col1, col2 = st.columns(2)

            with col1:
                attendance = st.number_input(
                    "Attendance percentage",
                    min_value=0.0,
                    max_value=100.0,
                    value=85.0
                )

                previous_leaves = st.number_input(
                    "Previous leaves taken",
                    min_value=0,
                    max_value=100,
                    value=2
                )

                leave_days = st.number_input(
                    "Number of leave days requested",
                    min_value=1,
                    max_value=30,
                    value=1
                )

            with col2:
                reason = st.selectbox(
                    "Reason for leave",
                    list(trained_encoder.classes_)
                )

                assignments_completed = st.selectbox(
                    "Are assignments completed?",
                    ["Yes", "No"]
                )

                exam_scheduled = st.selectbox(
                    "Is an exam scheduled during the leave?",
                    ["No", "Yes"]
                )

            submitted = st.form_submit_button(
                "🔍 Predict Leave Outcome",
                type="primary",
                use_container_width=True
            )

        if submitted:

            reason_encoded = trained_encoder.transform(
                [reason]
            )[0]

            new_student = pd.DataFrame([{
                "attendance": attendance,
                "previous_leaves": previous_leaves,
                "leave_days": leave_days,
                "reason": reason_encoded,
                "assignments_completed": 1 if assignments_completed == "Yes" else 0,
                "exam_scheduled": 1 if exam_scheduled == "Yes" else 0
            }])

            new_student = new_student[features]

            prediction = trained_model.predict(new_student)[0]

            probabilities = trained_model.predict_proba(
                new_student
            )[0]

            confidence = float(max(probabilities) * 100)

            if prediction == 1:
                result_title = "LIKELY APPROVED"
                result_description = "The model predicts a likely approval."
                result_color = "#16A34A"
            else:
                result_title = "LIKELY REJECTED"
                result_description = "The model predicts a likely rejection."
                result_color = "#DC2626"

            st.divider()
            st.subheader("🤖 AI Prediction Result")

            st.markdown(
                f"""
                <div style="
                    background:linear-gradient(135deg,#142B4A,#1D4380);
                    border:1px solid {result_color};
                    border-radius:16px;
                    padding:25px;
                    text-align:center;
                    margin-top:15px;
                ">
                    <p style="color:#BFDBFE;font-size:16px;">
                        LEAVE REQUEST OUTCOME
                    </p>
                    <h1 style="
                        color:{result_color};
                        font-size:36px;
                        margin:10px 0;
                    ">{result_title}</h1>
                    <p style="color:#DBEAFE;font-size:16px;">
                        {result_description}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("### 📊 Model Confidence")

            st.markdown(
                f"""
                <h2 style="color:#60A5FA;margin-bottom:5px;">
                    {confidence:.2f}%
                </h2>
                """,
                unsafe_allow_html=True
            )

            st.progress(confidence / 100)

            st.warning(
                "Educational demonstration only: this model was "
                "trained on a small synthetic dataset. Its prediction "
                "is not an actual college decision or recommendation."
            )

    # INFORMATION SECTION
    st.divider()
    st.header("📘 Learn About This Model")

    with st.expander("📌 How to Use This Application"):
        st.markdown("""
        1. Enter the student's attendance percentage.
        2. Enter the number of previous leaves.
        3. Specify the requested leave duration.
        4. Select the reason for leave.
        5. Enter assignment completion and exam details.
        6. Click **Predict Leave Outcome**.
        7. View the predicted outcome and model confidence.
        """)

    with st.expander("🧠 About Student Leave Prediction"):
        st.write("""
        Student Leave Prediction is a machine learning application
        that estimates whether a student's leave request is likely
        to be approved or rejected based on the provided details.

        It considers attendance, previous leaves, leave duration,
        reason, assignment completion and exam schedule.
        """)

    with st.expander("⚙️ How Does the Model Work?"):
        st.markdown("""
        1. The user enters student information.
        2. The leave reason is encoded into a numerical value.
        3. The input data is arranged according to the model's features.
        4. The trained machine learning model processes the data.
        5. The model predicts the likely leave outcome.
        6. The model's prediction confidence is displayed.
        """)

    with st.expander("💻 Technologies Used"):
        st.markdown("""
        - **Python:** Main programming language.
        - **Scikit-learn:** Machine learning model.
        - **Pandas:** Data handling and preprocessing.
        - **Streamlit:** Web application interface.
        - **Joblib:** Saving and loading the trained model.
        """)



# EMAIL SPAM DETECTION
elif page == "Email Spam Detection":

    st.title("📧 Email Spam Detection")
    st.write(
        "Analyze an email subject and message using machine learning "
        "to identify whether it is likely spam or legitimate."
    )

    st.divider()

    model = load_email_spam_model()

    if model is None:

        st.error(
            "Email spam model not found. "
            "Check model/email_spam_model.pkl."
        )

    else:

        # Email input reset control
        if "email_input_version" not in st.session_state:
            st.session_state.email_input_version = 0

        st.subheader("✉️ Enter Email Details")
        st.caption(
            "Paste the subject and message you want the AI model to analyze."
        )

        subject = st.text_input(
            "Email Subject",
            placeholder="Enter email subject (optional)",
            key=f"email_subject_{st.session_state.email_input_version}"
        )

        message = st.text_area(
            "Email Message",
            placeholder="Paste your email message here...",
            height=220,
            key=f"email_message_{st.session_state.email_input_version}"
        )

        col1, col2 = st.columns(2)

        with col1:
            check_button = st.button(
                "🔍 Analyze Email",
                type="primary",
                use_container_width=True
            )

        with col2:
            clear_button = st.button(
                "🧹 Clear Email",
                use_container_width=True
            )

        if clear_button:
            st.session_state.email_input_version += 1
            st.rerun()

        if check_button:

            if not (subject.strip() or message.strip()):

                st.warning("Please enter an email subject or message first.")

            else:

                email_text = (
                    subject.strip() + " " + message.strip()
                ).strip()

                prediction = str(
                    model.predict([email_text])[0]
                ).lower()

                st.divider()
                st.subheader("🤖 AI Analysis Result")

                if prediction == "spam":

                    result_title = "SPAM DETECTED"
                    result_description = (
                        "This email is likely to be spam."
                    )
                    result_color = "#DC2626"

                else:

                    result_title = "LIKELY LEGITIMATE"
                    result_description = (
                        "This email is likely to be a legitimate message."
                    )
                    result_color = "#16A34A"

                st.markdown(
                    f"""
                    <div style="
                        background:linear-gradient(135deg,#142B4A,#1D4380);
                        border:1px solid {result_color};
                        border-radius:16px;
                        padding:25px;
                        text-align:center;
                        margin-top:15px;
                    ">
                        <p style="color:#BFDBFE;font-size:16px;">
                            EMAIL CLASSIFICATION
                        </p>
                        <h1 style="
                            color:{result_color};
                            font-size:36px;
                            margin:10px 0;
                        ">{result_title}</h1>
                        <p style="color:#DBEAFE;font-size:16px;">
                            {result_description}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba([email_text])[0]

                    classes = [
                        str(label).lower()
                        for label in model.classes_
                    ]

                    if prediction in classes:

                        confidence = float(
                            probabilities[classes.index(prediction)] * 100
                        )

                        st.write("### 📊 Prediction Confidence")

                        st.markdown(
                            f"""
                            <h2 style="color:#60A5FA;margin-bottom:5px;">
                                {confidence:.2f}%
                            </h2>
                            """,
                            unsafe_allow_html=True
                        )

                        st.progress(confidence / 100)

                st.caption(
                    "AI predictions are estimates. Always review suspicious "
                    "emails carefully before clicking links or sharing information."
                )

    # INFORMATION SECTION
    st.divider()
    st.header("📘 Learn About This Model")

    with st.expander("📌 How to Use This Application"):
        st.markdown("""
        1. Enter the email subject (optional).
        2. Paste the email message into the text box.
        3. Click **Analyze Email**.
        4. View whether the email is likely spam or legitimate.
        5. Check the model confidence if available.
        6. Click **Clear Email** to analyze another message.
        """)

    with st.expander("🧠 About Email Spam Detection"):
        st.write("""
        Email Spam Detection is a machine learning application
        that analyzes email text and classifies messages as spam
        or legitimate (ham).

        It helps demonstrate how machine learning can identify
        patterns commonly found in unwanted email messages.
        """)

    with st.expander("⚙️ How Does the Model Work?"):
        st.markdown("""
        1. The user enters an email subject and message.
        2. The subject and message are combined into one text input.
        3. The trained machine learning model analyzes the text.
        4. The model predicts the email category.
        5. The predicted category and confidence are displayed.
        """)

    with st.expander("💻 Technologies Used"):
        st.markdown("""
        - **Python:** Main programming language.
        - **Scikit-learn:** Machine learning and text classification.
        - **Pandas:** Dataset handling and preparation.
        - **Joblib:** Saving and loading the trained model.
        - **Streamlit:** Web application interface.
        - **Enron Email Dataset:** Dataset used in model development.
        """)




