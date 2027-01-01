
# MultiML - AI Projects

MultiML is a machine learning-based web application developed using Python and Streamlit. It brings together three different machine learning projects in one platform.

## Live Application

https://multiml-salman.streamlit.app/

## Application Screenshots

### Home Page
![MultiML Home Page](screenshots/Screenshot%202026-12-29%20120423.png)

### Handwritten Digit Recognition
**Input:**
![Digit Input](screenshots/digit_page.png)

**Prediction:**
![Digit Result](screenshots/digit_resultr.png)

### Student Leave Prediction
**Input:**
![Leave Input](screenshots/leave_page.png)

**Prediction:**
![Leave Result](screenshots/leave_result.png)

### Email Spam Detection
**Input:**
![Spam Input](screenshots/span_page.png)

**Prediction:**
![Spam Result](screenshots/spam_result.png)


## Projects Included

### 1. Handwritten Digit Recognition
- Recognizes handwritten digits from 0 to 9.
- Allows users to draw digits and get predictions.
- Uses a trained deep learning model.

### 2. Student Leave Prediction
- Predicts student leave outcomes based on provided details.
- Uses attendance, previous leaves and other input features.
- Uses a trained machine learning model.

### 3. Email Spam Detection
- Classifies emails as Spam or Ham.
- Uses text-based machine learning classification.
- Helps identify unwanted email messages.

## Technologies Used

- Python
- Streamlit
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Pillow

## Project Structure

    MultiML-Project/
    |
    |-- app.py
    |-- digit_model.keras
    |-- leave_model.pkl
    |-- email_spam_model.pkl
    |-- requirements.txt
    |-- README.md

## How to Run Locally

1. Clone the repository:

   git clone https://github.com/Salman-khan067/MultiML-Project.git

2. Open the project folder.

3. Install the dependencies:

   pip install -r requirements.txt

4. Run the application:

   streamlit run app.py

## Project Objective

The objective of MultiML is to demonstrate how different machine learning models can be integrated into a single interactive web application.

## Developer

Salman Khan

GitHub: https://github.com/Salman-khan067
