import streamlit as st
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# 1. Load the saved model and scaler globally to avoid reloading on each prediction
model = joblib.load('linear_regression_model.joblib')
scaler = joblib.load('standard_scaler.joblib')

# 2. Define the predict_math_score function
def predict_math_score(gender, race_ethnicity, test_preparation_course, reading_score, writing_score):
    # Create a DataFrame for the new input data
    new_data = pd.DataFrame({
        'gender': [gender],
        'race/ethnicity': [race_ethnicity],
        'test preparation course': [test_preparation_course],
        'reading score': [reading_score],
        'writing score': [writing_score]
    })

    # Re-initialize and fit LabelEncoders for categorical columns on known categories
    # Gender encoding
    gender_le = LabelEncoder()
    gender_le.fit(['female', 'male'])
    new_data['gender_encoded'] = gender_le.transform(new_data['gender'])

    # Race/ethnicity encoding
    race_le = LabelEncoder()
    race_le.fit(['group A', 'group B', 'group C', 'group D', 'group E'])
    new_data['race/ethnicity_encoded'] = race_le.transform(new_data['race/ethnicity'])

    # Test preparation course encoding
    test_prep_le = LabelEncoder()
    test_prep_le.fit(['completed', 'none'])
    new_data['test preparation course_encoded'] = test_prep_le.transform(new_data['test preparation course'])

    # Select the features that were used for training the model, in the correct order
    # These were: 'reading score', 'writing score', 'gender_encoded', 'race/ethnicity_encoded', 'test preparation course_encoded'
    features = new_data[['reading score', 'writing score', 'gender_encoded', 'race/ethnicity_encoded', 'test preparation course_encoded']]

    # Scale the features using the loaded StandardScaler
    scaled_features = scaler.transform(features)

    # Make a prediction
    predicted_score = model.predict(scaled_features)[0]

    return predicted_score

# 3. Set up the Streamlit application interface
st.title('Math Score Predictor')
st.write('Enter the student details to predict their math score.')

# Input widgets
gender_input = st.selectbox('Gender', ['female', 'male'])
race_ethnicity_input = st.selectbox('Race/Ethnicity', ['group A', 'group B', 'group C', 'group D', 'group E'])
test_preparation_course_input = st.selectbox('Test Preparation Course', ['completed', 'none'])
reading_score_input = st.number_input('Reading Score', min_value=0, max_value=100, value=70)
writing_score_input = st.number_input('Writing Score', min_value=0, max_value=100, value=70)

# Prediction button
if st.button('Predict Math Score'):
    predicted_math_score = predict_math_score(
        gender_input,
        race_ethnicity_input,
        test_preparation_course_input,
        reading_score_input,
        writing_score_input
    )
    st.success(f'The predicted Math Score is: {predicted_math_score:.2f}')
