import streamlit as st
import pandas as pd
import joblib
import os

# --- Configuration ---
# Set the page configuration for a wider layout
st.set_page_config(layout="wide")

# Load the saved pipeline
pipeline_filename = 'models/catboost_pipeline.joblib'

# Check if the pipeline file exists before loading
if not os.path.exists(pipeline_filename):
    st.error(f"Error: Pipeline file not found at {pipeline_filename}")
    # You might want to exit or provide a mock pipeline for demonstration if the file is genuinely missing
    # For now, we'll assume it exists or the user will adjust the path.
    # raise FileNotFoundError(f"Pipeline file not found: {pipeline_filename}")

try:
    # Use st.cache_resource to load the large model object once
    @st.cache_resource
    def load_pipeline(path):
        return joblib.load(path)

    pipeline = load_pipeline(pipeline_filename)
except Exception as e:
    st.error(f"Could not load the model pipeline. Please check the file path and file integrity. Error: {e}")
    # Create a placeholder to prevent the rest of the script from crashing
    class MockPipeline:
        def predict(self, df):
            # Return a default prediction (e.g., Not a Good Investment)
            return [0]
    pipeline = MockPipeline()


# For simplicity, let's manually list the features based on our EDA and training
# Exclude 'Project Name' and 'Good Investment'
feature_names = [
    'Initial Cost', 'Discount Rate (%)', 'Duration (Years)', 'Project Type',
    'Market Condition', 'NPV', 'IRR (%)', 'Payback Period (Years)', 'Risk Rating',
    'Cash Flow Year 0', 'Cash Flow Year 1', 'Cash Flow Year 2', 'Cash Flow Year 3',
    'Cash Flow Year 4',
]

# Design the Streamlit app interface
st.title('💰 Capital Investment Predictor')
st.markdown("Use the form below to input your project's financial and qualitative data to predict if it will be a Good Investment.")

## Project Details Input

# Create a container for the input fields
input_data = {}

# Define the columns for the main inputs (e.g., 3 columns)
col1, col2, col3 = st.columns(3)

# Define which features go into which column for better UI organization
main_financial_features = ['Initial Cost', 'Discount Rate (%)', 'Duration (Years)', 'Risk Rating']
project_info_features = ['Project Type', 'Market Condition', 'Payback Period (Years)']
valuation_features = ['NPV', 'IRR (%)']
cash_flow_features = [f'Cash Flow Year {i}' for i in range(5)]

# --- Populate the Columns with Inputs ---

# Column 1: Main Financials
with col1:
    st.header('Key Metrics')
    for feature in main_financial_features:
        if feature == 'Duration (Years)':
            input_data[feature] = st.number_input(f'{feature}', min_value=0, value=5, step=1)
        elif feature == 'Discount Rate (%)':
            input_data[feature] = st.number_input(f'{feature}', min_value=0.0, value=10.0, step=0.1)
        elif feature == 'Risk Rating':
            input_data[feature] = st.number_input(f'{feature} (0.0 to 1.0)', min_value=0.0, max_value=1.0, value=0.5, step=0.01)
        else: # Initial Cost
            input_data[feature] = st.number_input(f'{feature}', min_value=0.0, value=100000.0)

# Column 2: Project Info & Valuation
with col2:
    st.header('Valuation & Info')
    for feature in project_info_features:
        if feature == 'Project Type':
            options = ['Tech', 'Infrastructure', 'Retail', 'Healthcare', 'Manufacturing']
            input_data[feature] = st.selectbox(f'Select {feature}', options)
        elif feature == 'Market Condition':
            options = ['Favorable', 'Unfavorable', 'Neutral']
            input_data[feature] = st.selectbox(f'Select {feature}', options)
        elif feature == 'Payback Period (Years)':
            input_data[feature] = st.number_input(f'{feature}', min_value=0, value=3, step=1)

    # Place NPV and IRR here
    for feature in valuation_features:
        if feature == 'NPV':
            # * CRITICAL CHANGE: Set min_value to None to allow negative numbers *
            input_data[feature] = st.number_input(f'{feature}', value=50000.0, format="%.2f", step=1000.0, min_value=None)
        elif feature == 'IRR (%)':
            # IRR can also be negative
            input_data[feature] = st.number_input(f'{feature}', value=15.0, format="%.2f", step=0.1, min_value=None)

# Column 3: Cash Flows
with col3:
    st.header('Expected Cash Flows')
    for feature in cash_flow_features:
        if feature == 'Cash Flow Year 0':
            # Initial investment is typically negative, but the model likely expects the absolute value
            # Based on how the original code was written, we'll keep min_value=0.0 unless specified otherwise.
            # Assuming 'Initial Cost' covers the initial outflow, and 'Cash Flow Year 0' is an input proxy.
            input_data[feature] = st.number_input(f'{feature}', value=0.0, format="%.2f")
        else:
            # Cash flows can be negative, so allow it
            input_data[feature] = st.number_input(f'{feature}', value=20000.0, format="%.2f", min_value=None)


# --- Prediction Button and Result ---
st.markdown("---")

# Center the button or place it in a dedicated area
col_button, _, _ = st.columns([1, 2, 2])
with col_button:
    predict_button = st.button('🎯 Predict Investment Outcome', use_container_width=True)


# Process user input and make prediction
if predict_button:
    # Validate the data before prediction (Optional but recommended)
    try:
        # Create a DataFrame from the input data
        input_df = pd.DataFrame([input_data])

        # Make a prediction using the loaded pipeline
        prediction = pipeline.predict(input_df)

        # Display the prediction in the main area
        st.subheader('Prediction Result')
        if prediction[0] == 1:
            st.balloons()
            st.success('✅ This project is predicted to be a GOOD INVESTMENT!')
            st.markdown('*The model suggests this investment meets the criteria for a favorable outcome.*')
        else:
            st.error('❌ This project is predicted to be NOT A GOOD INVESTMENT.')
            st.markdown('*The model suggests this investment does not meet the criteria for a favorable outcome.*')
    except Exception as e:
        st.error(f"An error occurred during prediction. Please check your inputs and model integrity. Error: {e}")