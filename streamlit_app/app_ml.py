
"""Streamlit app for single and batch predictions using the trained artifacts.


Run locally:
$ streamlit run streamlit_app/app_ml.py
"""


import streamlit as st
from pathlib import Path
from src.predict_ml import predict_single, predict_batch
import pandas as pd


st.set_page_config(page_title='AI Ticket Sorting', layout='centered')


ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / 'artifacts'


st.title('AI Ticket Sorting — Demo')
st.write('Classify support tickets into categories (Billing, Technical Issue, Account Access, General Inquiry).')


st.sidebar.header('Options')
mode = st.sidebar.radio('Mode', ['Single text', 'Batch CSV'])


if mode == 'Single text':
    text = st.text_area('Paste ticket text here', height=150)
    if st.button('Predict'):
        if not text.strip():
            st.warning('Please enter some text.')
    else:
        res = predict_single(text, artifacts_dir=ARTIFACTS_DIR)
        st.success(f"Prediction: {res['prediction']}")
        if res['confidence'] is not None:
            st.caption(f"Confidence: {res['confidence']:.2f}")


else:
    uploaded = st.file_uploader('Upload CSV (must contain column "text")', type=['csv'])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if 'text' not in df.columns:
            st.error('CSV must contain a "text" column')
        else:
            out_path = ARTIFACTS_DIR / 'batch_predictions.csv'
            df_out = predict_batch(uploaded, out_path, text_col='text', artifacts_dir=ARTIFACTS_DIR)
            st.success('Batch predictions done — download below')
            st.download_button('Download predictions CSV', df_out.to_csv(index=False).encode('utf-8'), file_name='batch_predictions.csv')


st.sidebar.markdown('---')
st.sidebar.write('Artifacts directory:')
st.sidebar.write(str(ARTIFACTS_DIR))