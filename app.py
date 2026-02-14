import streamlit as st
import pandas as pd
import os
import joblib
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(layout='wide', page_title='Adult Income Classifier')

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, 'model')
DATA_DIR = os.path.join(BASE_DIR, 'Dataset')

st.title('Adult Income Classification — Model Demo')

# Load metrics table if available
metrics_path = os.path.join(MODEL_DIR, 'metrics.csv')
if os.path.exists(metrics_path):
    metrics = pd.read_csv(metrics_path)
else:
    metrics = None

# List available model pickles
models = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl')]
models_map = {m.replace('.pkl', ''): os.path.join(MODEL_DIR, m) for m in models}

st.sidebar.header('Options')
uploaded_file = st.sidebar.file_uploader('Upload CSV test file', type=['csv'])
selected_model = st.sidebar.selectbox('Select model', options=[''] + list(models_map.keys()))

st.sidebar.markdown('---')
if os.path.exists(os.path.join(DATA_DIR, 'adult.test')):
    with open(os.path.join(DATA_DIR, 'adult.test'), 'rb') as f:
        st.sidebar.download_button('Download sample test file', f, file_name='adult.test')

if metrics is not None:
    st.subheader('Model comparison')
    st.dataframe(metrics)

# Load test data
def load_test_df(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # fallback to dataset's test file
        test_path = os.path.join(DATA_DIR, 'adult.test')
        if os.path.exists(test_path):
            cols = ['age','workclass','fnlwgt','education','education-num','marital-status',
                    'occupation','relationship','race','sex','capital-gain','capital-loss',
                    'hours-per-week','native-country','income']
            df = pd.read_csv(test_path, names=cols, sep=r",\s*", engine='python', na_values='?')
            df['income'] = df['income'].astype(str).str.replace(r'\\.', '', regex=True).str.strip()
        else:
            df = None
    return df

df = load_test_df(uploaded_file)

if df is None:
    st.info('Upload a CSV test file or place `adult.test` in the Dataset folder to proceed.')
else:
    st.write('Sample of test data:')
    st.dataframe(df.head())

    if selected_model:
        model_path = models_map[selected_model]
        pipe = joblib.load(model_path)
        X = df.drop(columns=['income'], errors='ignore')
        y_true = None
        if 'income' in df.columns:
            y_true = (df['income'].astype(str).str.strip() == '>50K').astype(int)

        y_pred = pipe.predict(X)

        st.subheader(f'Performance — {selected_model}')
        if y_true is not None:
            cm = confusion_matrix(y_true, y_pred)
            st.write('Confusion Matrix:')
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)

            st.write('Classification Report:')
            cr = classification_report(y_true, y_pred, target_names=['<=50K','>50K'], zero_division=0, output_dict=False)
            st.text(cr)
        else:
            st.warning('No ground-truth `income` column found in uploaded data — showing predictions only.')
            st.write(pd.DataFrame({'prediction': y_pred}).head())
