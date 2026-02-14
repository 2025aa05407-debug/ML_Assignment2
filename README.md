# Adult Income Classification — ML + Streamlit Deployment

Problem: Predict whether an individual's income exceeds $50K/year using the UCI Adult dataset.

Dataset: UCI Adult (files placed in `Dataset/`)

Files in repo:
- `app.py` — Streamlit app
- `model/train_models.py` — training and model saving script
- `model/*.pkl` — saved model pipelines (created after running the training script)
- `model/metrics.csv` — evaluation metrics summary (created by training script)
- `Dataset/` — raw dataset files (`adult.data`, `adult.test`, `adult.names`)
- `requirements.txt` — Python dependencies

Quick start:
1. Create a Python environment and install dependencies:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
pip install -r requirements.txt
```

2. Train models (this will create pickles in `model/` and `model/metrics.csv`):

```bash
python model/train_models.py
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

Streamlit Features:
- Upload a CSV test file (or use the included `Dataset/adult.test`).
- Select a trained model from the dropdown.
- View evaluation metrics table, confusion matrix, and classification report.

Note: Before deploying to Streamlit Community Cloud, ensure model pickles and `metrics.csv` are committed to the repository. Update this README with observations and the comparison table after training.
