# Adult Income Classification — ML + Streamlit Deployment

a.Problem statement: Predict whether an individual's income exceeds $50K/year using the UCI Adult dataset.

b.Dataset description: UCI Adult (files placed in `Dataset/`) https://archive.ics.uci.edu/dataset/2/adult
Predict whether annual income of an individual exceeds $50K/yr based on census data. Also known as "Census Income" dataset.
Extraction was done by Barry Becker from the 1994 Census database.  A set of reasonably clean records was extracted using the following conditions: ((AAGE>16) && (AGI>100) && (AFNLWGT>1)&& (HRSWK>0))

c. Models used: Comparison Table with the evaluation metrics calculated for all the 6  
models as below:  
| **ML Model Name**        | **Accuracy** | **AUC** | **Precision** | **Recall** | **F1 Score** | **MCC** |
| ------------------------ | ------------ | ------- | ------------- | ---------- | ------------ | ------- |
| Logistic Regression      | 0.8558       | 0.9078  | 0.7406        | 0.6173     | 0.6734       | 0.5858  |
| Decision Tree            | 0.8104       | 0.7525  | 0.5993        | 0.6409     | 0.6194       | 0.4938  |
| kNN                      | 0.8366       | 0.8679  | 0.6775        | 0.6135     | 0.6439       | 0.5394  |
| Naive Bayes              | 0.5382       | 0.7495  | 0.3374        | 0.9528     | 0.4983       | 0.3294  |
| Random Forest (Ensemble) | 0.8575       | 0.9068  | 0.7356        | 0.6371     | 0.6828       | 0.5941  |
| XGBoost (Ensemble)       | 0.8767       | 0.9297  | 0.7831        | 0.6747     | 0.7249       | 0.6490  |

| **ML Model Name**        | **Observation about Model Performance**                                                                                                    |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Logistic Regression      | Shows strong overall performance with high AUC and balanced precision and recall, indicating good discrimination ability on the dataset.   |
| Decision Tree            | Provides reasonable accuracy but lower AUC and MCC, suggesting limited generalization and possible overfitting.                            |
| kNN                      | Achieves moderate performance with balanced metrics, but slightly lower recall and F1 score compared to ensemble models.                   |
| Naive Bayes              | Exhibits very high recall but extremely low precision and accuracy, indicating many false positives despite detecting most positive cases. |
| Random Forest (Ensemble) | Performs better than individual models due to ensemble learning, achieving higher accuracy, F1 score, and MCC.                             |
| XGBoost (Ensemble)       | Best performing model overall with the highest accuracy, AUC, F1 score, and MCC, showing excellent predictive capability on the dataset.   |

Streamlit app
https://2025aa05407mlassignment2.streamlit.app/

---------------------------------------------------------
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
