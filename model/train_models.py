import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef
import joblib

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Dataset') if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Dataset')) else os.path.join(os.getcwd(), 'Dataset')
TRAIN_FILE = os.path.join(DATA_PATH, 'adult.data')

COLUMN_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num', 'marital-status',
    'occupation', 'relationship', 'race', 'sex', 'capital-gain', 'capital-loss',
    'hours-per-week', 'native-country', 'income'
]

os.makedirs(os.path.join(os.path.dirname(__file__), ''), exist_ok=True)


def load_data(path=TRAIN_FILE):
    df = pd.read_csv(path, names=COLUMN_NAMES, sep=r",\s*", engine='python', na_values='?')
    df = df.dropna(how='all')
    df['income'] = df['income'].astype(str).str.strip()
    return df


    # Correcting income replacement regex
    # Ensure it produces dense arrays

def preprocess_and_train():
    df = load_data()
    X = df.drop('income', axis=1)
    y = (df['income'].str.replace('\\.', '', regex=True).str.strip() == '>50K').astype(int)

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'KNN': KNeighborsClassifier(),
        'NaiveBayes': GaussianNB(),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    results = []
    model_dir = os.path.join(os.path.dirname(__file__), '')

    for name, clf in models.items():
        print(f"Training {name}...")
        pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])
        pipe.fit(X_train, y_train)

        # Predictions
        y_pred = pipe.predict(X_test)
        try:
            y_proba = pipe.predict_proba(X_test)[:, 1]
        except Exception:
            # fallback to decision_function if available
            try:
                y_proba = pipe.decision_function(X_test)
            except Exception:
                y_proba = None

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)

        results.append({
            'Model': name,
            'Accuracy': acc,
            'AUC': auc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'MCC': mcc
        })

        # Save pipeline
        out_path = os.path.join(model_dir, f'{name}.pkl')
        joblib.dump(pipe, out_path)
        print(f"Saved {name} pipeline to {out_path}")

    metrics_df = pd.DataFrame(results)
    metrics_out = os.path.join(model_dir, 'metrics.csv')
    metrics_df.to_csv(metrics_out, index=False)
    print(f"Saved metrics to {metrics_out}")


if __name__ == '__main__':
    preprocess_and_train()
