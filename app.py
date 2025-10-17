import os
import json
import numpy as np
from flask import Flask, request, render_template, url_for
import time
import joblib
import json
import numpy as np
import os
import pandas as pd
 

app = Flask(__name__)

# Resolve artifact paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "logistic_model.joblib")
SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
FEATURES_PATH = os.path.join(ARTIFACTS_DIR, "feature_list.json")

# Resolve project root and common paths
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, 'artifacts')
STATIC_DIR = os.path.join(PROJECT_ROOT, 'static')

# Load model, scaler, and feature list
try:
    model = joblib.load(os.path.join(ARTIFACTS_DIR, 'logistic_model.joblib'))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, 'scaler.joblib'))
    with open(os.path.join(ARTIFACTS_DIR, 'feature_list.json'), 'r') as f:
        feature_list = json.load(f)
except Exception:
    model = None
    scaler = None
    feature_list = []

# Determine feature sets
FULL_FEATURES = feature_list  # Full vector expected by the Logistic Regression model
if hasattr(scaler, "feature_names_in_") and getattr(scaler, "feature_names_in_", None) is not None:
    SCALER_FEATURES = list(scaler.feature_names_in_)
else:
    SCALER_FEATURES = FULL_FEATURES

# Preset fields (match form names)
PRESET_FIELDS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]


def load_presets(max_rows: int = 5):
    """Optional: load a few rows from dataset to prefill the form as presets."""
    csv_path = os.path.join(DATA_DIR, 'UCI_Credit_Card.csv')
    if not os.path.exists(csv_path):
        return []
    try:
        df = pd.read_csv(csv_path)
        # Only keep columns that exist in the form; include an id/label helper
        cols_for_form = [
            'LIMIT_BAL','AGE','SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6',
            'BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6',
            'PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6',
            'default.payment.next.month','ID'
        ]
        exist = [c for c in cols_for_form if c in df.columns]
        sample = df[exist].head(max_rows).copy()
        # Build list of dict with helper keys for display
        presets = []
        for _, row in sample.iterrows():
            d = {}
            for c in exist:
                d[c] = row[c]
            d['__id__'] = int(row['ID']) if 'ID' in row and not pd.isna(row['ID']) else _
            if 'default.payment.next.month' in row:
                d['__label__'] = int(row['default.payment.next.month'])
            presets.append(d)
        return presets
    except Exception:
        return []


 


def build_feature_vector(form_data):
    """Build ordered numeric vector exactly matching feature_list order.

    Reads raw values from the HTML form by column name and casts to float.
    This supports both simple numeric/categorical integer features (e.g., SEX, EDUCATION, MARRIAGE)
    and any other numeric features present in feature_list.
    Missing values default to 0.0.
    """

    def _to_float(v, default=0.0):
        try:
            if v is None or v == "":
                return default
            return float(v)
        except Exception:
            return default

    values = []
    for col in FULL_FEATURES:
        # Get form value directly by the feature name
        v = form_data.get(col)
        values.append(_to_float(v, 0.0))

    ordered_full = np.array([values], dtype=float)
    return ordered_full


@app.route('/', methods=['GET', 'POST'])
def home():
    # Support POST on '/': behave like predict
    presets = load_presets()
    if request.method == 'POST':
        return _predict_and_render(presets)
    return render_template('index.html', presets=presets, static_version=str(int(time.time())))


def _predict_and_render(presets):
    prediction_label = None
    default_probability = None

    # Guard: artifacts missing or failed to load
    if model is None or scaler is None or not feature_list:
        return render_template(
            "index.html",
            prediction_label="Model tidak tersedia",
            default_probability=None,
            presets=presets,
            static_version=str(int(time.time())),
        )

    # Build full feature vector (27)
    X_full = build_feature_vector(request.form)

    # If scaler was trained on a subset (e.g., numeric columns), scale only those and merge back
    if SCALER_FEATURES and len(SCALER_FEATURES) > 0:
        # Map indices of scaler features within FULL_FEATURES
        idx_map = [FULL_FEATURES.index(col) for col in SCALER_FEATURES if col in FULL_FEATURES]
        # Extract subset to scale
        X_subset = X_full[:, idx_map]
        X_subset_scaled = scaler.transform(X_subset)
        # Put back scaled values into the full vector
        for j, col_idx in enumerate(idx_map):
            X_full[0, col_idx] = X_subset_scaled[0, j]
    X_scaled_full = X_full

    # Predict
    y_pred = model.predict(X_scaled_full)[0]
    proba = getattr(model, "predict_proba", None)
    if callable(proba):
        proba_vals = model.predict_proba(X_scaled_full)[0]
        # Assuming positive class (default) is labeled as 1
        default_probability = float(proba_vals[1])
    else:
        default_probability = None

    prediction_label = "Berisiko" if int(y_pred) == 1 else "Tidak Berisiko"

    return render_template(
        "index.html",
        prediction_label=prediction_label,
        default_probability=default_probability,
        presets=presets,
        static_version=str(int(time.time())),
    )


if __name__ == "__main__":
    # Local development
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
