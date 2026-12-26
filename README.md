# Project 05 — Titanic Survival Predictor (Streamlit ML Web App)

An interactive, mobile-friendly **Streamlit** web application that deploys the trained **Project 04 Decision Tree Classifier** (`max_depth=4`) to predict Titanic passenger survival probabilities in real time.

> **Educational notice:** This app demonstrates ML model deployment using the public 1912 Titanic historical dataset. It collects no personal data and is not real-world advice.

## Features
- **Cached model loading:** Loads `model.joblib` once via `@st.cache_resource` so slider interactions stay fast.
- **Identical feature order:** Enforces `FEATURES = ["pclass", "sex", "age", "fare"]` between training and inference.
- **Interactive sliders & quick profiles:** Sensible dataset-grounded limits (`age` 0.5–80.0 yrs, `fare` £0–£512.33), horizontal sex radio, ticket class selector, and 4 one-tap sample profiles.
- **Real-time predictions + Predict button:** Displays estimated survival probability (`st.metric`), delta vs. dataset average (`38.4%`), predicted class, leaf sample count, and probability bar.
- **Explainable Decision Path:** Traces every yes/no split the tree took for the current passenger, ending at the leaf node's survival rate and Gini impurity.
- **What-If Comparison & Feature Importance:** Shows how flipping Sex or Ticket Class changes the probability alongside an interactive Altair bar chart of global Gini importances.
- **Honest Metrics & Limitations:** Presents Project 04's hold-out test evaluation (Baseline vs. `max_depth=4` vs. Unconstrained tree), confusion matrix (`TN=105, FP=5, FN=35, TP=34`), and limitations.
- **Friendly Error Handling:** Shows clear messages instead of raw stack traces if `model.joblib` is missing, corrupted, or inputs are invalid.

## Project Structure
```text
titanic-streamlit-app/
├── app.py                   # Interactive Streamlit web application
├── train_and_save.py        # Reproducible Project 04 training & joblib export script
├── model.joblib             # Saved scikit-learn DecisionTreeClassifier (max_depth=4)
├── model_metadata.json      # Feature contract, evaluation metrics & dataset stats
├── requirements.txt         # Pinned Python dependencies for reliable deployment
├── data/
│   └── titanic.csv          # Public 1912 Titanic dataset (891 rows)
├── assets/
│   ├── confusion_matrix.png # Project 04 confusion matrix & baseline chart
│   └── feature_importance.png
└── .streamlit/
    └── config.toml          # Clean light theme matching Project 04 palette
```

## Model Summary (Project 04, Test Set `n = 179`)
| Model | Train Acc | Test Acc | MSE (Hard) | MSE (Prob / Brier) | Survived Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`DummyClassifier`, most frequent) | 61.66% | **61.45%** | 0.3855 | 0.3855 | 0.0% |
| Decision Tree (`max_depth=4`) **[Deployed]** | 83.15% | **77.65%** | **0.2235** | **0.1542** | **49.3%** |
| Unconstrained Tree (`depth=23`, overfit) | 98.17% | 79.89% | 0.2011 | 0.2000 | 72.5% |

- **5-Fold Stratified CV (`X_train`):** `81.32% ± 1.79 pp`
- **Confusion Matrix (`max_depth=4`):** `TN = 105`, `FP = 5`, `FN = 35`, `TP = 34` (Precision `87.2%`, Recall `49.3%`, F1 `0.630`)
- **Feature Importances:** `sex` (`59.9%`), `pclass` (`20.8%`), `fare` (`9.9%`), `age` (`9.4%`)

## Run Locally
```bash
pip install -r requirements.txt
# Optional: regenerate model.joblib and model_metadata.json
python train_and_save.py
# Launch the app
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (Free)
1. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **Create app** → **Yep, I have an app**.
3. Select this repository, branch `main`, and main file path `app.py`.
4. Click **Deploy!** and test the generated public URL on both desktop and mobile.

> **Tip:** If Streamlit Community Cloud uses a different Python/scikit-learn runtime and fails to unpickle `model.joblib`, run `python train_and_save.py` in that environment or loosen exact version pins in `requirements.txt`.

## InternCircle Project 05 Checklist
- [x] Model loads from a saved file (`model.joblib` via `@st.cache_resource` + `joblib.load`)
- [x] Inputs have sensible limits grounded in the Titanic dataset
- [x] Prediction is shown clearly with a metric, progress bar, and educational caption
- [x] Missing files and bad input show friendly messages (no stack traces)
- [x] `requirements.txt` lists every required package (pinned)
- [ ] Deployed on Streamlit Community Cloud with verified public link *(complete after clicking Deploy)*
