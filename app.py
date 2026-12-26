"""Project 05 — Interactive Titanic Survival ML Web App (Streamlit).

Wraps the trained Project 04 Scikit-Learn DecisionTreeClassifier (max_depth=4)
in a responsive web interface with:
- Cached model loading via @st.cache_resource
- Sensible, dataset-grounded input widgets + one-tap sample profiles
- Real-time prediction output (plus explicit Predict button)
- Per-prediction Decision Tree path explanation & What-If comparison
- Honest Project 04 model metrics, confusion matrix & limitations
- Friendly error handling for missing/corrupt model files or invalid inputs

Note: This app uses historical 1912 Titanic data for educational purposes only.
It does not collect or store any personal data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Keep feature order IDENTICAL between training (Project 04) and inference.
FEATURES = ["pclass", "sex", "age", "fare"]
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"
ASSETS_DIR = BASE_DIR / "assets"

CLASS_LABELS = {
    1: "1st Class — Upper Deck",
    2: "2nd Class — Middle Deck",
    3: "3rd Class — Lower Deck",
}

PRESETS: dict[str, dict[str, Any]] = {
    "1st Class Woman (30)": {"pclass": 1, "sex": "Female", "age": 30.0, "fare": 80.0},
    "2nd Class Child (6)": {"pclass": 2, "sex": "Male", "age": 6.0, "fare": 26.0},
    "3rd Class Man (25)": {"pclass": 3, "sex": "Male", "age": 25.0, "fare": 8.0},
    "Median Passenger": {"pclass": 3, "sex": "Male", "age": 28.5, "fare": 14.5},
}

DEFAULT_METADATA: dict[str, Any] = {
    "features": FEATURES,
    "dataset": {
        "name": "Titanic Passenger Dataset (1912)",
        "total_rows": 891,
        "train_rows": 712,
        "test_rows": 179,
        "overall_survival_rate": 0.3838,
        "missing_age_count": 177,
        "train_age_median": 28.5,
        "train_fare_median": 14.45,
        "age_min": 0.5,
        "age_max": 80.0,
        "fare_min": 0.0,
        "fare_max": 512.33,
        "median_fare_by_class": {"1": 60.29, "2": 14.25, "3": 8.05},
    },
    "metrics": {
        "baseline": {
            "train_accuracy": 0.6166,
            "test_accuracy": 0.6145,
            "mse_hard": 0.3855,
            "mse_prob": 0.3855,
            "survived_recall": 0.0,
        },
        "decision_tree": {
            "train_accuracy": 0.8315,
            "test_accuracy": 0.7765,
            "cv_mean": 0.8132,
            "cv_std": 0.0179,
            "mse_hard": 0.2235,
            "mse_prob": 0.1542,
            "precision": 0.8718,
            "recall": 0.4928,
            "f1": 0.6296,
            "confusion_matrix": {"tn": 105, "fp": 5, "fn": 35, "tp": 34},
        },
        "unconstrained_tree": {
            "depth": 23,
            "n_leaves": 167,
            "train_accuracy": 0.9817,
            "test_accuracy": 0.7989,
            "mse_hard": 0.2011,
            "mse_prob": 0.2000,
            "survived_recall": 0.7246,
        },
    },
    "feature_importances": {
        "pclass": 0.2082,
        "sex": 0.5986,
        "age": 0.0944,
        "fare": 0.0988,
    },
}

st.set_page_config(
    page_title="Titanic Survival Predictor — Project 05",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle, clean custom styling that respects light theme & mobile screens
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .hero-box {
            background: linear-gradient(135deg, #0B3C5D 0%, #0072B2 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
        }
        .hero-box h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .hero-box p {
            margin: 0;
            font-size: 0.96rem;
            color: #E2EEF7;
            line-height: 1.45;
        }
        .verdict-survived {
            background-color: #E6F6F0;
            border-left: 5px solid #009E73;
            color: #064E3B;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 0.9rem;
        }
        .verdict-not-survived {
            background-color: #FDF0EC;
            border-left: 5px solid #D55E00;
            color: #7C2D12;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 0.9rem;
        }
        .step-chip {
            background-color: #F3F6FA;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.45rem;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        .step-leaf {
            background-color: #EBF5FB;
            border: 1px solid #93C5FD;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin-top: 0.5rem;
            font-size: 0.93rem;
        }
        .section-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #4C566A;
            margin-bottom: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str) -> Any:
    """Load the saved scikit-learn model once and cache it across reruns."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            "The saved model file (`model.joblib`) is missing. "
            "Run `python train_and_save.py` to train and export it first."
        )
    model = joblib.load(path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
        raise ValueError(
            "The loaded artifact does not look like a scikit-learn classifier "
            "(missing `predict` / `predict_proba`)."
        )
    if getattr(model, "n_features_in_", None) not in (None, len(FEATURES)):
        raise ValueError(
            f"Expected a model trained on {len(FEATURES)} features {FEATURES}, "
            f"but found {model.n_features_in_} features."
        )
    return model


@st.cache_data(show_spinner=False)
def load_metadata(metadata_path: str) -> tuple[dict[str, Any], bool]:
    """Load model metadata JSON if available; return (metadata, loaded_from_file)."""
    path = Path(metadata_path)
    if not path.exists():
        return DEFAULT_METADATA, False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return DEFAULT_METADATA, False
        return data, True
    except (OSError, json.JSONDecodeError):
        return DEFAULT_METADATA, False


def validate_inputs(
    pclass: Any, sex_label: Any, age: Any, fare: Any
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate user inputs and build a single-row DataFrame in exact FEATURES order."""
    if pclass not in (1, 2, 3):
        return None, "Ticket class must be 1, 2, or 3."
    if sex_label not in ("Female", "Male"):
        return None, "Sex must be either 'Female' or 'Male'."

    try:
        age_val = float(age)
        fare_val = float(fare)
    except (TypeError, ValueError):
        return None, "Age and Fare must be valid numeric values."

    if not math.isfinite(age_val) or not math.isfinite(fare_val):
        return None, "Age and Fare must be finite numbers (not NaN or infinity)."
    if age_val < 0.0 or age_val > 100.0:
        return None, "Please enter an age between 0 and 100 years."
    if fare_val < 0.0 or fare_val > 1000.0:
        return None, "Please enter a fare between £0 and £1,000."

    sex_encoded = 1 if sex_label == "Female" else 0
    row = pd.DataFrame([[int(pclass), sex_encoded, age_val, fare_val]], columns=FEATURES)
    return row, None


def format_feature_value(feat_name: str, val: float) -> str:
    if feat_name == "sex":
        return "Female (1)" if int(round(val)) == 1 else "Male (0)"
    if feat_name == "pclass":
        return f"Class {int(round(val))}"
    if feat_name == "age":
        return f"{val:.1f} yrs"
    if feat_name == "fare":
        return f"£{val:.2f}"
    return f"{val:.2f}"


def explain_decision_path(model: Any, row: pd.DataFrame) -> tuple[list[str], dict[str, Any]]:
    """Return human-readable split rules and leaf info for a single prediction."""
    tree = model.tree_
    values = row[FEATURES].to_numpy(dtype=float)
    node_indicator = model.decision_path(row)
    leaf_id = int(model.apply(row)[0])

    node_indices = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps: list[str] = []
    for step_num, node_id in enumerate(node_indices, start=1):
        if node_id == leaf_id:
            continue
        feat_idx = int(tree.feature[node_id])
        feat_name = FEATURES[feat_idx]
        threshold = float(tree.threshold[node_id])
        actual_val = float(values[0, feat_idx])
        went_left = actual_val <= threshold
        op = "≤" if went_left else ">"

        # Friendly wording for binary sex split
        if feat_name == "sex":
            actual_str = "Female (1)" if actual_val == 1 else "Male (0)"
            branch_str = "Male branch (0)" if went_left else "Female branch (1)"
            steps.append(
                f"**Step {step_num} — Sex:** Passenger is **{actual_str}** "
                f"→ followed the **{branch_str}** (`sex {op} {threshold:.2f}`)."
            )
        elif feat_name == "pclass":
            steps.append(
                f"**Step {step_num} — Ticket Class:** `pclass = {int(actual_val)}` "
                f"**{op} {threshold:.2f}** → {'higher/equal class branch' if went_left else 'lower class branch'}."
            )
        elif feat_name == "age":
            steps.append(
                f"**Step {step_num} — Age:** `{actual_val:.1f} yrs` "
                f"**{op} {threshold:.1f} yrs** → {'younger branch' if went_left else 'older branch'}."
            )
        else:
            steps.append(
                f"**Step {step_num} — Fare:** `£{actual_val:.2f}` "
                f"**{op} £{threshold:.2f}** → {'lower fare branch' if went_left else 'higher fare branch'}."
            )

    # Leaf statistics
    n_samples = int(tree.n_node_samples[leaf_id])
    raw_counts = tree.value[leaf_id][0]
    # Note: scikit-learn >=1.2 may store normalized proportions in tree.value; convert safely
    total_raw = float(np.sum(raw_counts))
    if total_raw <= 0:
        surv_prob = 0.0
    else:
        surv_prob = float(raw_counts[1] / total_raw)
    est_survivors = int(round(surv_prob * n_samples))
    est_non_survivors = n_samples - est_survivors
    gini = float(tree.impurity[leaf_id])

    leaf_info = {
        "leaf_id": leaf_id,
        "samples": n_samples,
        "survivors": est_survivors,
        "non_survivors": est_non_survivors,
        "survival_rate": surv_prob,
        "gini": gini,
    }
    return steps, leaf_info


def init_session_state(meta: dict[str, Any]) -> None:
    ds = meta.get("dataset", DEFAULT_METADATA["dataset"])
    defaults = {
        "pclass": 2,
        "sex": "Female",
        "age": float(ds.get("train_age_median", 28.5)),
        "fare": float(round(ds.get("train_fare_median", 14.45), 1)),
        "last_prediction": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_values: dict[str, Any]) -> None:
    st.session_state["pclass"] = preset_values["pclass"]
    st.session_state["sex"] = preset_values["sex"]
    st.session_state["age"] = preset_values["age"]
    st.session_state["fare"] = preset_values["fare"]


def main() -> None:
    meta, meta_loaded = load_metadata(str(METADATA_PATH))
    ds = meta.get("dataset", DEFAULT_METADATA["dataset"])
    metrics = meta.get("metrics", DEFAULT_METADATA["metrics"])
    init_session_state(meta)

    # Hero Header
    st.markdown(
        """
        <div class="hero-box">
            <h1>🚢 Titanic Survival Predictor</h1>
            <p>
                Interactive ML web app wrapping the <strong>Project 04 Decision Tree Classifier</strong>
                (<code>max_depth=4</code>, trained on 891 historical 1912 Titanic passengers).
                Adjust the passenger profile below to see live survival probability and the exact decision-tree path.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not meta_loaded:
        st.warning(
            "Model metadata file (`model_metadata.json`) was not found; "
            "displaying built-in Project 04 summary values."
        )

    # Load cached model with friendly error handling
    try:
        model = load_model(str(MODEL_PATH))
    except FileNotFoundError as exc:
        st.error(f"**Model file missing:** {exc}")
        st.info(
            "If you are running this locally, execute `python train_and_save.py` "
            "in the project folder, then refresh this page."
        )
        st.stop()
    except Exception as exc:
        st.error(
            "**Could not load the trained model.** The `model.joblib` file may be "
            f"corrupted or built with an incompatible package version. ({type(exc).__name__})"
        )
        st.info(
            "Verify that `requirements.txt` matches the training environment, "
            "or regenerate `model.joblib` using `python train_and_save.py`."
        )
        st.stop()

    # Main responsive two-column layout (stacks cleanly on mobile)
    col_inputs, col_output = st.columns([1.05, 1.0], gap="large")

    with col_inputs:
        st.markdown('<div class="section-label">1. Quick Sample Profiles</div>', unsafe_allow_html=True)
        preset_cols = st.columns(2)
        for idx, (label, values) in enumerate(PRESETS.items()):
            with preset_cols[idx % 2]:
                if st.button(label, key=f"preset_{idx}", width="stretch"):
                    apply_preset(values)
                    st.rerun()

        st.markdown("---")
        st.markdown('<div class="section-label">2. Passenger Details</div>', unsafe_allow_html=True)

        pclass = st.selectbox(
            "Ticket Class (`pclass`)",
            options=[1, 2, 3],
            format_func=lambda c: CLASS_LABELS[c],
            key="pclass",
            help="Socio-economic proxy: 1st = Upper, 2nd = Middle, 3rd = Lower.",
        )

        sex = st.radio(
            "Sex (`sex`)",
            options=["Female", "Male"],
            horizontal=True,
            key="sex",
            help="Encoded as Female = 1, Male = 0 (identical to Project 04 training).",
        )

        age_min = 0.5
        age_max = float(ds.get("age_max", 80.0))
        age = st.slider(
            "Age in years (`age`)",
            min_value=age_min,
            max_value=age_max,
            step=0.5,
            key="age",
            help=(
                f"Training-set median age is {ds.get('train_age_median', 28.5):.1f} yrs. "
                f"Dataset range: {ds.get('age_min', 0.42)}–{age_max:.0f} yrs."
            ),
        )

        median_fares = ds.get("median_fare_by_class", {"1": 60.29, "2": 14.25, "3": 8.05})
        fare_max = float(ds.get("fare_max", 512.33))
        fare = st.slider(
            "Ticket Fare paid in 1912 GBP (`fare`)",
            min_value=0.0,
            max_value=round(fare_max, 2),
            step=0.5,
            format="£%.2f",
            key="fare",
            help=(
                f"Median fare for Class {pclass}: £{median_fares.get(str(pclass), 14.45):.2f}. "
                f"Dataset range: £0.00–£{fare_max:.2f}."
            ),
        )

        ctrl_col1, ctrl_col2 = st.columns([1.2, 1.0])
        with ctrl_col1:
            live_mode = st.toggle(
                "Real-time prediction",
                value=True,
                help="Automatically updates predictions as you move the sliders.",
            )
        with ctrl_col2:
            predict_clicked = st.button("Predict Survival", type="primary", width="stretch")

    # Validate inputs & compute prediction
    input_df, validation_error = validate_inputs(pclass, sex, age, fare)

    with col_output:
        st.markdown('<div class="section-label">3. Prediction Output</div>', unsafe_allow_html=True)

        if validation_error:
            st.error(f"**Invalid input:** {validation_error}")
            st.stop()

        should_predict = live_mode or predict_clicked
        if should_predict:
            try:
                proba = model.predict_proba(input_df)[0]
                survival_chance = float(proba[1])
                predicted_class = int(model.predict(input_df)[0])
                path_steps, leaf_info = explain_decision_path(model, input_df)
                st.session_state["last_prediction"] = {
                    "survival_chance": survival_chance,
                    "predicted_class": predicted_class,
                    "path_steps": path_steps,
                    "leaf_info": leaf_info,
                    "input_df": input_df,
                    "pclass": pclass,
                    "sex": sex,
                    "age": age,
                    "fare": fare,
                }
            except Exception as exc:
                st.error(
                    f"**Prediction failed:** Please check your input values and try again. "
                    f"({type(exc).__name__})"
                )
                st.stop()

        pred = st.session_state["last_prediction"]
        if pred is None:
            st.info("Click **Predict Survival** or enable **Real-time prediction** to view the result.")
            return

        survival_chance = pred["survival_chance"]
        predicted_class = pred["predicted_class"]
        leaf_info = pred["leaf_info"]
        baseline_rate = float(ds.get("overall_survival_rate", 0.3838))
        delta_pp = (survival_chance - baseline_rate) * 100

        if predicted_class == 1:
            st.markdown(
                f'<div class="verdict-survived">✅ Model predicts: SURVIVED '
                f'({survival_chance * 100:.1f}% estimated probability)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="verdict-not-survived">⚠️ Model predicts: DID NOT SURVIVE '
                f'({survival_chance * 100:.1f}% estimated probability)</div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric(
            label="Estimated survival",
            value=f"{survival_chance * 100:.1f}%",
            delta=f"{delta_pp:+.1f} pp vs avg ({baseline_rate * 100:.1f}%)",
        )
        m2.metric(
            label="Predicted class",
            value="Survived" if predicted_class == 1 else "Did not survive",
        )
        m3.metric(
            label="Training leaf size",
            value=f"{leaf_info['samples']} pax",
            help="Number of passengers from the 712-row training split that landed in this exact decision-tree leaf.",
        )

        st.progress(
            min(max(survival_chance, 0.0), 1.0),
            text=f"Survival probability scale: {survival_chance * 100:.1f}% survived / {(1 - survival_chance) * 100:.1f}% did not survive",
        )

        st.caption(
            f"Model summary: A Scikit-Learn `DecisionTreeClassifier` (`max_depth=4`, "
            f"{metrics['decision_tree']['test_accuracy'] * 100:.2f}% test accuracy) trained on "
            f"{ds.get('total_rows', 891)} historical records from the 1912 Titanic disaster. "
            "**Educational example only — describes a historical dataset and is not advice.**"
        )

        st.markdown("**Current model input row (exact training column order):**")
        st.dataframe(pred["input_df"], hide_index=True, width="stretch")

    # Deep-dive tabs below the fold
    st.markdown("---")
    tab_path, tab_whatif, tab_metrics, tab_tech = st.tabs(
        [
            "🌳 Decision Path",
            "⚖️ What-If & Feature Importance",
            "📊 Model Performance & Limitations",
            "🛠️ Technical Details",
        ]
    )

    with tab_path:
        st.subheader("Why did the model make this prediction?")
        st.write(
            "Every prediction from a shallow Decision Tree (`max_depth=4`) is 100% transparent. "
            "Here is the exact sequence of yes/no questions the model asked for this passenger:"
        )
        for step in pred["path_steps"]:
            st.markdown(f'<div class="step-chip">{step}</div>', unsafe_allow_html=True)

        st.markdown(
            f'<div class="step-leaf">'
            f'<strong>🏁 Leaf Node #{leaf_info["leaf_id"]}:</strong> '
            f'Of the <strong>{leaf_info["samples"]}</strong> training passengers who reached this leaf, '
            f'<strong>{leaf_info["survivors"]} survived</strong> and '
            f'<strong>{leaf_info["non_survivors"]} did not survive</strong> '
            f'→ estimated probability <strong>{leaf_info["survival_rate"] * 100:.1f}%</strong> '
            f'(Gini impurity: <code>{leaf_info["gini"]:.3f}</code>).'
            f'</div>',
            unsafe_allow_html=True,
        )

    with tab_whatif:
        left_w, right_w = st.columns([1.15, 1.0], gap="large")
        with left_w:
            st.subheader("What if one feature changed?")
            st.write(
                "Compare your current passenger against changing **only Sex** or **only Ticket Class** "
                "while holding Age and Fare constant:"
            )
            scenarios = []
            for s_label, s_code in [("Female", 1), ("Male", 0)]:
                for c in (1, 2, 3):
                    scen_df = pd.DataFrame(
                        [[c, s_code, pred["age"], pred["fare"]]], columns=FEATURES
                    )
                    p = float(model.predict_proba(scen_df)[0][1])
                    is_current = (s_label == pred["sex"]) and (c == pred["pclass"])
                    scenarios.append(
                        {
                            "Scenario": f"{'★ ' if is_current else ''}{s_label}, Class {c}",
                            "Survival %": round(p * 100, 1),
                            "vs Current (pp)": round((p - survival_chance) * 100, 1),
                            "Outcome": "Survived" if p >= 0.5 else "Did not survive",
                        }
                    )
            st.dataframe(
                pd.DataFrame(scenarios),
                hide_index=True,
                width="stretch",
                column_config={
                    "Survival %": st.column_config.ProgressColumn(
                        "Survival %",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                },
            )
            st.caption("★ marks your currently selected Sex and Ticket Class.")

        with right_w:
            st.subheader("Global Feature Importance")
            st.write("Relative Gini importance learned across the entire training set:")
            fi_map = meta.get("feature_importances", DEFAULT_METADATA["feature_importances"])
            fi_df = (
                pd.DataFrame(
                    [
                        {"Feature": k.capitalize(), "Importance (%)": round(v * 100, 2)}
                        for k, v in fi_map.items()
                    ]
                )
                .sort_values("Importance (%)", ascending=False)
            )
            chart = (
                alt.Chart(fi_df)
                .mark_bar(cornerRadiusEnd=6, size=34)
                .encode(
                    x=alt.X("Importance (%):Q", scale=alt.Scale(domain=[0, 75]), title="Gini Importance (%)"),
                    y=alt.Y("Feature:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.Feature == "Sex",
                        alt.value("#0072B2"),
                        alt.value("#56B4E9"),
                    ),
                    tooltip=["Feature", alt.Tooltip("Importance (%):Q", format=".2f")],
                )
                .properties(height=230)
            )
            text = chart.mark_text(align="left", dx=6, fontWeight="bold", color="#1E293B").encode(
                text=alt.Text("Importance (%):Q", format=".1f")
            )
            st.altair_chart(chart + text, width="stretch")

    with tab_metrics:
        dt_m = metrics["decision_tree"]
        base_m = metrics["baseline"]
        unc_m = metrics["unconstrained_tree"]
        cm = dt_m["confusion_matrix"]

        st.subheader("Project 04 Hold-Out Evaluation (n = 179 unseen passengers)")
        perf_df = pd.DataFrame(
            [
                {
                    "Model": "Baseline (Most Frequent Class)",
                    "Train Acc": f"{base_m['train_accuracy'] * 100:.2f}%",
                    "Test Acc": f"{base_m['test_accuracy'] * 100:.2f}%",
                    "MSE (Hard)": f"{base_m['mse_hard']:.4f}",
                    "MSE (Prob / Brier)": f"{base_m['mse_prob']:.4f}",
                    "Survived Recall": f"{base_m['survived_recall'] * 100:.1f}%",
                },
                {
                    "Model": "Decision Tree (max_depth=4) [Deployed]",
                    "Train Acc": f"{dt_m['train_accuracy'] * 100:.2f}%",
                    "Test Acc": f"{dt_m['test_accuracy'] * 100:.2f}%",
                    "MSE (Hard)": f"{dt_m['mse_hard']:.4f}",
                    "MSE (Prob / Brier)": f"{dt_m['mse_prob']:.4f}",
                    "Survived Recall": f"{dt_m['recall'] * 100:.1f}%",
                },
                {
                    "Model": f"Unconstrained Tree (depth={unc_m['depth']}) [Overfit]",
                    "Train Acc": f"{unc_m['train_accuracy'] * 100:.2f}%",
                    "Test Acc": f"{unc_m['test_accuracy'] * 100:.2f}%",
                    "MSE (Hard)": f"{unc_m['mse_hard']:.4f}",
                    "MSE (Prob / Brier)": f"{unc_m['mse_prob']:.4f}",
                    "Survived Recall": f"{unc_m['survived_recall'] * 100:.1f}%",
                },
            ]
        )
        st.dataframe(perf_df, hide_index=True, width="stretch")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Negatives (TN)", cm["tn"], help="Correctly predicted Did Not Survive")
        c2.metric("False Positives (FP)", cm["fp"], help="Predicted Survived, actually Did Not Survive")
        c3.metric("False Negatives (FN)", cm["fn"], help="Predicted Did Not Survive, actually Survived")
        c4.metric("True Positives (TP)", cm["tp"], help="Correctly predicted Survived")

        st.write(
            f"- **5-Fold Stratified CV (on training set):** `{dt_m['cv_mean'] * 100:.2f}% ± {dt_m['cv_std'] * 100:.2f} pp`  \n"
            f"- **Survivor Precision:** `{dt_m['precision'] * 100:.1f}%` &nbsp;|&nbsp; "
            f"**Recall:** `{dt_m['recall'] * 100:.1f}%` &nbsp;|&nbsp; "
            f"**F1-Score:** `{dt_m['f1']:.3f}`"
        )

        cm_img = ASSETS_DIR / "confusion_matrix.png"
        if cm_img.exists():
            with st.expander("View Project 04 Confusion Matrix & Baseline Comparison Chart"):
                st.image(str(cm_img), caption="Project 04 hold-out test evaluation (n = 179)", width="stretch")

        st.subheader("Honest Limitations")
        st.markdown(
            """
            1. **Small dataset = noisy test split:** Only `891` passengers exist (`179` test rows), so flipping `2` predictions moves test accuracy by `~1.1 pp`.
            2. **Missing ages:** `177` rows (`19.9%`) lacked `age` and were imputed with the leak-free training median (`28.5` yrs), masking group differences.
            3. **Limited features:** Only `pclass`, `sex`, `age`, and `fare` are used (excluding family size, embarkation port, title, and cabin).
            4. **Single-tree variance:** Single decision trees are sensitive to the chosen split/seed; ensembles like Random Forests are generally more stable.
            5. **Historical scope:** Reflects 1912 Titanic evacuation dynamics and does **not** generalize to modern maritime safety.
            """
        )

    with tab_tech:
        st.subheader("Deployment & Validation Details")
        st.markdown(
            f"""
            - **Model artifact:** `model.joblib` (loaded once via `@st.cache_resource`)
            - **Feature order contract:** `{FEATURES}` (`sex`: `male = 0`, `female = 1`)
            - **Input validation:** Rejects non-numeric, `NaN`, infinite, or out-of-range values with friendly UI messages instead of stack traces.
            - **Missing-file guard:** Displays an actionable error message if `model.joblib` is missing or incompatible.
            - **Privacy:** Zero personal data is collected, logged, or stored. All inputs stay in your browser session.
            - **Reproducibility:** Run `python train_and_save.py` to rebuild `model.joblib` and `model_metadata.json` from `data/titanic.csv`.
            """
        )
        versions = meta.get("versions", {})
        if versions:
            st.json({"artifact_versions": versions, "hyperparameters": meta.get("hyperparameters", {})})


if __name__ == "__main__":
    main()
