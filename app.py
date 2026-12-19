
import os
import re
import ipaddress
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from urllib.parse import urlparse
from datetime import datetime
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================================
#  PHISHGUARD AI — CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PhishGuard AI | URL Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "phishing_sample_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "phishing_model.joblib"

FEATURE_COLUMNS = [
    "url_length",
    "hostname_length",
    "path_length",
    "count_dots",
    "count_hyphens",
    "count_at",
    "count_question",
    "count_equal",
    "count_digits",
    "count_subdomains",
    "has_https",
    "has_ip",
    "has_suspicious_word"
]

SUSPICIOUS_WORDS = [
    "login", "verify", "update", "secure", "account",
    "banking", "signin", "confirm", "password",
    "wallet", "free", "bonus", "suspend", "recover"
]


# ============================================================
#  CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101310;
    --panel: #191e19;
    --panel2: #202720;
    --line: #303a30;
    --text: #f1f2e9;
    --muted: #9ca69a;
    --lime: #c8f169;
    --orange: #f0a66a;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-left: 2rem;
    padding-right: 2rem;
}

.brand-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--line);
    padding-bottom: 20px;
    margin-bottom: 55px;
}

.brand {
    font-size: 19px;
    font-weight: 800;
    letter-spacing: -0.7px;
    color: var(--text);
}

.brand span {
    color: var(--lime);
}

.status {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    color: var(--lime);
    border: 1px solid #50623a;
    padding: 7px 12px;
    border-radius: 3px;
    letter-spacing: 1px;
}

.eyebrow {
    color: var(--lime);
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 18px;
}

.hero-title {
    color: var(--text);
    font-size: clamp(42px, 6vw, 76px);
    font-weight: 800;
    line-height: 0.99;
    letter-spacing: -4px;
    margin: 0;
}

.hero-title span {
    color: var(--lime);
}

.hero-description {
    color: var(--muted);
    font-size: 16px;
    line-height: 1.8;
    max-width: 590px;
    margin-top: 22px;
}

.section-label {
    color: var(--lime);
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 1.7px;
    margin-bottom: 12px;
}

.scanner-panel {
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 27px;
    border-radius: 7px;
    margin-top: 34px;
}

.panel-heading {
    color: var(--text);
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 5px;
}

.panel-subheading {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 22px;
}

.result-panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 26px;
    margin-top: 22px;
}

.result-safe {
    border-left: 4px solid var(--lime);
}

.result-danger {
    border-left: 4px solid #f07868;
}

.result-title {
    color: var(--text);
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 7px;
}

.result-description {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
}

.metric-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 17px;
    min-height: 100px;
}

.metric-label {
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

.metric-value {
    color: var(--text);
    font-size: 23px;
    font-weight: 700;
}

.info-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 5px;
    padding: 20px;
    min-height: 145px;
}

.info-number {
    color: var(--lime);
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    margin-bottom: 15px;
}

.info-title {
    color: var(--text);
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 8px;
}

.info-description {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
}

.footer {
    border-top: 1px solid var(--line);
    margin-top: 65px;
    padding-top: 20px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
}

div[data-testid="stTextInput"] input {
    background: #111711;
    color: var(--text);
    border: 1px solid #465146;
    border-radius: 4px;
    min-height: 48px;
}

div[data-testid="stTextInput"] input:focus {
    border-color: var(--lime);
    box-shadow: 0 0 0 1px var(--lime);
}

div[data-testid="stButton"] button {
    border-radius: 4px;
    min-height: 45px;
    font-weight: 700;
    transition: 0.2s ease;
}

div[data-testid="stButton"] button[kind="primary"] {
    background: var(--lime);
    color: #151a12;
    border: 1px solid var(--lime);
}

div[data-testid="stButton"] button[kind="primary"]:hover {
    background: #d9ff87;
    border-color: #d9ff87;
}

div[data-testid="stButton"] button[kind="secondary"] {
    background: transparent;
    color: var(--text);
    border: 1px solid #526052;
}

div[data-testid="stButton"] button[kind="secondary"]:hover {
    border-color: var(--lime);
    color: var(--lime);
}

div[data-testid="stAlert"] {
    border-radius: 4px;
}

hr {
    border-color: var(--line);
    margin-top: 42px;
    margin-bottom: 35px;
}

@media (max-width: 700px) {
    .hero-title {
        letter-spacing: -2px;
    }

    .brand-row {
        margin-bottom: 35px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
#  URL FEATURE EXTRACTION
# ============================================================

def extract_features(url):
    """Extract 13 lexical features from a URL."""

    url = str(url).strip()

    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url

    parsed = urlparse(url)

    hostname = parsed.hostname or ""
    path = parsed.path or ""

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    hostname_parts = hostname.split(".")
    count_subdomains = max(0, len(hostname_parts) - 2)

    lower_url = url.lower()
    has_suspicious_word = int(
        any(word in lower_url for word in SUSPICIOUS_WORDS)
    )

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "count_dots": url.count("."),
        "count_hyphens": url.count("-"),
        "count_at": url.count("@"),
        "count_question": url.count("?"),
        "count_equal": url.count("="),
        "count_digits": sum(char.isdigit() for char in url),
        "count_subdomains": count_subdomains,
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip": has_ip,
        "has_suspicious_word": has_suspicious_word
    }

    return features


# ============================================================
#  DATASET LABEL NORMALISATION
# ============================================================

def normalise_label(value):
    """Convert common dataset labels into binary values."""

    value = str(value).strip().lower()

    phishing_values = {
        "1", "phishing", "malicious", "bad", "yes", "unsafe"
    }

    legitimate_values = {
        "0", "legitimate", "benign", "good", "no", "safe"
    }

    if value in phishing_values:
        return 1

    if value in legitimate_values:
        return 0

    return None


# ============================================================
#  BACKEND MODEL TRAINING
# ============================================================

def train_model(dataset_path):
    """Train and save the Random Forest model."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path.name}. "
            "Place the CSV file in the project folder."
        )

    data = pd.read_csv(dataset_path)

    required_columns = {"url", "label"}

    if not required_columns.issubset(data.columns):
        raise ValueError(
            "Dataset must contain two columns named 'url' and 'label'."
        )

    data = data.dropna(subset=["url", "label"]).copy()

    data["target"] = data["label"].apply(normalise_label)
    data = data.dropna(subset=["target"])

    if data.empty or data["target"].nunique() < 2:
        raise ValueError(
            "The dataset must contain both legitimate and phishing examples."
        )

    data["target"] = data["target"].astype(int)

    feature_data = pd.DataFrame(
        [extract_features(url) for url in data["url"]],
        columns=FEATURE_COLUMNS
    )

    X = feature_data
    y = data["target"]

    # Optional backend evaluation.
    # Skip the split if there are too few examples per class.
    class_counts = y.value_counts()

    if len(data) >= 5 and class_counts.min() >= 2:
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y
            )

            evaluation_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                class_weight="balanced"
            )

            evaluation_model.fit(X_train, y_train)

            predictions = evaluation_model.predict(X_test)
            accuracy = accuracy_score(y_test, predictions)

            print(
                f"[PhishGuard AI] Backend test accuracy: "
                f"{accuracy * 100:.2f}%"
            )

        except ValueError as error:
            print(f"[PhishGuard AI] Evaluation skipped: {error}")

    # Train the final model using the complete dataset.
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("[PhishGuard AI] Model trained and saved successfully.")

    return model


# ============================================================
#  MODEL LOADING
# ============================================================

@st.cache_resource
def load_model(dataset_path_string, dataset_mtime):
    """Load a saved model or train a new one when required."""

    dataset_path = Path(dataset_path_string)

    model_exists = MODEL_PATH.exists()

    # If the dataset is unavailable, use an existing model.
    if not dataset_path.exists():
        if model_exists:
            return joblib.load(MODEL_PATH)

        raise FileNotFoundError(
            "No dataset or saved model was found. "
            "Add phishing_sample_dataset.csv to the project folder."
        )

    # Retrain if no model exists or the dataset is newer.
    should_train = not model_exists

    if model_exists:
        model_mtime = MODEL_PATH.stat().st_mtime

        if dataset_mtime > model_mtime:
            should_train = True

    if should_train:
        return train_model(dataset_path)

    print("[PhishGuard AI] Loading saved model.")

    return joblib.load(MODEL_PATH)


# ============================================================
#  URL VALIDATION
# ============================================================

def validate_url(url):
    """Check whether the input is a usable HTTP/HTTPS URL."""

    url = url.strip()

    if not url:
        return False, "Please enter a website URL."

    if " " in url:
        return False, "A URL cannot contain spaces."

    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url

    try:
        parsed = urlparse(url)

        if parsed.scheme.lower() not in {"http", "https"}:
            return False, "Only HTTP and HTTPS URLs are supported."

        if not parsed.hostname:
            return False, "Please enter a valid website address."

        # Accessing port can raise ValueError for malformed ports.
        _ = parsed.port

        return True, url

    except ValueError:
        return False, "The URL format is invalid."


# ============================================================
#  SESSION STATE AND RESET
# ============================================================

if "url_input" not in st.session_state:
    st.session_state.url_input = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None


def reset_app():
    """Clear the URL, previous prediction and error."""

    st.session_state.url_input = ""
    st.session_state.last_result = None
    st.session_state.last_error = None


# ============================================================
#  LOAD MODEL
# ============================================================

try:
    dataset_mtime = (
        DATASET_PATH.stat().st_mtime
        if DATASET_PATH.exists()
        else 0
    )

    model = load_model(
        str(DATASET_PATH),
        dataset_mtime
    )

    model_ready = True
    model_error = None

except Exception as error:
    model = None
    model_ready = False
    model_error = str(error)


# ============================================================
#  HEADER
# ============================================================

st.markdown("""
<div class="brand-row">
    <div class="brand">PHISH<span>GUARD</span> / AI</div>
    <div class="status">● SECURITY SCANNER</div>
</div>

<div class="eyebrow">WEB THREAT INTELLIGENCE / 001</div>

<div class="hero-title">
    Don't trust<br>
    the <span>link.</span>
</div>

<div class="hero-description">
    A machine-learning powered URL inspection tool.
    Analyse suspicious website addresses and identify
    patterns commonly associated with phishing attacks.
</div>
""", unsafe_allow_html=True)


# ============================================================
#  MODEL STATUS
# ============================================================

if model_ready:
    st.caption("● Detection engine ready")
else:
    st.error(
        "The detection engine could not be loaded. "
        "Check the dataset and model setup below."
    )
    st.code(model_error or "Unknown model error")


# ============================================================
#  SCANNER PANEL
# ============================================================

st.markdown("""
<div class="scanner-panel">
    <div class="section-label">01 / URL INSPECTION</div>
    <div class="panel-heading">Inspect a website address</div>
    <div class="panel-subheading">
        Enter the complete URL you want to analyse.
        No website is opened by this tool.
    </div>
</div>
""", unsafe_allow_html=True)

url = st.text_input(
    "Website URL",
    key="url_input",
    placeholder="https://example.com/login",
    label_visibility="collapsed"
)

col_analyse, col_reset, col_space = st.columns([1.2, 0.8, 3])

with col_analyse:
    analyse_clicked = st.button(
        "↗  Analyse URL",
        type="primary",
        use_container_width=True,
        disabled=not model_ready
    )

with col_reset:
    st.button(
        "↺  Reset",
        type="secondary",
        use_container_width=True,
        on_click=reset_app
    )


# ============================================================
#  PREDICTION
# ============================================================

if analyse_clicked:

    st.session_state.last_result = None
    st.session_state.last_error = None

    is_valid, validation_result = validate_url(url)

    if not is_valid:
        st.session_state.last_error = validation_result

    else:
        try:
            clean_url = validation_result

            feature_values = extract_features(clean_url)

            input_features = pd.DataFrame(
                [feature_values],
                columns=FEATURE_COLUMNS
            )

            prediction = int(model.predict(input_features)[0])

            probabilities = model.predict_proba(input_features)[0]

            predicted_class_index = list(model.classes_).index(prediction)

            confidence = float(
                probabilities[predicted_class_index]
            ) * 100

            st.session_state.last_result = {
                "url": clean_url,
                "prediction": prediction,
                "confidence": confidence,
                "features": feature_values,
                "timestamp": datetime.now().strftime("%d %b %Y, %H:%M:%S")
            }

        except Exception as error:
            st.session_state.last_error = (
                f"Unable to analyse this URL: {error}"
            )


# ============================================================
#  DISPLAY ERRORS
# ============================================================

if st.session_state.last_error:
    st.error(st.session_state.last_error)


# ============================================================
#  DISPLAY RESULT
# ============================================================

result = st.session_state.last_result

if result:

    st.markdown("---")

    st.markdown(
        '<div class="section-label">02 / SCAN RESULTS</div>',
        unsafe_allow_html=True
    )

    if result["prediction"] == 1:

        st.markdown("""
        <div class="result-panel result-danger">
            <div class="section-label">THREAT DETECTED</div>
            <div class="result-title">Potential phishing URL</div>
            <div class="result-description">
                The model identified patterns associated with
                phishing websites. Avoid entering passwords,
                payment information or personal details on this site.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-panel result-safe">
            <div class="section-label">NO PHISHING PATTERN DETECTED</div>
            <div class="result-title">No threat pattern identified</div>
            <div class="result-description">
                The model classified this URL as legitimate.
                This does not guarantee that the website is safe.
                Continue to verify the website before sharing information.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MODEL CONFIDENCE</div>
            <div class="metric-value">{result["confidence"]:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with metric2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">URL LENGTH</div>
            <div class="metric-value">{len(result["url"])}</div>
        </div>
        """, unsafe_allow_html=True)

    with metric3:
        https_status = (
            "HTTPS" if result["features"]["has_https"] else "HTTP"
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">CONNECTION TYPE</div>
            <div class="metric-value">{https_status}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("**Scanned address**")
    st.code(result["url"], language=None)

    with st.expander("View technical inspection details"):
        st.write("Extracted URL features used by the model:")

        feature_table = pd.DataFrame(
            list(result["features"].items()),
            columns=["Feature", "Value"]
        )

        st.dataframe(
            feature_table,
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Scan completed: {result['timestamp']}")


# ============================================================
#  ABOUT SECTION
# ============================================================

st.markdown("---")

st.markdown("""
<div class="section-label">03 / HOW IT WORKS</div>
<div class="panel-heading">Behind the inspection</div>
<div class="panel-subheading">
    A lightweight machine-learning workflow built for URL analysis.
</div>
""", unsafe_allow_html=True)

info1, info2, info3 = st.columns(3)

with info1:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">01 / EXTRACT</div>
        <div class="info-title">URL intelligence</div>
        <div class="info-description">
            The application examines URL structure, hostname,
            symbols, digits, subdomains and suspicious keywords.
        </div>
    </div>
    """, unsafe_allow_html=True)

with info2:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">02 / CLASSIFY</div>
        <div class="info-title">Random Forest</div>
        <div class="info-description">
            A trained machine-learning model evaluates the
            extracted features and predicts the URL category.
        </div>
    </div>
    """, unsafe_allow_html=True)

with info3:
    st.markdown("""
    <div class="info-card">
        <div class="info-number">03 / REPORT</div>
        <div class="info-title">Clear results</div>
        <div class="info-description">
            The interface presents the classification,
            model confidence and technical feature details.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
#  FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    PHISHGUARD AI &nbsp; / &nbsp; MACHINE LEARNING SECURITY
    <br><br>
    BUILT WITH PYTHON · STREAMLIT · SCIKIT-LEARN
    <br><br>
    FOR EDUCATIONAL AND RESEARCH PURPOSES
</div>
""", unsafe_allow_html=True)
