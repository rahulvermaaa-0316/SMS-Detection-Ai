
import streamlit as st
import joblib
import re

from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SMS Detection AI",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "spam_model.pkl not found in project folder."
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "tfidf_vectorizer.pkl not found in project folder."
        )

    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(VECTORIZER_PATH)

    return model, tfidf


try:
    model, tfidf = load_artifacts()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

custom_stop_words = ENGLISH_STOP_WORDS - {
    "not", "no", "nor", "never"
}


def preprocess_message(message):

    # Lowercase conversion
    message = message.lower()

    # Remove special characters
    message = re.sub(
        r'[^a-z0-9\s]', ' ', message
    )

    # Remove extra spaces
    message = re.sub(
        r'\s+', ' ', message
    ).strip()

    # Tokenization
    tokens = message.split()

    # Stopword removal
    tokens = [
        word for word in tokens
        if word not in custom_stop_words
    ]

    # Convert tokens into text
    return " ".join(tokens)


# ==========================================
# 5. PREMIUM AND RESPONSIVE CSS
# ==========================================

st.html("""
<style>

/* Main background */

.stApp {
    background-color: #F6F7FA;
    color: #17243B;
}

.block-container {
    max-width: 740px;
    padding: 5rem 1.5rem 3rem;
}


/* Header */

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    margin-bottom: 65px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 11px;
}

.brand-icon {
    width: 42px;
    height: 42px;
    flex-shrink: 0;
    background: #17243B;
    color: white;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
}

.brand-name {
    color: #17243B;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: -0.4px;
}

.brand-subtitle {
    color: #788799;
    font-size: 11px;
    margin-top: 3px;
}


/* LinkedIn creator credit */

.creator {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    text-decoration: none !important;
    color: #687589 !important;
    font-size: 12px;
    white-space: nowrap;
    transition: opacity 0.2s ease;
}

.creator:hover {
    opacity: 0.75;
}

.creator strong {
    color: #17243B;
    font-weight: 750;
}

.linkedin {
    width: 25px;
    height: 25px;
    flex-shrink: 0;
    background: #0A66C2;
    color: white;
    border-radius: 6px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    font-weight: 800;
}


/* Main heading */

.eyebrow {
    color: #718C79;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 2px;
    text-align: center;
    margin-bottom: 12px;
}

.main-heading {
    color: #17243B;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.3;
    text-align: center;
    margin-bottom: 10px;
}

.main-description {
    color: #788799;
    font-size: 14px;
    line-height: 1.6;
    text-align: center;
    margin-bottom: 30px;
}


/* Input form */

div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E6EAF0;
    border-radius: 17px;
    padding: 22px;
    box-shadow: 0 8px 28px rgba(23, 36, 59, 0.04);
}


/* Text area */

.stTextArea textarea {
    background: #FAFBFD !important;
    color: #17243B !important;
    border: 1px solid #E0E5ED !important;
    border-radius: 11px !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
}

.stTextArea textarea:focus {
    border-color: #7C9282 !important;
    box-shadow: 0 0 0 1px #7C9282 !important;
}


/* Button */

div[data-testid="stFormSubmitButton"] button {
    background: #17243B !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 47px !important;
    font-size: 14px !important;
    font-weight: 650 !important;
    transition: background 0.2s ease;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #30435F !important;
}


/* Prediction result */

.result-card {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 18px;
    border-radius: 13px;
    margin-top: 24px;
}

.spam-result {
    background: #FFF2EF;
    border: 1px solid #F0D7D0;
}

.safe-result {
    background: #EFF7F0;
    border: 1px solid #D6E8D9;
}

.result-icon {
    font-size: 25px;
}

.result-title {
    font-size: 17px;
    font-weight: 750;
}

.spam-title {
    color: #B94B3B;
}

.safe-title {
    color: #327A4B;
}

.result-description {
    font-size: 12px;
    color: #788799;
    margin-top: 4px;
    line-height: 1.5;
}


/* Footer */

.footer {
    color: #98A1AE;
    text-align: center;
    font-size: 11px;
    line-height: 1.8;
    margin-top: 55px;
}


/* Mobile responsive */

@media (max-width: 600px) {

    .block-container {
        padding: 4.5rem 1rem 2rem !important;
    }

    .topbar {
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 48px;
    }

    .brand-icon {
        width: 36px;
        height: 36px;
        font-size: 18px;
    }

    .brand-name {
        font-size: 15px;
    }

    .brand-subtitle {
        font-size: 10px;
    }

    .creator {
        margin-left: auto;
        gap: 5px;
        font-size: 10px;
    }

    .linkedin {
        width: 22px;
        height: 22px;
        font-size: 13px;
    }

    .main-heading {
        font-size: 25px;
        letter-spacing: -0.6px;
    }

    .main-description {
        font-size: 13px;
        margin-bottom: 24px;
    }

    div[data-testid="stForm"] {
        padding: 16px 13px;
        border-radius: 15px;
    }

    .stTextArea textarea {
        font-size: 16px !important;
    }

    div[data-testid="stFormSubmitButton"] button {
        min-height: 49px !important;
    }

    .result-card {
        padding: 15px;
        gap: 10px;
    }

    .footer {
        margin-top: 42px;
    }
}

</style>
""")


# ==========================================
# 6. HEADER
# ==========================================

st.html("""
<div class="topbar">

    <div class="brand">

        <div class="brand-icon">🛡️</div>

        <div>
            <div class="brand-name">
                SMS DETECTION AI
            </div>

            <div class="brand-subtitle">
                AI-Powered Smart Message Protection
            </div>
        </div>

    </div>

    <a
        class="creator"
        href="https://www.linkedin.com/in/rahulverma0316/"
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Connect with Rahul Verma on LinkedIn"
    >
        Created by <strong>Rahul Verma</strong>
        <span class="linkedin">in</span>
    </a>

</div>

<div class="eyebrow">
    SMART MESSAGE SCREENING
</div>

<div class="main-heading">
    Check Your SMS - Spam or Not?
</div>

<div class="main-description">
    Analyze your message instantly and identify suspicious content.
</div>

""")


# ==========================================
# 7. SMS INPUT FORM
# ==========================================

with st.form("sms_detection_form"):

    user_message = st.text_area(
        "Enter your SMS",
        placeholder="Type or paste your SMS message here...",
        height=135,
        label_visibility="collapsed"
    )

    submitted = st.form_submit_button(
        "Check SMS  →",
        use_container_width=True
    )


# ==========================================
# 8. PREDICTION
# ==========================================

if submitted:

    if not user_message.strip():

        st.warning("Please enter an SMS message.")

    else:

        processed_message = preprocess_message(
            user_message
        )

        if not processed_message:

            st.warning(
                "Please enter a valid text message."
            )

        else:

            # Convert text into TF-IDF features
            message_vector = tfidf.transform(
                [processed_message]
            )

            # Predict SMS category
            prediction = model.predict(
                message_vector
            )[0]

            st.html('<div style="height:10px"></div>')

            # Display result

            if prediction == "Spam":

                st.html("""
                <div class="result-card spam-result">

                    <div class="result-icon">⚠️</div>

                    <div>
                        <div class="result-title spam-title">
                            Spam Detected
                        </div>

                        <div class="result-description">
                            This message has been classified
                            as Spam by the machine learning model.
                        </div>
                    </div>

                </div>
                """)

            else:

                st.html("""
                <div class="result-card safe-result">

                    <div class="result-icon">✓</div>

                    <div>
                        <div class="result-title safe-title">
                            Not Spam
                        </div>

                        <div class="result-description">
                            This message has been classified
                            as a normal message by the model.
                        </div>
                    </div>

                </div>
                """)

            with st.expander("View processed message"):
                st.write(processed_message)


# ==========================================
# 9. FOOTER
# ==========================================

st.html("""
<div class="footer">

    Machine Learning Based SMS Classification

    <br>

    Python · Scikit-learn · Naive Bayes · Streamlit

</div>
""")
