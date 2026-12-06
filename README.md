# SMS Detection AI

A beginner-friendly Machine Learning project that classifies SMS text messages as **Spam** or **Not Spam** using **TF-IDF** and **Multinomial Naive Bayes**. A simple, responsive web interface is built with **Streamlit**.

> **Project by:** Rahul Verma  
> **LinkedIn:** https://www.linkedin.com/in/rahulverma0316/

**Live demo:** Add your Streamlit Community Cloud URL here after deployment.

---

## 1. Project Overview

Spam messages can contain unwanted promotions, misleading prize claims, or suspicious links. This project explores how a supervised Machine Learning model can learn patterns from labelled SMS examples and classify a new message.

The user enters an SMS in the web app. The application applies the same text-preprocessing steps used during model training, converts the text into TF-IDF features, and passes those features to the trained Naive Bayes classifier.

**Input:** SMS message text  
**Output:** `Spam` or `Not Spam`  
**ML task:** Supervised binary classification

## 2. Main Features

- Classifies an SMS as Spam or Not Spam.
- Cleans user input using the training-time preprocessing rules.
- Uses a saved TF-IDF vectorizer and trained Naive Bayes model for inference.
- Displays the prediction in a simple Streamlit interface.
- Includes basic validation for empty or unusable input.
- Provides a responsive, minimal UI with a LinkedIn profile link.

## 3. Dataset

The project uses the **SMS Spam Collection** dataset from the UCI Machine Learning Repository:

- Dataset: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Original records loaded: **5,572**
- Original columns: `label` and `message`
- Original labels: `ham` and `spam`

For this project, `ham` was renamed to `Not Spam` for readability. Exact duplicate rows were removed before the modelling workflow.

| Dataset check | Result |
|---|---:|
| Original records | 5,572 |
| Duplicate rows removed | 403 |
| Cleaned records | 5,169 |
| Missing values | 0 |
| Empty messages | 0 |
| Not Spam | 4,516 |
| Spam | 653 |

The cleaned dataset is imbalanced: approximately **87.37% Not Spam** and **12.63% Spam**. This is why the project evaluates Precision, Recall, and F1-score in addition to Accuracy.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Main programming language |
| Pandas | Dataset loading and analysis in the notebook |
| NumPy | Numerical operations / supporting dependency |
| Matplotlib | EDA charts and confusion-matrix visualization |
| Scikit-learn | TF-IDF, train-test split, Naive Bayes, and evaluation metrics |
| NLTK | Stemming and Lemmatization experiments during learning |
| Joblib | Saving and loading trained ML objects |
| Streamlit | Web application UI |
| Jupyter Notebook | Experimentation, EDA, preprocessing, training, and evaluation |

### Tested environment versions

The local environment used for this project reported these versions:

| Package | Version |
|---|---:|
| Python | 3.13.15 |
| Streamlit | 1.66.1 |
| Scikit-learn | 1.9.1 |
| NumPy | 2.5.3 |
| SciPy | 1.18.1 |
| Joblib | 1.6.0 |

The `requirements.txt` file pins the app runtime dependencies. The deployed app does not need the original CSV dataset because the trained model and vectorizer are saved as artifacts.

## 5. Project Structure

```text
sms-detection-ai/
│
├── app.py                      # Streamlit web application
├── spam_model.pkl              # Trained Multinomial Naive Bayes model
├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
├── requirements.txt            # Pinned application dependencies
├── Spam Detection.ipynb        # Data analysis and ML development notebook
└── README.md                   # Project documentation
```

For local model training, keep the `SMSSpamCollection` dataset file in the location expected by the notebook. It is not required by `app.py` for prediction.

## 6. End-to-End Workflow

### Phase A — Requirements and Planning

1. Defined the problem: identify whether a user-provided SMS is Spam or Not Spam.
2. Chose a supervised binary-classification approach because the dataset contains labelled examples.
3. Selected Python, Pandas, Scikit-learn, TF-IDF, Multinomial Naive Bayes, and Streamlit.

### Phase B — Data Loading and Cleaning

1. Loaded the tab-separated dataset with Pandas.
2. Assigned the columns `labels` and `message`.
3. Checked the dataset shape and information.
4. Found and removed **403 exact duplicate rows** using `drop_duplicates()`.
5. Checked missing values and empty messages; both checks returned zero.
6. Renamed `ham` to `Not Spam` and kept `spam` as `Spam`.

### Phase C — Exploratory Data Analysis (EDA)

The notebook explored:

- Spam vs Not Spam class distribution using a bar chart.
- Message length using character counts and grouped descriptive statistics.
- Message-length distribution using a box plot.
- Frequent words in Spam and Not Spam messages.
- Normalized word frequency per 1,000 words to compare categories with different corpus sizes.

Some observations from this dataset:

| Statistic | Not Spam | Spam |
|---|---:|---:|
| Message count | 4,516 | 653 |
| Mean message length | 70.91 characters | 137.70 characters |
| Median message length | 53 characters | 148 characters |

Words such as `free`, `txt`, `claim`, `prize`, and `cash` appeared frequently in the Spam corpus. These are dataset-level patterns, not universal rules for identifying fraud.

### Phase D — Text Preprocessing

The notebook applied these operations:

1. **Lowercase conversion** — makes text casing consistent.
2. **Special-character cleanup** — removes punctuation and symbols while preserving letters, digits, and whitespace.
3. **Whitespace normalization** — replaces repeated spaces with one space and trims the ends.
4. **Tokenization** — splits each message into word tokens.
5. **Stopword removal** — removes common English stopwords while preserving `not`, `no`, `nor`, and `never`.
6. **Joining tokens** — joins the filtered tokens back into a text string for vectorization.

Stemming and Lemmatization were also explored separately to understand the concepts. They were **not** used in the final model pipeline.

### Phase E — Feature Preparation and Model Training

1. Defined `X` as the processed SMS text and `y` as the Spam/Not Spam label.
2. Split the cleaned data into **80% training (4,135 messages)** and **20% testing (1,034 messages)** using `stratify=y` and `random_state=42`.
3. Fitted `TfidfVectorizer` on training text and transformed the test text with the fitted vectorizer.
4. The initial training TF-IDF matrix had **7,415 features**.
5. Trained a `MultinomialNB` classifier.

**Why TF-IDF?** A text classifier needs numerical input. TF-IDF represents each document using word-based numerical weights. The vectorizer is fitted on training data only; test data is transformed with the already-fitted vectorizer to avoid vocabulary/IDF leakage.

**Why Multinomial Naive Bayes?** It is a lightweight probabilistic classifier commonly used for text-classification tasks and accepts non-negative TF-IDF features.

### Phase F — Baseline Evaluation

The initial `MultinomialNB()` model used the default `alpha=1.0`.

| Metric | Initial test result |
|---|---:|
| Accuracy | 96.71% |
| Spam Precision | 100.00% |
| Spam Recall | 74.05% |
| Spam F1-score | 85.09% |
| Spam messages missed (False Negatives) | 34 |

The baseline had high Spam Precision but missed 34 actual Spam messages. The improvement goal was to increase Spam Recall while keeping Precision useful.

### Phase G — Validation and Alpha Tuning

The original training portion (4,135 messages) was split again into:

- New training subset: **3,308 messages**
- Validation subset: **827 messages**

A fresh TF-IDF vectorizer was fitted only on the 3,308-message subset. The validation messages were transformed using that fitted vectorizer.

The following `alpha` values were tested for Multinomial Naive Bayes:

| Alpha | Spam Precision | Spam Recall | Spam F1-score |
|---:|---:|---:|---:|
| 0.01 | 94.74% | 86.54% | 90.45% |
| **0.10** | **96.77%** | **86.54%** | **91.37%** |
| 0.50 | 98.65% | 70.19% | 82.02% |
| 1.00 | 100.00% | 59.62% | 74.70% |
| 2.00 | 100.00% | 41.35% | 58.50% |
| 5.00 | 100.00% | 4.81% | 9.17% |
| 10.00 | 0.00% | 0.00% | 0.00% |

**Selected alpha: `0.1`.** It achieved the highest validation F1-score (91.37%) and tied for the highest validation Recall (86.54%), while having better Precision than alpha 0.01.

### Phase H — Final Training and Test Evaluation

After selecting alpha on validation data:

1. Created a fresh TF-IDF vectorizer.
2. Fitted it on all 4,135 training messages.
3. Transformed the 1,034 test messages using that fitted vectorizer.
4. Trained the final `MultinomialNB(alpha=0.1)` model on all 4,135 training messages.
5. Evaluated the final model on the test split.

**Final test results:**

| Metric | Not Spam | Spam |
|---|---:|---:|
| Precision | 98% | 97% |
| Recall | 100% | 89% |
| F1-score | 99% | 92% |
| Support | 903 | 131 |

- Overall test accuracy: **98.16%**
- Spam Precision: **96.67%**
- Spam Recall: **88.55%**
- Spam F1-score: **92.43%**

Final confusion matrix (rows = actual class, columns = predicted class; order: Not Spam, Spam):

```text
                 Predicted
                 Not Spam   Spam
Actual Not Spam     899       4
Actual Spam          15     116
```

Compared with the baseline, Spam Recall increased from **74.05% to 88.55%** on the reported test split, and missed Spam messages decreased from **34 to 15**. The final model also produced 4 False Positives.

### Phase I — Custom Prediction and Model Saving

For a new SMS, the app follows the same steps used during training:

1. Preprocess the user message.
2. Call the saved TF-IDF vectorizer's `transform()` method.
3. Call the saved model's `predict()` method.
4. Display `Spam` or `Not Spam`.

The trained objects were saved using Joblib:

- `spam_model.pkl` — fitted Multinomial Naive Bayes model.
- `tfidf_vectorizer.pkl` — fitted TF-IDF vocabulary and IDF information.

Both files are required for consistent inference. Do not fit a new vectorizer on each user message.

## 7. Application Architecture

```mermaid
flowchart TD
    A[User enters SMS] --> B[Text preprocessing]
    B --> C[Saved TF-IDF vectorizer]
    C --> D[Multinomial Naive Bayes model]
    D --> E{Prediction}
    E -->|Spam| F[Display Spam]
    E -->|Not Spam| G[Display Not Spam]
```

## 8. Run the Project Locally

### Prerequisites

- Python 3.13
- The project files listed above

### Setup

On Windows, open a terminal in the project directory:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Start the web application

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open it in a browser to use the application.

### Notebook dependencies

The notebook also uses Pandas and Matplotlib for data analysis. NLTK was installed for the optional Stemming/Lemmatization learning exercises. Install them if you want to rerun the complete notebook:

```bash
python -m pip install pandas matplotlib nltk jupyter ipykernel
```

## 9. Deployment

The app can be deployed using Streamlit Community Cloud:

1. Push `app.py`, both `.pkl` files, `requirements.txt`, and `README.md` to a GitHub repository.
2. Open https://share.streamlit.io/ and connect GitHub.
3. Create an app from the repository's `main` branch.
4. Set the main file path to `app.py` and select Python 3.13.
5. Deploy and add the generated public URL to the Live Demo section above.

The deployed application does not need the original SMS dataset or the local `.venv` folder.

## 10. Limitations and Future Improvements

- The model was trained on one labelled SMS dataset; performance may differ on newer messages, other languages, slang, or patterns from unseen spam campaigns.
- A Spam/Not Spam prediction is a model estimate, not proof that a message is safe or fraudulent.
- The current preprocessing removes punctuation. For example, contractions such as `don't` can become `don t`; this can be improved with a more careful text-normalization function.
- The dataset is imbalanced, so Recall, Precision, F1-score, and the confusion matrix are important alongside Accuracy.
- The reported final test split had already been inspected for the baseline model before tuning. Therefore, the final result is useful for this project iteration but is not a completely untouched independent benchmark. A fresh external test set or nested cross-validation would provide a stricter estimate of generalization.
- Future improvements could include broader datasets, better contraction/URL handling, cross-validation, threshold analysis, and more model comparisons.

## 11. Important Interview Questions and Answers

### Q1. What problem does this project solve?
It classifies SMS text as Spam or Not Spam using a supervised Machine Learning model.

### Q2. Why is this Supervised Learning?
Because the training dataset contains input messages along with their correct labels (`Spam` or `Not Spam`).

### Q3. Why is this a Classification problem?
Because the model predicts one of two discrete categories rather than a continuous numeric value.

### Q4. What is the difference between a feature and a target?
A feature is the input used by the model. Here, the processed SMS text is `X`. The target is the label to predict, stored in `y`.

### Q5. Why did you remove duplicate rows?
Exact duplicates can over-represent repeated examples and may cause the model to give those examples extra influence. Removing exact duplicates also reduces the risk of identical rows appearing across splits.

### Q6. What is class imbalance?
It means the classes have different numbers of examples. Here, Not Spam is about 87.37% and Spam is about 12.63% of the cleaned dataset.

### Q7. What is EDA?
Exploratory Data Analysis is the process of examining data with summaries and visualizations to understand distributions, patterns, and possible issues before modelling.

### Q8. What is tokenization?
Tokenization splits a text message into smaller units, such as words or tokens.

### Q9. What is stopword removal?
It removes selected common words that may contribute limited information for a particular task. In this project, `not`, `no`, `nor`, and `never` were deliberately kept to preserve negation.

### Q10. What is the difference between stemming and lemmatization?
Stemming heuristically strips word endings and may produce a non-dictionary root (for example, `studies` to `studi`). Lemmatization aims to return a dictionary base form (for example, `studies` to `study`). Both were explored but not used in the final model pipeline.

### Q11. What is TF-IDF?
TF-IDF stands for Term Frequency–Inverse Document Frequency. It converts text into numerical feature weights based on a term's frequency in a document and how common the term is across the document collection.

### Q12. Why do you use `fit_transform()` on training data and `transform()` on test data?
`fit_transform()` learns the vocabulary and IDF weights from training text and converts it. `transform()` applies those learned values to new text without learning from the test set. This helps prevent data leakage.

### Q13. Why did you choose Multinomial Naive Bayes?
It is a lightweight probabilistic classifier commonly used for text classification and supports non-negative TF-IDF feature values.

### Q14. What is the alpha parameter?
Alpha is the smoothing parameter in Multinomial Naive Bayes. Smoothing helps avoid zero-probability issues for features that were not observed in a class during training.

### Q15. Why did you use validation data?
Validation data was used to compare alpha values and select a configuration. The final test split was kept separate from the alpha-tuning loop.

### Q16. Why was alpha 0.1 selected?
It achieved the highest validation F1-score (91.37%) and tied for the highest validation Spam Recall (86.54%), while giving better Precision than alpha 0.01.

### Q17. What is Precision?
For the Spam class, Precision is the proportion of messages predicted as Spam that were actually Spam. It helps describe false alarms.

### Q18. What is Recall?
For the Spam class, Recall is the proportion of all actual Spam messages that the model successfully detected. It helps describe missed Spam messages.

### Q19. What is F1-score?
F1-score is the harmonic mean of Precision and Recall. It is useful when both metrics matter, especially with imbalanced classes.

### Q20. What is a False Positive?
A genuine Not Spam message incorrectly predicted as Spam.

### Q21. What is a False Negative?
An actual Spam message incorrectly predicted as Not Spam.

### Q22. Why is Recall important in this project?
A low Spam Recall means many Spam messages are missed. The tuning objective was to improve Spam Recall while keeping Precision useful.

### Q23. Why preprocess a new user message?
The inference input must follow the same text-cleaning rules used during training so that its features are represented consistently.

### Q24. Why save both the model and vectorizer?
The model makes predictions from numerical features. The fitted vectorizer converts raw text using the vocabulary and IDF values learned during training. Both are needed for consistent predictions.

### Q25. What is a `.pkl` file?
It is a serialized Python object file. In this project, Joblib saves the fitted model and vectorizer so they can be loaded later without retraining. Only load trusted pickle/joblib files.

### Q26. What is Streamlit used for?
Streamlit provides the web interface where a user enters an SMS and sees the model's prediction.

### Q27. What is generalization?
Generalization is a model's ability to make useful predictions on new, unseen data rather than only on its training examples.

## 12. Short Project Explanation for Interviews

"I built an SMS Spam Detection application using Python and supervised Machine Learning. I used the UCI SMS Spam Collection dataset, performed data cleaning and exploratory analysis, and prepared the message text with lowercase conversion, special-character cleanup, tokenization, and stopword removal. I converted the text into numerical features using TF-IDF and trained a Multinomial Naive Bayes classifier. I used a validation split to tune the alpha parameter and selected 0.1 based on validation Precision, Recall, and F1-score. The final model achieved 98.16% accuracy and 88.55% Spam Recall on the reported test split. I saved the trained model and vectorizer with Joblib and connected them to a Streamlit application for custom SMS prediction."

---

## Author

**Rahul Verma**  
LinkedIn: https://www.linkedin.com/in/rahulverma0316/
