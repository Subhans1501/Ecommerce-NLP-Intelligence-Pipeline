# E-Commerce Customer Reviews Intelligence System
### Natural Language Processing | Topic Modeling | Gradio Deployment

Modern e-commerce platforms receive a massive influx of unstructured customer feedback daily. This project provides an automated Natural Language Processing (NLP) pipeline designed to ingest raw reviews (in both English and Roman Urdu), predict customer sentiment, classify intent, and extract latent business topics for actionable decision-making.

---

# Key Implementation Details

## Data Engineering & Multilingual Preprocessing
Real-world textual data is inherently noisy. A robust preprocessing pipeline was engineered before vectorization:
* **Roman Urdu Normalization**: Integrated a custom dictionary to map informal Roman Urdu slang (e.g., *"kharab"*, *"zabardast"*) to standardized English equivalents.
* **Text Cleansing**: Utilized Regular Expressions (`re`) to strip URLs, numerical digits, and punctuation, followed by lowercasing and stop-word removal.
* **Vectorization**: Transformed cleaned text into numerical matrices using `TfidfVectorizer` to highlight contextually significant words while minimizing the impact of frequent terms.

## Predictive Modeling Architecture
* **Sentiment & Intent Classification**: Deployed **Multinomial Naïve Bayes** models to classify text into Sentiment tiers (Positive, Negative, Neutral) and Intent categories (Complaint, Query, Feedback, Refund).
* **Evaluation Strategy**: Due to inherent class imbalances (e.g., general queries outnumbering complaints), the **F1-Score** was utilized as the primary evaluation metric to ensure a strict balance between Precision and Recall.

## Unsupervised Topic Extraction (NMF)
To automatically discover recurring themes in customer feedback without labeled data, **Non-Negative Matrix Factorization (NMF)** was applied. The algorithm successfully clustered reviews into 5 distinct, interpretable business categories:
1. Product Quality & Material
2. Fit and Size Issues
3. Style & Appearance
4. Delivery & Shipping Experience
5. Overall Satisfaction

## System Deployment
The machine learning pipeline is operationalized via an interactive **Gradio** web interface. The `app.py` script loads the serialized models (`exported.pkl`) to provide real-time, simultaneous predictions for Sentiment, Intent, and Topic on any newly inputted customer text.

---

# How to Run the Web App
1. Clone the repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Run the Gradio application:
```bash
python app.py
```
4. Open the provided localhost link in your browser to interact with the model.

# Technical Toolbox
* **Language:** Python 3

* **Machine Learning & NLP:** Scikit-Learn (MultinomialNB, TfidfVectorizer, NMF)

* **Text Processing:** Regular Expressions (re), Pandas, NumPy

* **Deployment:** Gradio

# Developer Information
* **Developer:** Muhammad Subhan Shahid

* **Affiliation:** National University of Computer and * Emerging Sciences (FAST-NU)
