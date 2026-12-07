# DNSC4280-Final-Project-
Final project for DNSC 4280 - Machine learning.

# FOMC Hawkish/ Dovish Classifier &amp; Treasury Yield 
### Basic Information
* **Person or organization developing model**:
  * Lauren Kim: lauren.kim1@gwmail.gwu.edu,
  * Kaylyn Phung: kaylyn.phung@gwmail.gwu.edu,

* **Model date**: December, 2026
* **Model version**: 1.0
* **License**: Apache 2.0
* **Model implementation code**: [fomc_sentiment_treasury.ipynb]
* **License**: Apache 2.0 (code). The Trillion Dollar Words training data is licensed CC BY-NC 4.0, so the trained classifier is for non-commercial use only.
* **Model implementation IDE**: Google Colaboratory, Visual Studio Code version 1.146.0 (Universal)

### Intended Use
* **Primary intended uses**: This model provides an example of sentiment analysis using XGBoost time series model.
* **Primary intended users**: Students in GWU's Business Analytics program.
* **Out-of-scope use cases**: Any use beyond an educational example is out of scope.

### Training Data
The project has two models, each with its own training table.

* **Model 1**: Sentence sentiment classifier (one row per FOMC sentence)
Data dictionary:

| Name | Modeling Role | Measurement Level | Description |
|---|---|---|---|
| **label** | Target feature | Nominal | Human-annotated stance of the sentence: 0 = Dovish, 1 = Hawkish, 2 = Neutral |
| **sentence** | Raw input | Text | Original sentence from an FOMC statement, minutes, press conference or speech |
| **text** | Input feature | Text | "sentence" after cleaning (quotes and dashes normalized, footnote markers removed, whitespace collapsed); the source for every feature below |
| **year** | ID | Interval | Year of the source document (1996 to 2022); used for EDA only |
| **index** | ID | Nominal | Row ID from the original labeled dataset; not used in modeling |
| **TF-IDF n-grams** | Input feature (baselines only) | Continuous | Unigram + bigram TF-IDF weights (min_df = 2, max_df = 0.9, sublinear TF), about 10k sparse columns; used by the TF-IDF Logistic Regression and Random Forest |
| **emb_0 ... emb_{d-1}** | Input feature | Continuous | L2-normalized sentence embedding. Intended encoder: all-MiniLM-L6-v2 (384 dims). Sandbox run used spaCy en_core_web_md mean word vectors (300 dims) |
| **hawk_cues** | Input feature | Discrete | Count of hawkish cue phrases (e.g. inflation pressures, tightening, raise, restrictive, upside risks, robust, solid) |
| **dove_cues** | Input feature | Discrete | Count of dovish cue phrases (e.g. accommodative, easing, lower, cut, weak, slack, downside risks, subdued, patient) |
| **policy_up** | Input feature | Discrete | Count of tightening verbs (raise, increase the target, tighten, firm) |
| **policy_dn** | Input feature | Discrete | Count of easing verbs (lower, reduce the target, cut, ease, accommodative) |
| **inflation** | Input feature | Discrete | Count of inflation mentions (inflation, price(s), CPI, PCE) |
| **labor** | Input feature | Discrete | Count of labor-market mentions (employment, unemployment, labor, jobs, payrolls, wages) |
| **growth** | Input feature | Discrete | Count of growth mentions (growth, activity, output, GDP, spending, investment) |
| **negation** | Input feature | Discrete | Count of negation words (not, no, neither, nor, without, less) |
| **uncertain** | Input feature | Discrete | Count of hedging words (uncertain, may, might, could, risks) |
| **net_cue** | Input feature | Discrete | hawk_cues − dove_cues (negative = dovish lean) |
| **net_policy** | Input feature | Discrete | policy_up − policy_dn (negative = easing lean) |
| **n_numbers** | Input feature | Discrete | Count of numeric mentions (optionally followed by "percent" or "%") |

* **Model 2**: Treasury yield reaction model (one row per FOMC statement)
Data dictionary: 
| Name | Modeling Role | Measurement Level | Description |
|---|---|---|---|
| **date** | ID | Interval | Statement release date (2000 to 2026); used to order the time-series splits |
| **target_y2_bp** | Target feature | Continuous | Change in the 2-year Treasury yield (basis points) from the close before the release to the close 1 day after |
| **target_y10_bp** | Target feature | Continuous | Same, for the 10-year Treasury yield |
| **hawk_index** | Input feature | Continuous | Hawkishness index = (hawkish − dovish sentences) / total sentences in the statement, using Model 1's predictions (−1 to 1) |
| **share_hawk** | Input feature | Continuous | Share of statement sentences classified hawkish (0 to 1) |
| **share_dove** | Input feature | Continuous | Share of statement sentences classified dovish (0 to 1) |
| **d_hawk_index** | Input feature | Continuous | Change in hawk_index vs. the previous statement |
| **rate_move** | Input feature | Ordinal | Policy action announced in the statement: 1 = hike, −1 = cut, 0 = no change |
| **mom20_y2_bp, mom20_y10_bp** | Input feature | Continuous | 2Y / 10Y yield change (bp) over the ~20 trading days before the meeting |
| **slope_2s10s** | Input feature | Continuous | 10Y yield − 2Y yield (percentage points) the day before the release |
| **fedfunds_pre** | ID | Continuous | Effective fed funds rate (percent) the day before the release |

### **Sources of training data:**
* Trillion Dollar Words (Shah et al., 2023), GitHub, https://github.com/gtfintechlab/fomc-hawkish-dovish (official split seed 5768)
* FOMC statements, scraped from federalreserve.gov, GitHub, https://github.com/vtasca/fed-statement-scraping (communications.csv, rows where Type = Statement)
FRED, https://fred.stlouisfed.org: DGS2 (2Y yield), DGS10 (10Y yield), DFF (effective fed funds rate), all daily, in percent

### **How training data was divided into training and validation data:** 
* **Model 1:** the official Trillion Dollar Words training file was split with a stratified random 85/15 split (seed 42) into training and validation data. Hyperparameters were tuned with 3-fold stratified cross-validation on the training portion; validation data was used for XGBoost early stopping.
* **Model 2:** time-based splitting rather than random splitting, since this is a time series. Models were evaluated with 5-fold expanding-window cross-validation (TimeSeriesSplit), so each fold trains only on earlier meetings.

### **Number of rows in training and validation data:**
* **Model 1 training rows:** 1,617
* **Model 1 validation rows:** 286
* **Model 2 rows (all folds):** 225 FOMC statements with complete features (2000 to 2026)

### **Test Data**
* **Source of test data:** Trillion Dollar Words, official test file (lab-manual-combine-test-5768.xlsx), https://github.com/gtfintechlab/fomc-hawkish-dovish
* **Number of rows in test data:** 476 (Model 1). Model 2 has no separate test file; its out-of-sample scores come from the expanding-window folds.

### **Model details**
**Columns used as inputs in the final model:** 
* **Model 1 (XGBoost)**: all embedding columns (emb_) plus the 13 financial lexicon features (hawk_cues through n_words). The Random Forest variant also uses the 7 semantic features (sim_, p_*).
* **Model 2:** hawk_index, share_hawk, share_dove, d_hawk_index, rate_move, mom20_*_bp, slope_2s10s, fedfunds_pre.
**Column(s) used as target(s) in the final model: **
* label (Model 1); target_y2_bp and target_y10_bp (Model 2)
* **Type of model:** XGBoost Classifier (Model 1); XGBoost Regressor and Ridge Regression vs. a no-change baseline (Model 2)
* **Software used to implement the model:** Python, xgboost, scikit-learn, pandas, sentence-transformers / spaCy
* **Version of the modeling software:** Tuned with RandomizedSearchCV (25 configurations, 3-fold stratified CV, macro-F1), balanced sample weights, and early stopping (50 rounds) on the validation split. Best configuration from the current run:

```
model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    tree_method="hist",
    n_estimators=339,
    learning_rate=0.0117,
    max_depth=5,
    min_child_weight=7,
    subsample=0.753,
    colsample_bytree=0.540,
    reg_alpha=0.0022,
    reg_lambda=2.648,
    random_state=42,
    eval_metric="mlogloss", early_stopping_rounds=50
)

# Model 2
reg = XGBRegressor(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5,
    random_state=42
)
```
### **Quantitative Analysis**
* Model 1 was assessed with accuracy, macro precision, macro recall, and macro-F1 (the headline metric in Shah et al., 2023). See details below (test set, 476 sentences):

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro-F1 | Train time (s) | Inference (ms / 1k sentences) | Model size (MB) |
|---|---|---|---|---|---|---|---|
| LogReg (TF-IDF) | 0.597 | 0.579 | 0.571 | 0.575 | 1.7 | 1.3 | 0.20 |
| XGBoost (emb+fin, tuned) | 0.580 | 0.555 | 0.551 | 0.553 | 6.2 | 7.7 | 1.94 |
| RandomForest (emb+fin+semantic, tuned) | 0.578 | 0.552 | 0.552 | 0.552 | 12.0 | 609.3 | 21.8 |
| LogReg (emb+fin) | 0.513 | 0.501 | 0.507 | 0.500 | 6.4 | 3.5 | 0.02 |
| RandomForest (TF-IDF) | 0.557 | 0.606 | 0.468 | 0.466 | 5.7 | 413.8 | 49.6 |
| RandomForest (emb+fin) | 0.538 | 0.598 | 0.434 | 0.410 | 5.4 | 288.5 | 25.8 |
| FOMC-RoBERTa | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| FinBERT (fine-tuned) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

| XGBoost CV F1 | XGBoost Test Macro F1 |
|---|---|
| 0.513 | 0.553 |

**XGBoost per-class test results**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Dovish | 0.479 | 0.441 | 0.459 | 127 |
| Hawkish | 0.533 | 0.524 | 0.528 | 124 |
| Neutral | 0.654 | 0.689 | 0.671 | 225 |

**Model 2 was assessed with RMSE, MAE, and directional accuracy, out-of-sample across 5 expanding-window folds (10-year target, monthly data):**

| Model | RMSE | MAE | Directional Accuracy |
|---|---|---|---|
| Naive | 20.57 | 16.01 | n/a |
| Ridge | 21.36 | 16.59 | 0.519 |
| XGBoost | 23.39 | 18.36 | 0.551 |

### **Interaction**
* Neutral performed the strongest (F1 0.67); dovish performed the weakest (F1 0.46)
* The XGBoost model matches the tuned Random Forest at about an eightieth of the inference cost and a tenth of the model size, but performs worse than the TF-IDF Logistic Regression model
* Neither model beats the no-change baseline on RMSE with monthly data on the market task.

### **Further Considerations**
**Software problems:**
* Trillion Dollar Words includes sentences from OFMC statements; some sentences scored for Model 2 were in Model 1’s training data. This can cause the hawkishness index to appear cleaner than it would on new statements
* Model 2 only has 225 meetings; with engineered features, tree models can overfit to noise.
* Yield changes depend on matching release dates to market close. Any errors, including a feature using data after the release, would make the model look predictive when it is not.

