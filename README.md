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

| Name | Modeling Role | Measurement Level| Description|
| ---- | ------------- | ---------------- | ---------- |
| **label** | Target feature | Nominal | Human-annotated stance of the sentence: 0 = Dovish, 1 = Hawkish, 2 = Neutral |
| **sentence** | Raw input | Text | Original sentence from an FOMC statement, minutes, press conference or speech |
| **text** | Input feature | Text | `sentence` after cleaning (quotes and dashes normalized, footnote markers removed, whitespace collapsed); the source for every feature below |
| **year** | ID | Interval | Year of the source document (1996 to 2022); used for EDA only |
| **index, orig_index** | ID | Nominal | Row IDs from the labeled dataset; not used in modeling |
| **TF-IDF n-grams** | Input feature (baselines only) | Continuous | Unigram + bigram TF-IDF weights (min_df = 2, max_df = 0.9, sublinear TF), about 10k sparse columns; used by the TF-IDF Logistic Regression and Random Forest |
| **emb_0 ... emb_{d-1}** | Input feature | Continuous | L2-normalized sentence embedding from `all-MiniLM-L6-v2` (384 dims) |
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
| **n_words** | Input feature | Discrete | Sentence length in words |
| **sim_dove, sim_hawk, sim_neutral** | Input feature (Random Forest only) | Continuous | Cosine similarity (−1 to 1) of the sentence embedding to the average dovish, hawkish and neutral embedding; computed out-of-fold (5-fold) on training data to avoid label leakage |
| **sim_hawk_minus_dove** | Input feature (Random Forest only) | Continuous | sim_hawk − sim_dove (positive = closer to hawkish) |
| **p_dove, p_hawk, p_neutral** | Input feature (Random Forest only) | Continuous | Class probabilities (0 to 1, sum to 1) from a logistic-regression probe on the embeddings; out-of-fold on training data |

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
* Trillion Dollar Words (Shah et al., 2023), Hugging Face, https://huggingface.co/datasets/gtfintechlab/fomc_communication (official train/test split)
* FOMC statements, scraped from federalreserve.gov, GitHub, https://github.com/vtasca/fed-statement-scraping (`communications.csv`, rows where Type = Statement)
* FRED, https://fred.stlouisfed.org: DGS2 (2Y yield), DGS10 (10Y yield), DFF (effective fed funds rate), all daily, in percent

### **How training data was divided into training and validation data:** 
* **Model 1:** the official Trillion Dollar Words training file was split with a stratified random 85/15 split (seed 42) into training and validation data. Hyperparameters were tuned with 3-fold stratified cross-validation on the training portion; validation data was used for XGBoost early stopping.
* **Model 2:** time-based splitting rather than random splitting, since this is a time series. Models were evaluated with 5-fold expanding-window cross-validation (TimeSeriesSplit), so each fold trains only on earlier meetings.

### **Number of rows in training and validation data:**
* **Model 1 training rows:** 1,686
* **Model 1 validation rows:** 298
* **Model 2 rows (all folds):** 226 FOMC statements with complete features (2000 to 2026)

### **Test Data**
* **Source of test data**: Trillion Dollar Words, official test split of `gtfintechlab/fomc_communication`, https://huggingface.co/datasets/gtfintechlab/fomc_communication. The FOMC-RoBERTa replication was trained on the same training split, so these test sentences are unseen by every model.
* **Number of rows in test data**: 496 (Model 1). Model 2 has no separate test file; its out-of-sample scores come from the expanding-window folds.
* **State any differences in columns between training and test data**: The train and test data used as inputs into the final model use the same columns.

### **Model details**
**Columns used as inputs in the final model:** 
* **Model 1 (XGBoost)**: all embedding columns (emb_) plus the 13 financial lexicon features (hawk_cues through n_words). The Random Forest variant also uses the 7 semantic features (sim_, p_*).
* **Model 2:** hawk_index, share_hawk, share_dove, d_hawk_index, rate_move, mom20_*_bp, slope_2s10s, fedfunds_pre.
**Column(s) used as target(s) in the final model: **
* label (Model 1); target_y2_bp and target_y10_bp (Model 2)
* **Type of model:** XGBoost Classifier (Model 1); XGBoost Regressor and Ridge Regression vs. a no-change baseline (Model 2)
* **Software used to implement the model:** Python, xgboost, scikit-learn, pandas, sentence-transformers / spaCy
* **Version of the modeling software:** Tuned with RandomizedSearchCV (25 configurations, 3-fold stratified CV, macro-F1), balanced sample weights, and early stopping (50 rounds) on the validation split. 

### **Quantitative Analysis**
* Model 1 was assessed with accuracy, macro precision, macro recall, and macro-F1 (the headline metric in Shah et al., 2023). See details below (test set, 476 sentences):

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro-F1 | Train time (s) | Inference (ms / 1k sentences) | Model size (MB) |
| ----- | -------- | ----------------- | -------------- | -------- | -------------- | ----------------------------- | --------------- |
| FOMC-RoBERTa (replication, roberta-large) | 0.726 | 0.707 | 0.709 | 0.708 | n/a (inference only) | 37,512* | 1,421 |
| **XGBoost (emb+fin, tuned)** | 0.635 | 0.611 | 0.616 | 0.613 | 4.4 | 3.3 | 2.04 |
| RandomForest (emb+fin+semantic, tuned) | 0.639 | 0.612 | 0.614 | 0.612 | 2.9 | 73.1 | 6.51 |
| FinBERT (fine-tuned, 6 epochs) | 0.627 | 0.598 | 0.599 | 0.598 | 591.4 | 13,087 | 438 |
| LogReg (emb+fin) | 0.589 | 0.563 | 0.565 | 0.563 | 0.07 | 1.4 | 0.02 |
| LogReg (TF-IDF) | 0.579 | 0.555 | 0.555 | 0.555 | 0.11 | 0.6 | 0.21 |
| RandomForest (TF-IDF) | 0.593 | 0.672 | 0.480 | 0.484 | 2.5 | 78.7 | 51.7 |
| RandomForest (emb+fin) | 0.579 | 0.652 | 0.459 | 0.455 | 2.8 | 79.7 | 24.9 |

| XGBoost CV Macro-F1 | XGBoost Test Macro-F1 |
| ------ | -------- |
| 0.587 | 0.613 |

**XGBoost per-class test results**

| Class | Precision | Recall | F1 | Support |
| ----- | --------- | ------ | -- | ------- |
| Dovish | 0.562 | 0.607 | 0.584 | 135 |
| Hawkish | 0.548 | 0.553 | 0.550 | 114 |
| Neutral | 0.723 | 0.688 | 0.705 | 247 |

**Model 2 was assessed with RMSE, MAE, and directional accuracy, out-of-sample across 5 expanding-window folds (10-year target, monthly data):**

| Target | Model | RMSE (bp) | MAE (bp) | Directional Accuracy |
| ------ | ----- | --------- | -------- | -------------------- |
| 2-year | Naive (no change) | 9.28 | 6.47 | n/a |
| 2-year | Ridge | 9.57 | 7.00 | 0.465 |
| 2-year | XGBoost | 10.16 | 7.40 | 0.459 |
| 10-year | Naive (no change) | 10.44 | 7.92 | n/a |
| 10-year | Ridge | 10.86 | 8.07 | 0.546 |
| 10-year | XGBoost | 11.44 | 8.52 | 0.551 |

### **Interpretation:**
* FOMC-RoBERTa is the most accurate model (macro-F1: 0.708)
* XGBoost (0.613) ties the tuned Random Forest (0.612) as the best classical model, and exceeds performance with the FinBERT model (0.598)
* Neutral is the easiest class to classify (F1: 0.71), hawish is the most difficult (F1: 0.55)
* On the market task, both models failed to beat the no-change baseline on RMSE or mAE. Directional accuracy is below 50% for the 2-year yield, and roughly 55% for the 10-year yield.

### **XGBoost vs. Transformer Models (FinBERT, FOMC-RoBERTa)**
* FOMC-RoBERTa is the clear winner
  * Achieved macro-F1 of 0.708, matching the published score of 0.71 on the test split
* XGBoost is the best classical model, tied with Random Forest
  * XGBoost scored 0.613, with Random Forest scoring 0.612. XGBoost obtains this score without the additional semantic features that Random Forest uses.

**Computational comparison:**
* Model size
  * XGBoost is 2.04 MB, about 215 times smaller than FinBERT (438 MB) and 700 times smaller than FOMC-RoBERTa (1,421 MB). Counting the MiniLM encoder it needs (about 91 MB), XGBoost is still about 5 times smaller than FinBERT and 15 times smaller than FOMC-RoBERTa.
* Training time
  * XGBoost took 4.4 s to fit plus 280 s to tune (25 configurations × 3 folds), about 284 s in total on a CPU. FinBERT took 591 s on a GPU for 6 epochs. The full XGBoost pipeline takes about half as long without using a GPU
* Interpretability
  * XGBoost feature importance shows which features matter. Transformer decisions are harder to explain.

**Caveats for this comparison:**
* Unequal hardware
  * The transformers ran on an Apple GPU and the classical models on a CPU. FOMC-RoBERTa's time includes model loading, and XGBoost's inference time excludes embedding.
* Single split
  * All numbers use one train/test split. Differences under about 2 points (XGBoost vs. Random Forest vs. FinBERT) should not be treated as real.

**Conclusion:**
* XGBoost does **not** match FOMC-RoBERTa (9.5 points lower macro-F1), but it **roughly matches** a fine-tuned FinBERT and ties the best Random Forest, while being about 215 times smaller than FinBERT and needing no GPU.
* For building the hawkishness index in Model 2, a CPU model like XGBoost is a reasonable choice. For reading a single new statement as accurately as possible, FOMC-RoBERTa is the better choice.


