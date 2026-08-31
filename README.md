# 🧠 ANN — Surat Customer Churn Prediction

> **Artificial Neural Network Classification Project**

## 📌 Overview

This project uses an **Artificial Neural Network (ANN)** to predict whether a customer will **churn** for a Surat DTH/Broadband provider.

The dataset contains **5,000 subscriber records** with numerical, categorical, binary, and deliberately irrelevant features.

**Target:** `churn`  
- `0` → Stayed
- `1` → Churned

---

## 🗂️ Dataset

**File:** `surat_churn_data.csv`

### Features

| Feature | Description |
|---|---|
| `tenure_months` | Customer tenure in months |
| `contract_type` | Prepaid / Postpaid |
| `monthly_bill` | Average monthly bill |
| `avg_data_usage_gb` | Average monthly data usage |
| `complaint_count_6m` | Complaints in the last 6 months |
| `late_payment_count` | Number of late payments |
| `competitor_offer_nearby` | Competitor marketing indicator |
| `festival_discount_availed` | Festival discount indicator |
| `customer_service_calls` | Number of support calls |
| `locality` | Surat locality |
| `lucky_draw_entries` | Deliberate decoy feature |
| `signup_weekday` | Deliberate decoy feature |
| `churn` | **Target variable** |

The dataset is imbalanced, with approximately **82.68% non-churners** and **17.32% churners**.

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

---

## 🔎 Project Workflow

```text
Data Loading
     ↓
Class Balance Analysis
     ↓
Train-Test Split (Stratified)
     ↓
Categorical Encoding
     ↓
Numerical Feature Scaling
     ↓
Baseline ANN
     ↓
Baseline Evaluation
     ↓
Improved ANN
     ↓
Class Weighting
     ↓
Batch Normalization + L2 Regularization
     ↓
Threshold Tuning
     ↓
Final Evaluation
     ↓
Model Comparison
```

---

## 🔤 Preprocessing

### One-Hot Encoding

The categorical features are converted using **One-Hot Encoding**.

```python
OneHotEncoder(
    handle_unknown='ignore',
    drop='first',
    sparse_output=False
)
```

### Feature Scaling

Continuous numerical features are standardized using **StandardScaler**.

The binary features are kept in their original `0/1` form.

### Stratified Split

The data is divided into training and testing sets using a **stratified split** so that the churn/non-churn ratio is maintained.

---

# 🧠 Baseline ANN

The baseline model is a simple feedforward neural network trained without class balancing.

### Architecture

```text
Input
  ↓
Dense(32, ReLU)
  ↓
Dense(16, ReLU)
  ↓
Dense(1, Sigmoid)
  ↓
Churn Probability
```

### Training

- **Optimizer:** Adam
- **Loss:** Binary Cross-Entropy
- **Metric:** Accuracy
- **Batch Size:** 32
- **Epochs:** 50

The baseline provides a reference point for evaluating the improved model.

---

# 🚀 Improved ANN

The improved model addresses the class imbalance and improves model generalization.

### Techniques Used

- **Class Weighting**
- **Batch Normalization**
- **L2 Regularization**

### Architecture

```text
Input
  ↓
Dense(32) + L2
  ↓
Batch Normalization
  ↓
ReLU
  ↓
Dense(16) + L2
  ↓
Batch Normalization
  ↓
ReLU
  ↓
Dense(1, Sigmoid)
```

Class weights are calculated from the training data so that the minority churn class has greater influence during training.

---

# 🎯 Decision Threshold Tuning

The ANN produces a probability rather than a direct class label.

Instead of always using the default **0.5 threshold**, the project evaluates different thresholds using the **Precision-Recall curve**.

The selected threshold is the one that provides the best **F1-score**, giving a balance between precision and recall.

### Why this matters

A lower threshold can identify more potential churners, increasing recall, while a higher threshold can increase precision.

---

# 📊 Evaluation Metrics

The models are evaluated using:

- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**
- **Confusion Matrix**
- **ROC-AUC**

### Important metric

**Recall for the churn class** is particularly important because churners are the minority class.

---

# 📈 Visualizations

The project includes:

- Class distribution plot
- Training vs validation loss
- Precision / Recall / F1 vs decision threshold
- Confusion matrix
- ROC curve

---

# 🕵️ Decoy Features

The dataset intentionally contains two features with no predictive meaning:

```text
lucky_draw_entries
signup_weekday
```

The project examines whether the model can learn to ignore these irrelevant features.

---

# 📋 Model Comparison

The final notebook compares the baseline and improved models using:

```text
Accuracy
Precision
Recall
F1 Score
ROC-AUC
```

This comparison shows how class weighting, Batch Normalization, L2 regularization, and threshold tuning affect churn prediction.

---

## ▶️ Run the Project

### Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

### Project files

```text
ANN_classification_project.ipynb
surat_churn_data.csv
README.md
```

Open the notebook and run the cells sequentially.

---

## 💡 Key Takeaway

This project demonstrates an end-to-end ANN classification workflow for an imbalanced customer-churn problem:

**Explore → Preprocess → Train → Evaluate → Improve → Tune → Compare**
