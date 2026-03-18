# 🌿 ArvyaX ML Assignment — Emotion-Aware Decision System

## 📌 Overview

This project builds an end-to-end machine learning system that goes beyond prediction.
It understands user emotional states from noisy inputs and recommends meaningful actions.

The system performs:

- Emotional state prediction
- Intensity prediction (1–5)
- Decision making (what to do + when to do)
- Uncertainty estimation

---

## 🧠 Problem Statement

User reflections are:

- Short and vague
- Noisy and inconsistent
- Often contradictory

The goal is to design a system that:
**understands → reasons → guides**

---

## ⚙️ Approach

### 1. Data Preprocessing

- Missing values:
  - Numerical → filled with median
  - Categorical → filled with "unknown"
  - Text → filled with empty string

### 2. Feature Engineering

- Text: TF-IDF (max_features=500)
- Categorical: Label Encoding
- Metadata:
  - sleep_hours
  - stress_level
  - energy_level
  - time_of_day
  - etc.

---

## 🤖 Models Used

### Emotional State → Classification

- Model: Random Forest Classifier

### Intensity → Regression

- Model: Random Forest Regressor

### Why Random Forest?

- Handles noisy data well
- Works with mixed features (text + numeric)
- Robust to overfitting
- Good baseline without heavy tuning

---

## 📊 Evaluation

### Classification

- Model Accuracy: **73.8%**
- Baseline Accuracy: **18%**

### Regression

- Model MAE: **1.01**
- Baseline MAE: **1.18**

👉 Model significantly outperforms baseline.

---

## 🧩 Decision Engine

The system recommends actions based on:

- predicted_state
- predicted_intensity
- stress_level
- energy_level

### Actions:

- box_breathing
- journaling
- grounding
- deep_work
- rest
- light_planning

### Timing:

- now
- within_15_min
- later_today
- tomorrow_morning

Example:
If stress is high → immediate calming action
If energy is low → rest
If focused → deep work

---

## ⚠️ Uncertainty Modeling

- Confidence = max probability from classifier
- uncertain_flag = 1 if confidence < 0.6

👉 This helps detect unreliable predictions.

---

## 🔬 Feature Understanding

- Text features contribute the most to emotion detection
- Stress and energy are strong predictors of intensity
- Metadata helps improve predictions in short-text cases

---

## 🧪 Ablation Study

| Model           | Performance     |
| --------------- | --------------- |
| Text Only       | Lower accuracy  |
| Text + Metadata | Higher accuracy |

👉 Metadata improves robustness.

---

## 🛠️ How to Run

```bash
pip install pandas numpy scikit-learn scipy
python main.py
```

Output:

```bash
predictions.csv
```

---

## 📁 Output Format

- id
- predicted_state
- predicted_intensity
- confidence
- uncertain_flag
- what_to_do
- when_to_do

---

## 🚀 Key Highlights

- Handles noisy real-world data
- Combines text + behavioral signals
- Includes decision-making layer
- Models uncertainty

---

## 🔮 Future Improvements

- Use deep learning for text (BERT)
- Better uncertainty calibration
- Personalized recommendations
- Lightweight mobile deployment

---
