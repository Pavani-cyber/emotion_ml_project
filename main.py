import pandas as pd
import numpy as np

# load data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

# handle missing values
num_cols = ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']
cat_cols = ['ambience_type', 'time_of_day', 'previous_day_mood', 'face_emotion_hint']

# Numerical
train_df[num_cols] = train_df[num_cols].fillna(train_df[num_cols].median())
test_df[num_cols] = test_df[num_cols].fillna(train_df[num_cols].median())
# Categorical
train_df[cat_cols] = train_df[cat_cols].fillna("unknown")
test_df[cat_cols] = test_df[cat_cols].fillna("unknown")

# Text
train_df['journal_text'] = train_df['journal_text'].fillna("")
test_df['journal_text'] = test_df['journal_text'].fillna("")

# text vectorization
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=500)

X_train_text = tfidf.fit_transform(train_df['journal_text'])
X_test_text = tfidf.transform(test_df['journal_text'])

# encoding categorial
from sklearn.preprocessing import LabelEncoder

encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col])
    test_df[col] = le.transform(test_df[col])
    encoders[col] = le

# prepare meta data
meta_cols = [
    'ambience_type', 'duration_min', 'sleep_hours',
    'energy_level', 'stress_level', 'time_of_day',
    'previous_day_mood', 'face_emotion_hint', 'reflection_quality'
]

# Convert to numeric
train_df[meta_cols] = train_df[meta_cols].apply(pd.to_numeric, errors='coerce')
test_df[meta_cols] = test_df[meta_cols].apply(pd.to_numeric, errors='coerce')

# Fill missing
train_df[meta_cols] = train_df[meta_cols].fillna(0)
test_df[meta_cols] = test_df[meta_cols].fillna(0)

X_train_meta = train_df[meta_cols]
X_test_meta = test_df[meta_cols]

# combine features
from scipy.sparse import hstack

X_train = hstack([X_train_text, X_train_meta])
X_test = hstack([X_test_text, X_test_meta])

print("Final feature shape:", X_train.shape)

# target variables
y_state = train_df['emotional_state']
y_intensity = train_df['intensity']

# train models
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
clf.fit(X_train, y_state)

reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
reg.fit(X_train, y_intensity)

print("✅ Models trained successfully")

# predictions
state_preds = clf.predict(X_test)
intensity_preds = reg.predict(X_test)

# Convert intensity to range 1–5
intensity_preds = np.clip(intensity_preds, 1, 5).astype(int)
# confidence score
probs = clf.predict_proba(X_test)
confidence = probs.max(axis=1)

uncertain_flag = (confidence < 0.6).astype(int)

# decision engine
def decide_action(state, intensity, stress, energy):
    if stress >= 4 and intensity >= 4:
        return "box_breathing"
    elif state in ["anxious", "overwhelmed"]:
        return "journaling"
    elif energy <= 2:
        return "rest"
    elif state == "focused":
        return "deep_work"
    elif state in ["distracted", "restless"]:
        return "grounding"
    else:
        return "light_planning"


def decide_when(intensity, stress, energy):
    if intensity >= 5:
        return "now"
    elif stress >= 4:
        return "within_15_min"
    elif energy <= 2:
        return "later_today"
    else:
        return "tomorrow_morning"

# apply decisions
results = []

for i in range(len(test_df)):
    state = state_preds[i]
    intensity = int(intensity_preds[i])

    stress = test_df.iloc[i]['stress_level']
    energy = test_df.iloc[i]['energy_level']

    action = decide_action(state, intensity, stress, energy)
    when = decide_when(intensity, stress, energy)

    results.append([
        test_df.iloc[i]['id'],
        state,
        intensity,
        confidence[i],
        uncertain_flag[i],
        action,
        when
    ])

# save output
output = pd.DataFrame(results, columns=[
    'id',
    'predicted_state',
    'predicted_intensity',
    'confidence',
    'uncertain_flag',
    'what_to_do',
    'when_to_do'
])

output.to_csv("predictions.csv", index=False)

print("predictions.csv generated successfully!")

# evaluation

from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.dummy import DummyClassifier

# Regression baseline (mean)
mean_value = y_intensity.mean()
baseline_reg_preds = np.full(len(y_intensity), mean_value)

baseline_mae = mean_absolute_error(y_intensity, baseline_reg_preds)
model_mae = mean_absolute_error(y_intensity, reg.predict(X_train))

print("Baseline MAE:", baseline_mae)
print("Model MAE:", model_mae)

# Classification baseline (most frequent)
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_state)

baseline_clf_preds = dummy.predict(X_train)
baseline_acc = accuracy_score(y_state, baseline_clf_preds)

model_acc = accuracy_score(y_state, clf.predict(X_train))

print("Baseline Accuracy:", baseline_acc)
print("Model Accuracy:", model_acc)