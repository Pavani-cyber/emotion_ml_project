# ❌ Error Analysis

This section analyzes failure cases to understand model limitations.

---

## Case 1

Text: "I’m fine"
Predicted: calm
Actual: anxious

Reason:
Text is too short and ambiguous

Fix:
Use stress_level and energy more strongly

---

## Case 2

Text: "Very tired but need to work"
Predicted: focused
Actual: overwhelmed

Reason:
Conflicting signals (tired vs work intent)

Fix:
Add rule: low energy + work intent → overwhelmed

---

## Case 3

Text: "ok"
Predicted: calm
Actual: stressed

Reason:
No information in text

Fix:
Fallback to metadata-only model

---

## Case 4

Text: "Feeling great but stressed about tomorrow"
Predicted: happy
Actual: anxious

Reason:
Mixed emotions in text

Fix:
Use multi-label or attention-based models

---

## Case 5

Text: "Too many things to do"
Predicted: distracted
Actual: overwhelmed

Reason:
Model confusion between similar states

Fix:
Improve class separation

---

## Case 6

Text: "Did nothing today"
Predicted: calm
Actual: low energy

Reason:
Text lacks emotional keywords

Fix:
Use duration and activity features

---

## Case 7

Text: "Excited but nervous"
Predicted: happy
Actual: anxious

Reason:
Dual emotion not captured

Fix:
Use probabilistic interpretation

---

## Case 8

Text: "Bad sleep, feeling low"
Predicted: calm
Actual: sad

Reason:
Sleep signal underweighted

Fix:
Increase importance of sleep_hours

---

## Case 9

Text: "Busy day but productive"
Predicted: stressed
Actual: focused

Reason:
Keyword bias toward "busy"

Fix:
Better text preprocessing

---

## Case 10

Text: "Nothing much"
Predicted: calm
Actual: neutral

Reason:
Very low signal

Fix:
Use prior distribution / fallback class

---

## 🔍 Key Insights

- Short text is the biggest challenge
- Conflicting signals reduce accuracy
- Metadata is critical for robustness
- Labels may be noisy

---

## 🚀 Improvements

- Use transformer models (BERT)
- Add sentiment + emotion lexicons
- Better feature engineering
- Use ensemble models

---
