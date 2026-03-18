# 📱 Edge Deployment Plan

## 🎯 Goal

Deploy the model on mobile / low-resource environments.

---

## ⚙️ Model Optimization

### Current Issues

- TF-IDF size = 500 features
- Random Forest = 200 trees
- High memory usage

---

## ✅ Optimization Steps

### 1. Reduce Feature Size

- TF-IDF: 500 → 100 features
- Tradeoff: slight accuracy drop

---

### 2. Model Compression

- Reduce trees (200 → 50)
- Use shallow trees

---

### 3. Convert Model Format

- Use ONNX / TorchScript
- Enables mobile deployment

---

## ⚡ Latency Considerations

- Prediction time must be <100ms
- Use batch processing if needed

---

## 📦 Deployment Options

### Option 1: On-device

- Fast
- Private
- No internet required

### Option 2: Lightweight API

- Flask / FastAPI
- Small server

---

## ⚖️ Tradeoffs

| Factor     | High Accuracy | Fast System |
| ---------- | ------------- | ----------- |
| Features   | More          | Less        |
| Model size | Large         | Small       |
| Latency    | Higher        | Lower       |

---

## 🛡️ Robustness Handling

### Short Text

→ Use metadata fallback

### Missing Values

→ Median filling

### Conflicting Inputs

→ Decision rules

---

## 🔮 Future Improvements

- Use lightweight transformers (DistilBERT)
- Quantization
- Personalized models

---

## ✅ Conclusion

A smaller, optimized model can run efficiently on mobile with acceptable accuracy tradeoffs.

---
