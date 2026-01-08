# 🔍 TruthLens - AI-Powered Fake Review Detection

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis-7.0+-red.svg)](https://redis.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Production-ready ensemble system for detecting fake product reviews using AI, behavioral analysis, and structural patterns.

---

## 🎯 Overview

TruthLens is a **modular ensemble system** that combines multiple analysis approaches to detect fake reviews with **97.65% accuracy**. The system uses a fine-tuned DistilBERT model alongside rule-based behavioral and graph analyzers, providing detailed breakdowns for explainability.

### Key Features

- **🤖 Multi-Component Ensemble**: Text (ML), Behavioral (Patterns), Graph (Structure)
- **⚡ Redis Caching**: 95% latency reduction for duplicate reviews (< 5ms cache hits)
- **📦 Batch Processing**: Efficiently analyze up to 100 reviews in one request
- **📊 Detailed Breakdowns**: Component-wise scores and confidence levels
- **🔍 Production-Ready**: Health checks, monitoring, error handling
- **🚀 High Performance**: 75-120ms latency, 600+ requests/minute throughput

---

## 🏗️ Architecture
```
┌─────────────────────┐
│   FastAPI Server    │
└──────────┬──────────┘
           │
    ┌──────▼──────┐
    │ Redis Cache │ (< 5ms hits)
    └──────┬──────┘
           │
    ┌──────▼──────────┐
    │ Ensemble System │
    └──────┬──────────┘
           │
    ┌──────┴──────┐
    │             │
┌───▼────┐  ┌────▼────┐  ┌─────▼────┐
│  Text  │  │Behavior │  │  Graph   │
│DistilBT│  │ Rules   │  │Structure │
│ 60%    │  │  25%    │  │   15%    │
└────────┘  └─────────┘  └──────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Redis Server
- ~2GB RAM (for model)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/TruthLens.git
cd TruthLens
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Start Redis** (if not running)
```bash
redis-server
```

4. **Run the API**
```bash
python src/api/main.py
```

Server will start on `http://localhost:8000`

### Interactive Documentation

Visit `http://localhost:8000/docs` for Swagger UI with live API testing.

---

## 📡 API Endpoints

### Single Prediction
```bash
POST /predict
```

**Request:**
```json
{
  "review_text": "This product is amazing! Best purchase ever!"
}
```

**Response:**
```json
{
  "prediction": "fake",
  "confidence": 0.85,
  "score": 0.23,
  "breakdown": {
    "text": {"score": 0.15, "confidence": 0.92, "weight": 0.6},
    "behavioral": {"score": 0.10, "confidence": 0.85, "weight": 0.25},
    "graph": {"score": 0.35, "confidence": 0.70, "weight": 0.15}
  },
  "processing_time_ms": 105.32
}
```

### Batch Prediction
```bash
POST /batch_predict
```

**Request:**
```json
{
  "reviews": [
    "Great product!",
    "Terrible quality",
    "Amazing! Best ever!!!"
  ]
}
```

**Response:**
```json
{
  "results": [...],
  "total_reviews": 3,
  "successful": 3,
  "failed": 0,
  "total_processing_time_ms": 245.32,
  "average_time_per_review_ms": 81.77,
  "cache_hits": 1
}
```

### Other Endpoints

- `GET /health` - System health check
- `GET /weights` - Component weights
- `GET /cache/stats` - Cache statistics
- `DELETE /cache/clear` - Clear cache

---

## 🧠 Components

### 1. Text Component (60% weight)
- **Model**: Fine-tuned DistilBERT
- **Training**: 40,432 reviews (50/50 fake/real split)
- **Accuracy**: 97.65%
- **Latency**: 70-100ms

### 2. Behavioral Component (25% weight)
- **Approach**: Rule-based pattern matching
- **Detects**: Excessive punctuation, ALL CAPS, spam keywords, repetition
- **Latency**: 1-2ms

### 3. Graph Component (15% weight)
- **Approach**: Structure analysis
- **Analyzes**: Sentence patterns, length variety, coherence
- **Latency**: 2-3ms

### Ensemble Logic
Weighted voting with confidence boosting when components agree.

---

## ⚡ Performance

| Metric | Value |
|--------|-------|
| Single Prediction (cache miss) | 75-120ms |
| Single Prediction (cache hit) | < 5ms |
| Batch (100 reviews) | 6-10 seconds |
| Throughput | 600+ req/min |
| Model Accuracy | 97.65% |
| Cache Speedup | 20-25x |

---

## 🛠️ Technology Stack

- **Backend**: FastAPI, Uvicorn
- **ML Framework**: PyTorch, HuggingFace Transformers
- **Model**: DistilBERT (fine-tuned)
- **Caching**: Redis
- **Language**: Python 3.9+

---

## 📂 Project Structure
```
TruthLens/
├── data/
│   └── raw/fake_reviews_dataset.csv
├── models/
│   └── truthlens_model/          # DistilBERT weights
├── src/
│   ├── components/               # Individual analyzers
│   │   ├── base.py
│   │   ├── text_component.py
│   │   ├── behavioral_component.py
│   │   └── graph_component.py
│   ├── core/
│   │   └── ensemble.py          # Ensemble coordinator
│   ├── cache/
│   │   └── redis_cache.py       # Caching layer
│   └── api/
│       └── main.py              # FastAPI app
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

Example predictions:
```python
from src.core.ensemble import EnsembleAnalyzer

ensemble = EnsembleAnalyzer()
result = ensemble.analyze("This product is amazing!")
print(result)
```

---

## 🚢 Deployment

### Docker (Coming Soon)
```bash
docker build -t truthlens .
docker run -p 8000:8000 truthlens
```

### Production Recommendations
- Use Gunicorn + Uvicorn workers
- Deploy multiple instances behind load balancer
- Shared Redis instance for cache
- Monitor with Prometheus/Grafana
- Set up health check endpoints

---

## 🔮 Future Enhancements

- [ ] MLflow experiment tracking
- [ ] Async parallel processing
- [ ] GPU inference support
- [ ] Additional model types (LSTM, XGBoost)
- [ ] Multi-language support
- [ ] Real-time monitoring dashboard

---

## 📊 Model Training

The DistilBERT model was fine-tuned on 40,432 product reviews:
- **Dataset**: Balanced 50/50 fake/real split
- **Training**: Google Colab (GPU)
- **Validation Accuracy**: 97.65%
- **Training Time**: ~2 hours

See `notebooks/training.ipynb` for details.

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📝 License

MIT License - see [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Kartavvya**
- GitHub: [@KRTVY](https://github.com/KRTVY)
- LinkedIn: [Your Profile](https://linkedin.com/in/YOUR_PROFILE)
- Email: kartavvyajoshi@gmail.com

---

## 🙏 Acknowledgments

- HuggingFace Transformers for model architecture
- FastAPI for the excellent web framework
- Redis for high-performance caching

---

## 📈 Stats

![GitHub stars](https://img.shields.io/github/stars/YOUR_USERNAME/TruthLens?style=social)
![GitHub forks](https://img.shields.io/github/forks/YOUR_USERNAME/TruthLens?style=social)

---

**⭐ If you find this project useful, please star the repository!**