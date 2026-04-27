# 🚀 VentureVision AI

**Deep Learning-Powered Startup Success Predictor & Strategic Advisor**

A hybrid neural network system that predicts startup success probability using multi-modal inputs (text + numerical data) and generates strategic insights via Generative AI.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    VentureVision AI                          │
├─────────────┬──────────────┬────────────────────────────────┤
│  Text Branch│  Num Branch  │        Fusion Layer            │
│  (BiLSTM)   │  (Dense+BN)  │  Concat → Dense → Sigmoid     │
│             │              │                                │
│  Embedding  │  128→64→32   │  128 → 64 → 32 → 1            │
│  BiLSTM×2   │  +Dropout    │  +BatchNorm +Dropout           │
│  +Dropout   │  +BatchNorm  │                                │
└─────────────┴──────────────┴────────────────────────────────┘
```

### Model Details
- **Text Branch**: Embedding → SpatialDropout → Bidirectional LSTM (128) → Bidirectional LSTM (64) → BatchNorm → Dense (64) → Dropout
- **Numerical Branch**: Dense (128) → BN → Dense (64) → BN → Dense (32) → BN with Dropout at each layer
- **Fusion**: Concatenation → Dense (128→64→32) → Sigmoid output
- **Regularization**: L2, Dropout, BatchNorm, SpatialDropout1D
- **Optimizer**: Adam (lr=1e-3) with ReduceLROnPlateau
- **Loss**: Binary Crossentropy
- **Metrics**: Accuracy, Precision, Recall, AUC

---

## 📁 Project Structure

```
venturevision-ai/
├── app.py                    # Streamlit frontend
├── .env                      # API keys (create from template)
├── .streamlit/
│   └── config.toml           # Dark theme config
├── model/
│   ├── __init__.py
│   ├── build_model.py        # Hybrid neural network architecture
│   ├── train.py              # Training pipeline with callbacks
│   └── evaluate.py           # Evaluation metrics & visualization
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py      # Data pipeline & synthetic dataset
│   ├── gemini_api.py         # Gemini 2.0 Flash integration
│   └── pdf_generator.py      # PDF report generation
├── data/                     # Generated data & model artifacts
├── requirements.txt
└── README.md
```

---

## ⚡ Setup & Run

### 1. Create Virtual Environment
```bash
cd venturevision-ai
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python model/train.py
```
This will:
- Generate 3000 synthetic startup samples
- Train the hybrid model (~50 epochs with early stopping)
- Save model, tokenizer, scaler, and training history to `data/`

### 4. Evaluate (Optional)
```bash
python model/evaluate.py
```

### 5. Configure Gemini API (Optional)
Edit `.env` and add your API key:
```
GEMINI_API_KEY=your_key_here
```
> The app works without Gemini — it falls back to rule-based insights.

### 6. Launch App
```bash
streamlit run app.py
```

---

## 📊 Features

| Feature | Description |
|---------|-------------|
| 🔮 Hybrid DL Prediction | BiLSTM + Dense fusion model |
| 📊 Interactive Charts | Gauge, radar, runway projection (Plotly) |
| 🧩 SWOT Analysis | AI-generated strategic assessment |
| 🎯 Action Plan | Prioritized next steps |
| 🏆 Competitor Analysis | Market landscape mapping |
| 📄 PDF Reports | One-click professional report export |
| 🌙 Dark Theme | Premium glassmorphism UI |

---

## 🧪 Input Features

| # | Feature | Range | Description |
|---|---------|-------|-------------|
| 1 | Budget | $1K - $50M | Total available funding |
| 2 | Market Saturation | 0-100% | How crowded the market is |
| 3 | Team Size | 1-500 | Number of team members |
| 4 | Founder Experience | 0-30 yrs | Years of relevant experience |
| 5 | Time to MVP | 1-36 mo | Months to minimum viable product |
| 6 | Burn Rate | $500-$5M/mo | Monthly cash burn |
| 7 | Marketing Spend | $0-$10M | Total marketing budget |

---

## 📝 License

MIT License — Built for educational and research purposes.
