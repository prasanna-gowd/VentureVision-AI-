"""
VentureVision AI — Data Preprocessing & Synthetic Dataset Generation
Handles tokenization, padding, normalization, and synthetic data creation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

# ─── Constants ───────────────────────────────────────────────────────────────
VOCAB_SIZE = 5000
MAX_SEQ_LENGTH = 100
EMBEDDING_DIM = 64
NUM_FEATURES = 7
FEATURE_NAMES = [
    "Budget ($)", "Market Saturation (%)", "Team Size",
    "Founder Experience (years)", "Time to MVP (months)",
    "Burn Rate ($/month)", "Marketing Spend ($)"
]

# ─── Pitch Templates ────────────────────────────────────────────────────────
SUCCESS_PITCHES = [
    "Our AI-powered platform revolutionizes {domain} with proprietary machine learning algorithms, achieving {metric}% improvement over existing solutions. We have secured {traction} early adopters and growing {growth}% month over month.",
    "We are building the next-generation {domain} tool using cutting-edge deep learning. Our team includes veterans from {company} with {years}+ years of experience. Current ARR is ${arr}K.",
    "Disrupting the {domain} industry through innovative neural network architectures. Our patented technology delivers {metric}x faster results. We've raised ${raised}K in pre-seed and have {customers} paying customers.",
    "Our SaaS platform automates {domain} workflows using transformer-based NLP. Beta users report {metric}% time savings. Growing at {growth}% weekly with strong unit economics.",
    "We leverage computer vision and {domain} expertise to solve critical industry pain points. Our solution reduces costs by {metric}% and has been validated by {customers} enterprise clients.",
    "Building scalable infrastructure for {domain} powered by reinforcement learning. Our technology adapts in real-time, providing {metric}x better outcomes. Backed by {company} accelerator alumni.",
    "Our platform uses generative AI to transform {domain} content creation. Users generate {metric}x more output with {growth}% higher engagement. Currently serving {customers} active users.",
    "We are creating an end-to-end {domain} solution with edge computing and federated learning. Privacy-first approach has attracted {customers} healthcare organizations. {growth}% quarterly growth.",
    "Our fintech platform applies deep learning to {domain} risk assessment, reducing default rates by {metric}%. Processing ${arr}M in transactions monthly with {customers} institutional partners.",
    "Pioneering {domain} automation with multi-modal AI. Our system processes text, images, and structured data simultaneously. Achieved product-market fit with {metric}% retention rate.",
]

FAILURE_PITCHES = [
    "We want to build an app for {domain}. We think it could be big someday. No team yet but planning to hire. Need funding to figure out the product.",
    "Our {domain} idea is totally new and untested. We haven't talked to customers but we're sure they'll love it. Looking for ${raised}K to build a prototype.",
    "We're entering the {domain} market which is already dominated by large players. Our differentiation is unclear but we believe passion will win. No revenue yet.",
    "Building a {domain} marketplace. Haven't launched yet. Team of {team} people, all founders. Burn rate is high but we expect hockey stick growth soon.",
    "Our {domain} product uses basic algorithms. We plan to add AI later. Currently no users. Seeking investment to cover operating costs for the next {months} months.",
    "We have a {domain} concept that requires significant regulatory approval. Timeline uncertain. No technical team. Budget mostly allocated to office space and branding.",
    "Launching a {domain} service in a saturated market. Our pricing is higher than competitors. No unique technology. Relying on influencer marketing for user acquisition.",
    "Our {domain} hardware product requires custom manufacturing. No supply chain partnerships established. Prototype costs ${raised}K each. Market validation pending.",
    "We're pivoting from {domain} to a completely different vertical. Third pivot this year. Remaining runway is {months} months. Team morale is challenging.",
    "Building a social network for {domain} enthusiasts. Monetization strategy undefined. Competition includes well-funded incumbents. User acquisition cost is ${raised} per user.",
]

DOMAINS = ["healthcare", "fintech", "edtech", "logistics", "e-commerce", "cybersecurity",
           "real estate", "agriculture", "entertainment", "sustainability", "biotech",
           "insurance", "legal tech", "supply chain", "food delivery", "travel tech"]
COMPANIES = ["Google", "Meta", "Amazon", "Microsoft", "Apple", "OpenAI", "Tesla", "Stripe"]


def generate_pitch(templates, rng):
    """Generate a startup pitch from templates with random fill-ins."""
    template = rng.choice(templates)
    return template.format(
        domain=rng.choice(DOMAINS),
        metric=rng.integers(15, 95),
        traction=rng.integers(50, 5000),
        growth=rng.integers(5, 40),
        company=rng.choice(COMPANIES),
        years=rng.integers(3, 20),
        arr=rng.integers(10, 500),
        raised=rng.integers(50, 2000),
        customers=rng.integers(5, 500),
        team=rng.integers(1, 4),
        months=rng.integers(2, 8),
    )


def generate_synthetic_dataset(n_samples=3000, seed=42):
    """
    Generate synthetic startup dataset with realistic feature distributions.
    Success vs. failure determined by a weighted combination of features + noise.
    """
    rng = np.random.default_rng(seed)

    records = []
    for _ in range(n_samples):
        # --- Numerical features (realistic ranges) ---
        budget = rng.uniform(10_000, 5_000_000)
        market_saturation = rng.uniform(5, 95)
        team_size = rng.integers(1, 100)
        founder_exp = rng.uniform(0, 25)
        time_to_mvp = rng.uniform(1, 36)
        burn_rate = rng.uniform(1_000, 500_000)
        marketing_spend = rng.uniform(0, budget * 0.4)

        # --- Compute success score (deterministic component) ---
        runway = budget / (burn_rate + 1e-8)
        score = (
            0.20 * np.clip(runway / 24, 0, 1)             # longer runway → better
            + 0.15 * np.clip(founder_exp / 15, 0, 1)      # more experience → better
            + 0.15 * (1 - market_saturation / 100)         # less saturated → better
            + 0.10 * np.clip(team_size / 30, 0, 1)         # moderate team → better
            + 0.10 * (1 - np.clip(time_to_mvp / 24, 0, 1))# faster MVP → better
            + 0.10 * np.clip(marketing_spend / 200_000, 0, 1)
            + 0.05 * np.clip(budget / 2_000_000, 0, 1)
        )

        # Add noise and convert to label
        score += rng.normal(0, 0.12)
        label = int(score > 0.45)

        # --- Generate matching pitch text ---
        if label == 1:
            pitch = generate_pitch(SUCCESS_PITCHES, rng)
        else:
            pitch = generate_pitch(FAILURE_PITCHES, rng)

        records.append({
            "pitch": pitch,
            "budget": budget,
            "market_saturation": market_saturation,
            "team_size": float(team_size),
            "founder_experience": founder_exp,
            "time_to_mvp": time_to_mvp,
            "burn_rate": burn_rate,
            "marketing_spend": marketing_spend,
            "success": label,
        })

    df = pd.DataFrame(records)
    return df


class DataPipeline:
    """End-to-end data pipeline: tokenization, scaling, splitting."""

    def __init__(self, vocab_size=VOCAB_SIZE, max_seq_length=MAX_SEQ_LENGTH):
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
        self.scaler = StandardScaler()

    def fit_transform(self, df, test_size=0.2, seed=42):
        """Fit tokenizer + scaler on training data and return processed splits."""
        # Split first to prevent data leakage
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["success"])

        # --- Text processing ---
        self.tokenizer.fit_on_texts(train_df["pitch"].values)
        X_text_train = self._process_text(train_df["pitch"].values)
        X_text_test = self._process_text(test_df["pitch"].values)

        # --- Numerical processing ---
        num_cols = ["budget", "market_saturation", "team_size",
                    "founder_experience", "time_to_mvp", "burn_rate", "marketing_spend"]
        X_num_train = self.scaler.fit_transform(train_df[num_cols].values)
        X_num_test = self.scaler.transform(test_df[num_cols].values)

        # --- Labels ---
        y_train = train_df["success"].values.astype(np.float32)
        y_test = test_df["success"].values.astype(np.float32)

        return (X_text_train, X_num_train, y_train), (X_text_test, X_num_test, y_test)

    def transform_single(self, pitch_text, numerical_features):
        """Transform a single input for inference."""
        text_seq = self._process_text([pitch_text])
        num_scaled = self.scaler.transform(np.array(numerical_features).reshape(1, -1))
        return text_seq, num_scaled

    def _process_text(self, texts):
        """Tokenize and pad text sequences."""
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_seq_length, padding="post", truncating="post")
        return padded

    def save(self, path="data"):
        """Save tokenizer and scaler to disk."""
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "tokenizer.pkl"), "wb") as f:
            pickle.dump(self.tokenizer, f)
        with open(os.path.join(path, "scaler.pkl"), "wb") as f:
            pickle.dump(self.scaler, f)

    def load(self, path="data"):
        """Load tokenizer and scaler from disk."""
        with open(os.path.join(path, "tokenizer.pkl"), "rb") as f:
            self.tokenizer = pickle.load(f)
        with open(os.path.join(path, "scaler.pkl"), "rb") as f:
            self.scaler = pickle.load(f)
