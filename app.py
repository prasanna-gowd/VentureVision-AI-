"""
VentureVision AI — Streamlit Frontend
Dark-themed UI with Plotly visualizations, prediction engine, and PDF export.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import os
import json
import tensorflow as tf

from utils.preprocessing import DataPipeline, FEATURE_NAMES
from utils.gemini_api import generate_insights
from utils.pdf_generator import generate_report

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VentureVision AI — Startup Success Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Global dark theme overrides */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0d1117 50%, #0a0a2e 100%);
    }

    /* Main title styling */
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #8b95a5;
        text-align: center;
        font-size: 1.1rem;
        margin-top: 0;
        margin-bottom: 2rem;
    }

    /* Card styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        border-color: rgba(102, 126, 234, 0.3);
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.1);
        transform: translateY(-2px);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #8b95a5;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Score badge */
    .score-high {
        background: linear-gradient(135deg, #00c853, #00e676);
        color: #000;
        padding: 0.5rem 1.5rem;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
    }

    .score-mid {
        background: linear-gradient(135deg, #ff9100, #ffab40);
        color: #000;
        padding: 0.5rem 1.5rem;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
    }

    .score-low {
        background: linear-gradient(135deg, #ff1744, #ff5252);
        color: #fff;
        padding: 0.5rem 1.5rem;
        border-radius: 30px;
        font-weight: 700;
        display: inline-block;
    }

    /* SWOT Cards */
    .swot-card {
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        min-height: 150px;
    }

    .swot-strengths { background: rgba(0, 200, 83, 0.08); border-left: 4px solid #00c853; }
    .swot-weaknesses { background: rgba(255, 23, 68, 0.08); border-left: 4px solid #ff1744; }
    .swot-opportunities { background: rgba(41, 121, 255, 0.08); border-left: 4px solid #2979ff; }
    .swot-threats { background: rgba(255, 145, 0, 0.08); border-left: 4px solid #ff9100; }

    .swot-title {
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }

    /* Action plan */
    .action-item {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        transition: all 0.3s ease;
    }

    .action-item:hover {
        border-color: rgba(102, 126, 234, 0.4);
        background: rgba(102, 126, 234, 0.05);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(13, 17, 23, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        width: 100%;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Divider */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, #764ba2, transparent);
        margin: 2rem 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ─────────────────────────────────────────────────────────

@st.cache_resource
def load_model_and_pipeline():
    """Load trained model and data pipeline (cached)."""
    model_path = "data/best_model.keras"
    if not os.path.exists(model_path):
        model_path = "data/venturevision_model.keras"

    if not os.path.exists(model_path):
        return None, None

    model = tf.keras.models.load_model(model_path)
    pipeline = DataPipeline()
    pipeline.load("data")
    return model, pipeline


def create_gauge_chart(score):
    """Create a plotly gauge chart for prediction score."""
    score_pct = score * 100

    if score_pct >= 70:
        color = "#00c853"
        label = "HIGH POTENTIAL"
    elif score_pct >= 40:
        color = "#ff9100"
        label = "MODERATE"
    else:
        color = "#ff1744"
        label = "HIGH RISK"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score_pct,
        number={"suffix": "%", "font": {"size": 48, "color": color}},
        title={"text": f"<b>{label}</b>", "font": {"size": 18, "color": "#8b95a5"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#333", "tickwidth": 2,
                     "tickfont": {"color": "#666"}},
            "bar": {"color": color, "thickness": 0.7},
            "bgcolor": "rgba(255,255,255,0.02)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "rgba(255, 23, 68, 0.1)"},
                {"range": [40, 70], "color": "rgba(255, 145, 0, 0.1)"},
                {"range": [70, 100], "color": "rgba(0, 200, 83, 0.1)"},
            ],
            "threshold": {
                "line": {"color": "#fff", "width": 3},
                "thickness": 0.8,
                "value": score_pct,
            },
        },
    ))

    fig.update_layout(
        height=320,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#ccc"},
    )
    return fig


def create_feature_radar(user_data):
    """Create radar chart of normalized startup features."""
    # Normalize values to 0-1 scale for radar
    norms = {
        "Budget": min(user_data["budget"] / 5_000_000, 1),
        "Mkt. Saturation": user_data["market_saturation"] / 100,
        "Team Size": min(user_data["team_size"] / 50, 1),
        "Experience": min(user_data["founder_experience"] / 20, 1),
        "MVP Speed": 1 - min(user_data["time_to_mvp"] / 24, 1),
        "Burn Efficiency": 1 - min(user_data["burn_rate"] / 500_000, 1),
        "Marketing": min(user_data["marketing_spend"] / 500_000, 1),
    }

    categories = list(norms.keys())
    values = list(norms.values())
    values.append(values[0])  # close the polygon
    categories.append(categories[0])

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(102, 126, 234, 0.15)",
        line=dict(color="#667eea", width=2),
        marker=dict(size=6, color="#764ba2"),
        name="Startup Profile",
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                           gridcolor="rgba(255,255,255,0.08)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.08)",
                            tickfont=dict(color="#8b95a5", size=11)),
        ),
        showlegend=False,
        height=380,
        margin=dict(l=60, r=60, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_runway_chart(budget, burn_rate):
    """Create runway projection chart."""
    runway_months = budget / max(burn_rate, 1)
    months = list(range(int(min(runway_months + 3, 36))))
    remaining = [max(budget - burn_rate * m, 0) for m in months]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months, y=remaining,
        fill="tozeroy",
        fillcolor="rgba(102, 126, 234, 0.15)",
        line=dict(color="#667eea", width=3),
        mode="lines",
        name="Cash Remaining",
    ))

    # Add danger zone line
    fig.add_hline(y=0, line_dash="dash", line_color="#ff1744", opacity=0.5)

    # Add runway marker
    if runway_months < 36:
        fig.add_vline(x=runway_months, line_dash="dash", line_color="#ff9100", opacity=0.7,
                      annotation_text=f"Runway: {runway_months:.1f}mo",
                      annotation_font_color="#ff9100")

    fig.update_layout(
        title=dict(text="Cash Runway Projection", font=dict(color="#8b95a5", size=14)),
        xaxis=dict(title="Months", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="#666"), title_font=dict(color="#8b95a5")),
        yaxis=dict(title="Cash Remaining ($)", gridcolor="rgba(255,255,255,0.05)",
                   tickfont=dict(color="#666"), title_font=dict(color="#8b95a5"),
                   tickformat="$,.0f"),
        height=350,
        margin=dict(l=60, r=30, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_swot_html(swot):
    """Render SWOT analysis as styled HTML cards."""
    categories = [
        ("strengths", "💪 Strengths", "swot-strengths", "#00c853"),
        ("weaknesses", "⚠️ Weaknesses", "swot-weaknesses", "#ff1744"),
        ("opportunities", "🎯 Opportunities", "swot-opportunities", "#2979ff"),
        ("threats", "🔥 Threats", "swot-threats", "#ff9100"),
    ]

    cols = st.columns(2)
    for i, (key, title, css_class, color) in enumerate(categories):
        items = swot.get(key, [])
        items_html = "".join(f"<li style='color:#ccc;margin:4px 0;font-size:0.9rem'>{item}</li>" for item in items)
        html = f"""
        <div class="swot-card {css_class}">
            <div class="swot-title" style="color:{color}">{title}</div>
            <ul style="padding-left:1.2rem;margin:0">{items_html}</ul>
        </div>
        """
        cols[i % 2].markdown(html, unsafe_allow_html=True)


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    # Title
    st.markdown('<h1 class="main-title">🚀 VentureVision AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Deep Learning-Powered Startup Success Predictor & Strategic Advisor</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Load model
    model, pipeline = load_model_and_pipeline()
    model_loaded = model is not None

    if not model_loaded:
        st.warning("⚠️ No trained model found. Run `python model/train.py` first to train the model.")
        st.code("cd venturevision-ai\npip install -r requirements.txt\npython model/train.py", language="bash")
        st.stop()

    # ─── Sidebar: Input Form ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 📋 Startup Details")
        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        pitch = st.text_area(
            "Startup Pitch",
            placeholder="Describe your startup's vision, product, and market opportunity...",
            height=120,
            key="pitch_input",
        )

        st.markdown("### 📊 Key Metrics")

        budget = st.number_input("💰 Budget ($)", min_value=1_000, max_value=50_000_000,
                                 value=500_000, step=10_000, format="%d")
        market_saturation = st.slider("📈 Market Saturation (%)", 0.0, 100.0, 35.0, 0.5)
        team_size = st.number_input("👥 Team Size", min_value=1, max_value=500,
                                    value=8, step=1)
        founder_exp = st.slider("🎓 Founder Experience (years)", 0.0, 30.0, 5.0, 0.5)
        time_to_mvp = st.slider("⏱️ Time to MVP (months)", 1.0, 36.0, 6.0, 0.5)
        burn_rate = st.number_input("🔥 Burn Rate ($/month)", min_value=500, max_value=5_000_000,
                                    value=40_000, step=1_000, format="%d")
        marketing_spend = st.number_input("📣 Marketing Spend ($)", min_value=0, max_value=10_000_000,
                                          value=50_000, step=5_000, format="%d")

        # Validation
        runway = budget / max(burn_rate, 1)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">ESTIMATED RUNWAY</div>
            <div class="metric-value">{runway:.1f} mo</div>
        </div>
        """, unsafe_allow_html=True)

        if runway < 6:
            st.error("⚠️ Critical: Runway < 6 months!")
        elif runway < 12:
            st.warning("⚡ Caution: Runway < 12 months")

        if marketing_spend > budget * 0.5:
            st.warning("⚡ Marketing spend exceeds 50% of budget")

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict & Analyze", use_container_width=True, type="primary")

    # ─── Prediction ───────────────────────────────────────────────────────
    if predict_btn:
        if not pitch.strip():
            st.error("Please enter a startup pitch description.")
            st.stop()

        user_data = {
            "pitch": pitch,
            "budget": float(budget),
            "market_saturation": float(market_saturation),
            "team_size": float(team_size),
            "founder_experience": float(founder_exp),
            "time_to_mvp": float(time_to_mvp),
            "burn_rate": float(burn_rate),
            "marketing_spend": float(marketing_spend),
        }

        with st.spinner("🧠 Running neural network inference..."):
            # Preprocess
            text_input, num_input = pipeline.transform_single(
                pitch,
                [budget, market_saturation, team_size, founder_exp,
                 time_to_mvp, burn_rate, marketing_spend]
            )

            # Predict
            prediction = model.predict([text_input, num_input], verbose=0)[0][0]
            prediction_score = float(prediction)

        # Store in session
        st.session_state["prediction"] = prediction_score
        st.session_state["user_data"] = user_data

        with st.spinner("🤖 Generating strategic insights..."):
            insights = generate_insights(prediction_score, user_data)

        st.session_state["insights"] = insights

    # ─── Display Results ──────────────────────────────────────────────────
    if "prediction" in st.session_state:
        score = st.session_state["prediction"]
        user_data = st.session_state["user_data"]
        insights = st.session_state["insights"]

        # Score section
        col1, col2 = st.columns([1, 1])

        with col1:
            st.plotly_chart(create_gauge_chart(score), use_container_width=True, key="gauge_chart")

        with col2:
            st.plotly_chart(create_feature_radar(user_data), use_container_width=True, key="radar_chart")

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Verdict
        verdict = insights.get("verdict", "")
        confidence = insights.get("confidence_score", "N/A")

        score_pct = score * 100
        if score_pct >= 70:
            badge_class = "score-high"
        elif score_pct >= 40:
            badge_class = "score-mid"
        else:
            badge_class = "score-low"

        st.markdown(f"""
        <div style="text-align:center;margin:1rem 0">
            <span class="{badge_class}">{score_pct:.1f}% Success Probability</span>
            <p style="color:#8b95a5;margin-top:0.5rem">Confidence: {confidence.upper()}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card" style="text-align:center">
            <p style="color:#ccc;font-size:1.1rem;font-style:italic">"{verdict}"</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Runway chart
        st.markdown("### 💰 Financial Runway Projection")
        st.plotly_chart(create_runway_chart(user_data["budget"], user_data["burn_rate"]),
                       use_container_width=True, key="runway_chart")

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # SWOT
        st.markdown("### 🧩 SWOT Analysis")
        swot = insights.get("SWOT", {})
        create_swot_html(swot)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Competitors
        st.markdown("### 🏆 Competitive Landscape")
        competitors = insights.get("competitors", [])
        for comp in competitors:
            st.markdown(f"""
            <div class="action-item">
                <span style="color:#667eea">▸</span>
                <span style="color:#ccc">{comp}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Action Plan
        st.markdown("### 🎯 Strategic Action Plan")
        actions = insights.get("action_plan", [])
        for i, action in enumerate(actions, 1):
            st.markdown(f"""
            <div class="action-item">
                <span style="color:#764ba2;font-weight:700;margin-right:8px">{i}.</span>
                <span style="color:#ccc">{action}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # PDF Download
        st.markdown("### 📄 Export Report")
        if st.button("📥 Generate PDF Report", use_container_width=True):
            with st.spinner("Generating PDF..."):
                pdf_path = generate_report(score, user_data, insights, save_path="data/report.pdf")
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download Full Report (PDF)",
                    data=f.read(),
                    file_name="VentureVision_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

    else:
        # Landing state
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem">
            <h2 style="color:#667eea;margin-bottom:1rem">Ready to Analyze Your Startup?</h2>
            <p style="color:#8b95a5;font-size:1.1rem;max-width:600px;margin:0 auto">
                Fill in your startup details in the sidebar and click
                <strong style="color:#764ba2">Predict & Analyze</strong>
                to get AI-powered insights on your venture's success probability.
            </p>
            <div style="margin-top:2rem">
                <span style="font-size:4rem">🧠</span>
            </div>
            <div style="display:flex;justify-content:center;gap:2rem;margin-top:2rem;flex-wrap:wrap">
                <div class="metric-card" style="width:180px;text-align:center">
                    <div style="font-size:1.5rem">🔮</div>
                    <div class="metric-label">Hybrid DL Model</div>
                    <div style="color:#ccc;font-size:0.85rem;margin-top:4px">LSTM + Dense fusion</div>
                </div>
                <div class="metric-card" style="width:180px;text-align:center">
                    <div style="font-size:1.5rem">📊</div>
                    <div class="metric-label">SWOT Analysis</div>
                    <div style="color:#ccc;font-size:0.85rem;margin-top:4px">AI-generated insights</div>
                </div>
                <div class="metric-card" style="width:180px;text-align:center">
                    <div style="font-size:1.5rem">📄</div>
                    <div class="metric-label">PDF Reports</div>
                    <div style="color:#ccc;font-size:0.85rem;margin-top:4px">One-click export</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Show training history if available
        history_path = "data/training_history.json"
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)

            with st.expander("📈 Model Training History", expanded=False):
                col1, col2 = st.columns(2)

                with col1:
                    # Loss chart
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(
                        y=history.get("loss", []), mode="lines",
                        name="Train Loss", line=dict(color="#667eea", width=2)))
                    fig_loss.add_trace(go.Scatter(
                        y=history.get("val_loss", []), mode="lines",
                        name="Val Loss", line=dict(color="#ff9100", width=2, dash="dash")))
                    fig_loss.update_layout(
                        title="Loss", height=300,
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Epoch", gridcolor="rgba(255,255,255,0.05)",
                                   tickfont=dict(color="#666")),
                        yaxis=dict(title="Loss", gridcolor="rgba(255,255,255,0.05)",
                                   tickfont=dict(color="#666")),
                        legend=dict(font=dict(color="#8b95a5")),
                        font=dict(color="#8b95a5"),
                    )
                    st.plotly_chart(fig_loss, use_container_width=True, key="loss_chart")

                with col2:
                    # Accuracy chart
                    fig_acc = go.Figure()
                    fig_acc.add_trace(go.Scatter(
                        y=history.get("accuracy", []), mode="lines",
                        name="Train Acc", line=dict(color="#00c853", width=2)))
                    fig_acc.add_trace(go.Scatter(
                        y=history.get("val_accuracy", []), mode="lines",
                        name="Val Acc", line=dict(color="#2979ff", width=2, dash="dash")))
                    fig_acc.update_layout(
                        title="Accuracy", height=300,
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="Epoch", gridcolor="rgba(255,255,255,0.05)",
                                   tickfont=dict(color="#666")),
                        yaxis=dict(title="Accuracy", gridcolor="rgba(255,255,255,0.05)",
                                   tickfont=dict(color="#666")),
                        legend=dict(font=dict(color="#8b95a5")),
                        font=dict(color="#8b95a5"),
                    )
                    st.plotly_chart(fig_acc, use_container_width=True, key="acc_chart")


if __name__ == "__main__":
    main()
