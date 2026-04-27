"""
VentureVision AI — Gemini 2.0 Flash Integration
Generates strategic insights (SWOT, competitors, action plan) from prediction data.
"""

import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ─── Configure Gemini ────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-2.0-flash"

SYSTEM_PROMPT = """You are a senior startup strategy analyst. Given a startup's data and AI prediction score, return a JSON analysis.

RULES:
- Return ONLY valid JSON, no markdown fences, no extra text
- Be specific and actionable
- Base analysis on the provided data"""

USER_PROMPT_TEMPLATE = """Startup Data:
- Pitch: {pitch}
- Budget: ${budget:,.0f}
- Market Saturation: {market_saturation:.1f}%
- Team Size: {team_size}
- Founder Experience: {founder_experience:.1f} years
- Time to MVP: {time_to_mvp:.1f} months
- Burn Rate: ${burn_rate:,.0f}/month
- Marketing Spend: ${marketing_spend:,.0f}
- Runway: {runway:.1f} months
- AI Prediction Score: {prediction_score:.2%}

Return JSON with this exact structure:
{{
  "verdict": "one-line assessment of startup viability",
  "confidence_score": "high/medium/low based on data completeness",
  "SWOT": {{
    "strengths": ["strength1", "strength2", "strength3"],
    "weaknesses": ["weakness1", "weakness2", "weakness3"],
    "opportunities": ["opportunity1", "opportunity2", "opportunity3"],
    "threats": ["threat1", "threat2", "threat3"]
  }},
  "competitors": ["competitor1", "competitor2", "competitor3"],
  "action_plan": ["action1", "action2", "action3", "action4", "action5"]
}}"""


def generate_insights(prediction_score, user_data):
    """
    Call Gemini 2.0 Flash to generate strategic insights.

    Args:
        prediction_score: float, model's success probability (0-1)
        user_data: dict with keys: pitch, budget, market_saturation, team_size,
                   founder_experience, time_to_mvp, burn_rate, marketing_spend

    Returns:
        dict with verdict, SWOT, competitors, action_plan
    """
    if not GEMINI_API_KEY:
        return _fallback_insights(prediction_score, user_data)

    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(
            model_name=MODEL_NAME,
            system_instruction=SYSTEM_PROMPT,
        )

        runway = user_data["budget"] / max(user_data["burn_rate"], 1)

        prompt = USER_PROMPT_TEMPLATE.format(
            prediction_score=prediction_score,
            runway=runway,
            **user_data
        )

        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1024,
            ),
        )

        raw = response.text.strip()
        # Clean up if wrapped in code fences
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            raw = raw.rsplit("```", 1)[0]

        result = json.loads(raw)
        return result

    except Exception as e:
        print(f"[Gemini API Error] {e}")
        return _fallback_insights(prediction_score, user_data)


def _fallback_insights(score, data):
    """Generate rule-based insights when Gemini is unavailable."""
    runway = data["budget"] / max(data["burn_rate"], 1)

    if score >= 0.7:
        verdict = "Strong potential — the startup shows promising fundamentals and market positioning."
        confidence = "high"
    elif score >= 0.4:
        verdict = "Moderate potential — viable with strategic improvements to key areas."
        confidence = "medium"
    else:
        verdict = "High risk — significant challenges must be addressed before scaling."
        confidence = "low"

    strengths, weaknesses, opportunities, threats = [], [], [], []

    # Strengths
    if data["founder_experience"] >= 8:
        strengths.append(f"Experienced founder with {data['founder_experience']:.0f} years in the industry")
    if runway >= 12:
        strengths.append(f"Healthy runway of {runway:.0f} months provides stability")
    if data["team_size"] >= 5:
        strengths.append(f"Team of {data['team_size']:.0f} enables parallel workstreams")
    if data["budget"] >= 500_000:
        strengths.append("Substantial budget for product development and market entry")
    if not strengths:
        strengths.append("Early-stage flexibility allows for rapid pivots")

    # Weaknesses
    if runway < 6:
        weaknesses.append(f"Critical: Only {runway:.0f} months of runway remaining")
    if data["founder_experience"] < 3:
        weaknesses.append("Limited founder experience may hinder strategic decisions")
    if data["market_saturation"] > 70:
        weaknesses.append(f"High market saturation ({data['market_saturation']:.0f}%) limits growth")
    if data["time_to_mvp"] > 12:
        weaknesses.append(f"Long MVP timeline ({data['time_to_mvp']:.0f} months) risks market window")
    if not weaknesses:
        weaknesses.append("Need to establish stronger competitive moat")

    # Opportunities
    if data["market_saturation"] < 40:
        opportunities.append("Low market saturation presents first-mover advantage")
    opportunities.append("AI/ML integration could differentiate from traditional competitors")
    opportunities.append("Strategic partnerships with established players for distribution")
    if data["marketing_spend"] < data["budget"] * 0.15:
        opportunities.append("Room to increase marketing spend for user acquisition")

    # Threats
    if data["market_saturation"] > 60:
        threats.append("Established competitors with larger budgets and user bases")
    threats.append("Economic downturn could impact fundraising prospects")
    threats.append("Regulatory changes in the target industry")
    if data["burn_rate"] > 100_000:
        threats.append(f"High burn rate (${data['burn_rate']:,.0f}/mo) requires quick revenue generation")

    # Action plan
    actions = []
    if runway < 12:
        actions.append(f"Extend runway: Reduce burn rate by 20% within 60 days")
    actions.append("Validate product-market fit with 50+ customer interviews in 30 days")
    if data["time_to_mvp"] > 6:
        actions.append("Accelerate MVP: Focus on core features only, ship in half the time")
    actions.append("Build strategic advisory board with industry domain experts")
    actions.append("Implement data-driven growth metrics and weekly KPI tracking")

    return {
        "verdict": verdict,
        "confidence_score": confidence,
        "SWOT": {
            "strengths": strengths[:3],
            "weaknesses": weaknesses[:3],
            "opportunities": opportunities[:3],
            "threats": threats[:3],
        },
        "competitors": [
            "Industry-specific incumbent (evaluate market leader)",
            "Emerging AI-native startups in adjacent space",
            "Open-source / community-driven alternatives"
        ],
        "action_plan": actions[:5],
    }
