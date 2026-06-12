"""
RetainIQ · AI Retention Copilot (Phase 7)

LLM-powered customer analyst that generates:
  - Churn explanation (what's driving the risk)
  - CLV explanation (what this customer is worth)
  - Segment explanation (behavioral context)
  - Recommended intervention (specific action plan)
  - Product recommendations (with reasoning)
  - Estimated business impact (quantified)

Output is formatted as a structured business analyst report.
"""

import json
from typing import Optional


SYSTEM_PROMPT = """You are a senior Customer Analytics Consultant at a top-tier retail analytics firm.

You produce concise, data-driven customer intelligence reports for retention managers.
Your reports are:
- Analytical and precise (use numbers, percentages, specific metrics)
- Action-oriented (every insight has a specific recommended action)
- Business-focused (always quantify revenue impact)
- Professionally formatted (use clear sections, no fluff)

Never use vague language. Every statement should be backed by the customer's actual data.
Format your response as a structured JSON object."""


def build_customer_context(customer_row: dict, recs: list, segment_desc: str) -> str:
    """Build a rich customer context string for the LLM."""
    return f"""
CUSTOMER PROFILE:
- Customer ID: {customer_row.get('Customer ID', 'Unknown')}
- Country: {customer_row.get('country', 'Unknown')}
- Loyalty Tier: {customer_row.get('loyalty_tier', 'Unknown')}
- Behavioral Segment: {customer_row.get('persona', 'Unknown')} — {segment_desc}

TRANSACTION METRICS:
- Recency: {customer_row.get('recency', 0):.0f} days since last purchase
- Frequency: {customer_row.get('frequency', 0):.0f} orders total
- Total Revenue: £{customer_row.get('monetary', 0):,.2f}
- Average Order Value: £{customer_row.get('aov', 0):,.2f}
- Purchase Velocity: {customer_row.get('velocity', 0):.2f} orders/month
- Tenure: {customer_row.get('tenure', 0):.0f} days as customer

PREDICTIVE SCORES:
- Churn Probability: {customer_row.get('pred_churn_prob', 0):.1%}
- Uplift Score (intervention responsiveness): {customer_row.get('uplift_score', 0):.3f}
- Engagement Score: {customer_row.get('engagement_score', 0):.3f}
- Loyalty Score: {customer_row.get('loyalty_score', 0):.3f}
- Dormancy Score: {customer_row.get('dormancy_score', 0):.3f}

CLV:
- Actual (historical) CLV: £{customer_row.get('actual_clv', 0):,.2f}
- Predicted 12-month CLV: £{customer_row.get('predicted_clv_12m', 0):,.2f}
- CLV Segment: {customer_row.get('clv_segment', 'Unknown')}

REVENUE TRENDS:
- Revenue Trend Slope: {customer_row.get('rev_trend_slope', 0):.2f} (positive = growing)
- Spend Trend: {customer_row.get('spend_trend', 0):.2f}
- Basket Growth Rate: {customer_row.get('basket_growth_rate', 0):.2f}
- Product Diversity Score: {customer_row.get('product_diversity', 0):.3f}

PRODUCT RECOMMENDATIONS (top 5):
{_format_recs(recs)}

TARGETING QUADRANT: {customer_row.get('targeting_quadrant', 'Unknown')}
"""


def _format_recs(recs: list) -> str:
    if not recs:
        return "  No recommendations available"
    lines = []
    for r in recs[:5]:
        lines.append(f"  {r.get('rank','?')}. {r.get('name','Unknown')} (Category: {r.get('category','?')})")
    return "\n".join(lines)


USER_PROMPT_TEMPLATE = """
Based on this customer profile, generate a comprehensive retention analyst report.

{customer_context}

Return a JSON object with EXACTLY these keys:

{{
  "executive_summary": "2-3 sentence summary of this customer's situation and urgency",
  "churn_analysis": {{
    "risk_level": "High/Medium/Low",
    "primary_drivers": ["driver 1", "driver 2", "driver 3"],
    "explanation": "2-3 sentences explaining WHY this customer is at risk"
  }},
  "clv_analysis": {{
    "value_tier": "Elite/High/Medium/Developing/Entry",
    "historical_value": "£X,XXX",
    "predicted_12m": "£X,XXX",
    "explanation": "1-2 sentences on what drives this customer's value"
  }},
  "segment_context": "2 sentences explaining what this behavioral segment means for retention strategy",
  "intervention": {{
    "recommended_action": "Specific action (e.g. Win-back email with 15% discount)",
    "channel": "Email/SMS/Phone/Push",
    "timing": "Within X days",
    "offer": "Specific offer or message",
    "rationale": "Why this specific action for this customer"
  }},
  "product_recommendations": {{
    "top_picks": ["Product 1", "Product 2", "Product 3"],
    "strategy": "Cross-sell/Upsell/Reactivation",
    "rationale": "Why these products for this customer"
  }},
  "business_impact": {{
    "revenue_at_risk": "£X,XXX (12-month predicted CLV if churned)",
    "retention_value": "£X,XXX (expected gain if retained)",
    "priority_score": "1-10",
    "action_urgency": "Immediate/This Week/This Month/Routine"
  }}
}}

Return ONLY valid JSON. No markdown, no preamble.
"""


async def generate_customer_report_async(customer_row: dict, recs: list,
                                          segment_desc: str = "") -> dict:
    """
    Generate AI analyst report using Anthropic API (async version for Streamlit).
    """
    import httpx

    customer_context = build_customer_context(customer_row, recs, segment_desc)
    user_prompt = USER_PROMPT_TEMPLATE.format(customer_context=customer_context)

    payload = {
        "model":      "claude-sonnet-4-20250514",
        "max_tokens": 1000,
        "system":     SYSTEM_PROMPT,
        "messages":   [{"role": "user", "content": user_prompt}],
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={"Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            text = "".join(
                block.get("text", "") for block in data.get("content", [])
                if block.get("type") == "text"
            )
            # Strip potential markdown fences
            text = text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return json.loads(text.strip())
    except Exception as e:
        return _fallback_report(customer_row, str(e))


def _fallback_report(customer_row: dict, error: str = "") -> dict:
    """Rule-based fallback report when API is unavailable."""
    churn_prob = customer_row.get('pred_churn_prob', 0.5)
    clv = customer_row.get('predicted_clv_12m', 0)
    recency = customer_row.get('recency', 90)
    tier = customer_row.get('loyalty_tier', 'Silver')

    risk_level = "High" if churn_prob > 0.6 else "Medium" if churn_prob > 0.35 else "Low"
    urgency = "Immediate" if churn_prob > 0.7 else "This Week" if churn_prob > 0.5 else "This Month"

    drivers = []
    if recency > 90:
        drivers.append(f"High recency ({recency:.0f} days since last purchase)")
    if customer_row.get('freq_trend_slope', 0) < 0:
        drivers.append("Declining purchase frequency trend")
    if customer_row.get('rev_trend_slope', 0) < 0:
        drivers.append("Negative revenue trend")
    if customer_row.get('dormancy_score', 0) > 0.7:
        drivers.append("High dormancy score")
    if not drivers:
        drivers = ["Moderate recency", "Below-average engagement"]

    return {
        "executive_summary": (
            f"Customer shows {risk_level.lower()} churn risk ({churn_prob:.0%}) "
            f"with £{clv:,.0f} predicted 12-month value. "
            f"{urgency} action recommended."
        ),
        "churn_analysis": {
            "risk_level":    risk_level,
            "primary_drivers": drivers[:3],
            "explanation":   f"Recency of {recency:.0f} days is the primary churn signal. "
                             f"Combined with trend analysis, this customer requires {urgency.lower()} attention."
        },
        "clv_analysis": {
            "value_tier":      customer_row.get('clv_segment', 'Medium'),
            "historical_value": f"£{customer_row.get('actual_clv', 0):,.0f}",
            "predicted_12m":   f"£{clv:,.0f}",
            "explanation":     f"{tier} tier customer with £{customer_row.get('aov',0):,.0f} average order value."
        },
        "segment_context": (
            f"This customer belongs to the {customer_row.get('persona','Unknown')} segment. "
            f"Standard retention protocols apply."
        ),
        "intervention": {
            "recommended_action": "Personalised win-back email with time-limited offer",
            "channel":  "Email",
            "timing":   urgency,
            "offer":    f"15% discount valid for 14 days",
            "rationale": f"Moderate-risk customer with sufficient CLV to justify targeted spend."
        },
        "product_recommendations": {
            "top_picks": ["See recommendations tab for personalised picks"],
            "strategy":  "Reactivation",
            "rationale": "Recommend most affinity-matched items based on purchase history."
        },
        "business_impact": {
            "revenue_at_risk":   f"£{clv:,.0f}",
            "retention_value":   f"£{clv * 0.25:,.0f}",
            "priority_score":    str(min(10, int(churn_prob * 10) + 3)),
            "action_urgency":    urgency,
        },
        "_note": f"Rule-based fallback (API error: {error[:100]})" if error else "Rule-based fallback"
    }
