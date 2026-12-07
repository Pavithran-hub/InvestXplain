"""Live end-to-end demo of InvestXplain Stages 1-5 (headless)."""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import stage1_input, stage2_risk, stage3_allocation
import stage4_recommendation, stage5_discussion

fd = {"age": 34, "income": 1200000, "savings": 300000,
      "investment_horizon_years": 12, "risk_appetite": "Moderate",
      "goals": ["wealth_growth"]}

print("=" * 70)
print("STAGE 1 -> feature vector")
fv = stage1_input.buildUserProfile(fd)
print(fv.to_string())

print("=" * 70)
print("STAGE 2 -> risk + SHAP explanation")
risk = stage2_risk.classifyRisk(fv)
expl = stage2_risk.explainRisk(fv)
print("Risk category:", risk)
print("Class probabilities:", {k: round(v, 3) for k, v in expl["class_probabilities"].items()})
print("Top SHAP contributions:")
for c in expl["contributions"][:5]:
    print(f"   {c['feature']:35s} value={c['value']:>10.2f}  contribution={c['contribution']:+.3f}")
print("text_summary:", expl["text_summary"])

print("=" * 70)
print("STAGE 3 -> allocation")
alloc = stage3_allocation.allocateAssets(risk)
print(alloc)

print("=" * 70)
print("STAGE 4 -> recommendations")
recs = stage4_recommendation.buildRecommendations(risk, alloc)
for r in recs:
    print(f"- {r.name} ({r.ticker}) [{r.kind}/{r.bucket}] wt={r.target_weight_pct:.1f}% score={r.score}")
    print(f"    {r.explanation}")

print("=" * 70)
print("STAGE 5 -> present + discuss + approval gate")
print(stage5_discussion.presentRecommendation(recs))
ctx = {"risk_category": risk, "allocation": alloc, "recommendations": recs}
print("Q: Why these picks?")
print("A:", stage5_discussion.discussRecommendation("Why did you pick these?", ctx))