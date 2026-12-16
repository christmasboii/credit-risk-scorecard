"""Adverse-action (decline) reasons for applicants below the scorecard cut-off.

Reason selection is deterministic and uses the scorecard itself (the usual method for points-based
scorecards): for every feature, points lost = best possible points for that feature - points earned.
The 3 features with the largest shortfall become the principal reasons.

Wording: a fixed template always works. Optionally Gemini (free tier) rewrites the same three reasons
into a short, polite letter paragraph. The LLM gets only the reason texts (no raw data, no protected
attributes), output is cached, and anything that fails a check falls back to the template.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, FEATURES_PATH, ID, MODELS_DIR, REPORTS_DIR, ROOT

REASONS = {
    "EXT_SOURCE_MEAN": "Low credit scores from external credit bureaus",
    "EXT_SOURCE_1": "Low credit score from external bureau 1",
    "EXT_SOURCE_2": "Low credit score from external bureau 2",
    "EXT_SOURCE_3": "Low credit score from external bureau 3",
    "EXT_SOURCE_MIN": "At least one low external credit score",
    "bur_days_credit_mean": "Limited length of credit history with other lenders",
    "bur_active_debt_ratio": "High outstanding balance on existing loans with other lenders",
    "bur_n_active": "Number of active loans with other lenders",
    "bur_max_overdue": "Past overdue amounts on loans with other lenders",
    "bur_n_loans_last_year": "Many new loans taken with other lenders in the last year",
    "DAYS_EMPLOYED": "Short time in current employment",
    "FLAG_NOT_EMPLOYED": "No current employment reported",
    "OCCUPATION_TYPE": "Occupation category associated with higher repayment risk",
    "ORGANIZATION_TYPE": "Employer sector associated with higher repayment risk",
    "NAME_INCOME_TYPE": "Income source associated with higher repayment risk",
    "NAME_EDUCATION_TYPE": "Education level associated with higher repayment risk",
    "prev_credit_to_app_mean": "Past applications were approved for less than requested",
    "prev_refused_rate": "High share of previous applications refused",
    "prev_approved_rate": "Low share of previous applications approved",
    "prev_high_yield_share": "Previous loans were mostly in high-interest products",
    "CREDIT_TO_GOODS": "Loan amount is high relative to the price of the goods financed",
    "CREDIT_TERM_MONTHS": "Requested loan term and instalment structure",
    "cc_util_last6m": "High credit card utilisation in the last 6 months",
    "cc_util_max": "Credit card balances have reached or exceeded the limit",
    "cc_atm_drawings_mean": "Frequent cash withdrawals on credit cards",
    "inst_late_share_last_year": "Late instalment payments in the last 12 months",
    "inst_late_share": "History of late instalment payments",
    "pos_months": "Short repayment history on point-of-sale loans",
    "REGION_RATING_CLIENT_W_CITY": "Regional risk rating of the applicant's city",
    "REGION_POPULATION_RELATIVE": "Regional characteristics of the applicant's address",
    "DAYS_LAST_PHONE_CHANGE": "Recent change of phone number",
    "DAYS_ID_PUBLISH": "Recently re-issued identity document",
    "DAYS_REGISTRATION": "Recent change of registration details",
    "FLOORSMAX_AVG": "Housing characteristics of the applicant's address",
    "FLAG_DOCUMENT_3": "Supporting document not provided",
    "REG_CITY_NOT_LIVE_CITY": "Registered address differs from city of residence",
    "OWN_CAR_AGE": "Vehicle ownership details",
}
BANNED = re.compile(r"\b(gender|sex|male|female|marital|married|single|divorced|widow|children|age|old|young|religio|race)\w*",
                    re.I)


def reason_text(feature: str) -> str:
    return REASONS.get(feature, feature.replace("_", " ").lower().capitalize())


def template_letter(reasons: list[str]) -> str:
    lines = "\n".join(f"  {i}. {r}" for i, r in enumerate(reasons, 1))
    return ("We are unable to approve your application at this time. The principal reasons were:\n"
            f"{lines}\nYou may request a copy of the information used in this decision.")


def top_reasons(row: pd.Series, binnings: dict, features: list[str], points: pd.DataFrame, k: int = 3) -> list[str]:
    best = points.groupby("feature").points.max()
    short = {}
    for f in features:
        v = row[f]
        if binnings[f].kind == "numeric":
            v = np.nan if pd.isna(v) else float(v)
        b = binnings[f].assign(pd.Series([v], dtype=float if binnings[f].kind == "numeric" else object))[0]
        earned = points[(points.feature == f) & (points.bin == b)].points
        short[f] = best[f] - (earned.iloc[0] if len(earned) else best[f])
    return [f for f, s in sorted(short.items(), key=lambda x: -x[1]) if s > 0][:k]


def llm_letter(reasons: list[str], cache: Path) -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    prompt = ("Rewrite these credit decline reasons as one short, polite, plain-English paragraph to the applicant "
              "(max 70 words). Use only the reasons given, in the same order; do not invent reasons, numbers or advice "
              "about protected characteristics. Reasons: " + "; ".join(reasons))
    h = cache / f"{hashlib.sha256(prompt.encode()).hexdigest()[:24]}.txt"
    if h.exists():
        return h.read_text(encoding="utf-8")
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))
    for attempt in range(4):
        try:
            text = client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                                                  contents=prompt).text.strip()
            h.write_text(text, encoding="utf-8")
            return text
        except Exception:  # noqa: BLE001
            time.sleep(2 ** attempt * 3)
    return None


def check_letter(text: str | None, reasons: list[str]) -> bool:
    return bool(text) and len(text.split()) <= 110 and not BANNED.search(text)


def main(n: int = 40) -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    m = pickle.loads((MODELS_DIR / "scorecard.pkl").read_bytes())
    points = pd.read_csv(REPORTS_DIR / "scorecard_points.csv")
    cut = json.loads((REPORTS_DIR / "profit_summary.json").read_text())["scorecard_margin_0.10"]["best_cutoff"]
    sc = pd.read_parquet(DATA_DIR / "preds_scorecard.parquet")
    feats = pd.read_parquet(FEATURES_PATH).merge(sc[[ID, "score"]], on=ID)
    declined = feats[feats.score < cut].sample(n, random_state=7)
    rows = []
    for _, r in declined.iterrows():
        fs = top_reasons(r, m["binnings"], m["features"], points)
        texts = [reason_text(f) for f in fs]
        llm = llm_letter(texts, cache)
        ok = check_letter(llm, texts)
        rows.append({ID: r[ID], "score": r.score, "reason_1": fs[0] if fs else "", "reason_2": fs[1] if len(fs) > 1 else "",
                     "reason_3": fs[2] if len(fs) > 2 else "", "template_letter": template_letter(texts),
                     "llm_letter": llm if ok else "", "llm_used": ok})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "adverse_action_samples.csv", index=False)
    print(f"{len(out)} declined applicants; LLM letters accepted: {out.llm_used.sum()} / {len(out)}")
    print(out.reason_1.value_counts().head(5))
    print(out.iloc[0].template_letter, "\n---\n", out.iloc[0].llm_letter)


if __name__ == "__main__":
    main()
