"""Credit risk dashboard: model comparison, cut-off strategy, profit, fairness, monitoring, decline letters.

Run: streamlit run app/streamlit_app.py   (after python run_all.py and python -m src.public_exports)
The dashboard runs on aggregated grids (exports/public/), so it needs no applicant-level data.
If the row-level exports exist locally, an applicant lookup is added to the scorecard tab.
"""
import jsonfrom pathlib import Pathimport numpy as npimport pandas as pdimport plotly.graph_objects as goimport streamlit as stROOT = Path(__file__).resolve().parents[1]
EXP, REP = ROOT / "exports", ROOT / "reports"
PUB = EXP / "public"
LGD = 0.45

st.set_page_config(page_title="Credit Risk Scorecard", layout="wide")


@st.cache_data
def load():
    grids = {"Scorecard": pd.read_csv(PUB / "scorecard_grid.csv"), "LightGBM": pd.read_csv(PUB / "lgbm_grid.csv")}
    band = pd.read_csv(PUB / "score_band_summary.csv")
    points = pd.read_csv(EXP / "scorecard_points.csv")
    sc = json.loads((REP / "scorecard_metrics.json").read_text())
    lg = json.loads((REP / "lgbm_metrics.json").read_text())
    return grids, band, points, sc, lg


def cumulative(g: pd.DataFrame) -> pd.DataFrame:
    """Grid rows are ordered safest first; cumulative totals = approving everyone up to that row."""
    c = g[["n", "bads", "credit", "bad_credit"]].cumsum()
    c["approval_rate"] = c.n / g.n.sum()
    c["bad_rate"] = c.bads / c.n
    c["tpr"] = (g.bads.sum() - c.bads) / g.bads.sum()  # defaulters declined if we stop here
    c["fpr"] = ((g.n - g.bads).sum() - (c.n - c.bads)) / (g.n - g.bads).sum()
    return c


grids, band, points, sc, lg = load()


@st.cache_data
def load_upgrades():
    out = {n: pd.read_csv(REP / f"{n}.csv") for n in
           ["profit_curves", "calibration", "fairness_audit", "psi_features", "psi_score_distribution",
            "adverse_action_samples"]}
    out["profit"] = json.loads((REP / "profit_summary.json").read_text())
    out["fair"] = json.loads((REP / "fairness_summary.json").read_text())
    out["psi"] = json.loads((REP / "psi_summary.json").read_text())
    return out


U = load_upgrades()
g0 = grids["Scorecard"]
st.title("Credit risk scorecard: Home Credit holdout")
st.caption(f"{g0.n.sum():,} held-out applicants · bad rate {g0.bads.sum() / g0.n.sum():.2%} · "
           f"LGD {LGD:.0%}, EAD = loan amount")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["Model performance", "Cut-off strategy", "Scorecard", "Profit & calibration", "Fairness audit",
     "Monitoring (PSI)", "Decline letters"])

with tab1:
    c = st.columns(6)
    for i, (name, m) in enumerate([("Scorecard", sc["holdout"]), ("LightGBM", lg["holdout"])]):
        c[3 * i].metric(f"{name} AUC", f"{m['auc']:.3f}")
        c[3 * i + 1].metric(f"{name} Gini", f"{m['gini']:.3f}")
        c[3 * i + 2].metric(f"{name} KS", f"{m['ks']:.3f}")
    fig = go.Figure()
    for name, g in grids.items():
        cu = cumulative(g).iloc[::-1]
        fig.add_trace(go.Scatter(x=[0, *cu.fpr, 1], y=[0, *cu.tpr, 1], name=name))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(dash="dot", color="grey")))
    fig.update_layout(title="ROC curve (holdout)", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", height=420)
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(go.Figure(go.Bar(x=band.score_band_id, y=band.bad_rate)).update_layout(
        title="Bad rate by score band (1 = riskiest)", yaxis_tickformat=".0%", height=360), width="stretch")

with tab2:
    rate = st.slider("Approval rate", 0.30, 1.00, 0.80, 0.01)
    model = st.radio("Rank applicants by", ["Scorecard", "LightGBM"], horizontal=True)
    g = grids[model]
    cu = cumulative(g)
    i = int(np.searchsorted(cu.approval_rate.values, rate - 1e-9))
    i = min(i, len(cu) - 1)
    a = cu.iloc[i]
    loss_all, total_bads, all_bad = g.bad_credit.sum() * LGD, g.bads.sum(), g.bads.sum() / g.n.sum()
    k = st.columns(4)
    k[0].metric("Approved", f"{int(a.n):,} ({a.approval_rate:.1%})")
    k[1].metric("Bad rate of approved", f"{a.bad_rate:.2%}", f"{a.bad_rate - all_bad:+.2%}")
    k[2].metric("Defaulters declined", f"{1 - a.bads / total_bads:.1%}")
    k[3].metric("Credit loss avoided", f"{1 - a.bad_credit * LGD / loss_all:.1%}")
    if model == "Scorecard":
        st.write(f"Score cut-off: **{g.score.iloc[i]:.0f}** points")
    st.plotly_chart(go.Figure(go.Scatter(x=cu.approval_rate, y=cu.bad_rate)).add_vline(x=rate, line_dash="dot")
                    .update_layout(title="Bad rate of approved book vs approval rate", xaxis_tickformat=".0%",
                                   yaxis_tickformat=".1%", xaxis_range=[0.3, 1], height=380), width="stretch")
    st.caption("Computed from aggregated grids (one row per score point, or per 0.1% of applicants for LightGBM), "
               "so approval rates move in small steps.")

with tab3:
    st.write("Points per attribute bin. Scaling: 600 points at 50:1 good:bad odds, 20 points to double the odds.")
    feat = st.selectbox("Feature", sorted(points.feature.unique()))
    st.dataframe(points[points.feature == feat], width="stretch", hide_index=True)
    if (EXP / "fact_applications.csv").exists():  # local only: row-level data is not published
        with st.expander("Applicant lookup (local data)"):
            fact = pd.read_csv(EXP / "fact_applications.csv")
            reasons = pd.read_csv(EXP / "fact_reason_codes.csv")
            sid = st.selectbox("Applicant (SK_ID_CURR)", fact.SK_ID_CURR.head(2000))
            row = fact[fact.SK_ID_CURR == sid].iloc[0]
            c = st.columns(4)
            c[0].metric("Score", f"{row.score:.0f}")
            c[1].metric("PD (scorecard)", f"{row.pd_scorecard:.1%}")
            c[2].metric("PD (LightGBM)", f"{row.pd_lgbm:.1%}")
            c[3].metric("Actual outcome", "Defaulted" if row.defaulted else "Repaid")
            st.dataframe(reasons[reasons.SK_ID_CURR == sid][["rank", "feature", "shap_value"]], hide_index=True)

with tab4:
    margin = st.radio("Interest margin on a repaid loan", [0.05, 0.10, 0.15], index=1, horizontal=True,
                      format_func=lambda m: f"{m:.0%}")
    pc = U["profit_curves"]
    pc = pc[np.isclose(pc.margin, margin)]
    fig = go.Figure()
    for mdl, g in pc.groupby("model"):
        g = g.sort_values("approval_rate")
        fig.add_trace(go.Scatter(x=g.approval_rate, y=g.profit / 1e6, name=mdl))
    fig.update_layout(title=f"Expected profit vs approval rate (margin {margin:.0%}, LGD 45%)",
                      xaxis_tickformat=".0%", yaxis_title="profit (millions)", height=420)
    st.plotly_chart(fig, width="stretch")
    key = f"{margin:.2f}"
    rows = []
    for mdl in ["scorecard", "lgbm"]:
        r = U["profit"][f"{mdl}_margin_{key}"]
        rows.append({"model": mdl, "best approval rate": f"{r['best_approval_rate']:.1%}",
                     "profit at best (M)": r["profit_best_mn"], "approve everyone (M)": r["profit_approve_all_mn"],
                     "at 80% approval (M)": r["profit_at_80pct_mn"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    be = U["profit"][f"lgbm_isotonic_breakeven_rule_margin_{key}"]
    st.write(f"Break-even rule (approve if calibrated PD < m / (m + LGD) = {be['breakeven_pd']:.1%}): "
             f"approves {be['approval_rate']:.1%}, profit {be['profit_mn']:,.0f}M.")
    st.subheader("Calibration (evaluation half of the holdout)")
    st.dataframe(U["calibration"], hide_index=True, width="stretch")
    if (REP / "reliability.png").exists():
        st.image(str(REP / "reliability.png"), width=520)

with tab5:
    st.write(f"Policy audited: {U['fair']['policy']}. Gender, marital status and number of children are **not** "
             "model inputs; they are used here only to audit outcomes.")
    fa = U["fairness_audit"]
    attr = st.radio("Attribute", ["CODE_GENDER", "age_band"], horizontal=True)
    mdl = st.selectbox("Model", fa[fa.attribute == attr].model.unique())
    f = fa[(fa.attribute == attr) & (fa.model == mdl)]
    st.dataframe(f.drop(columns=["attribute", "model"]), hide_index=True, width="stretch")
    st.plotly_chart(go.Figure([go.Bar(x=f.group, y=f.approval_rate, name="approval rate"),
                               go.Bar(x=f.group, y=f.default_rate, name="actual default rate")]).update_layout(
        barmode="group", yaxis_tickformat=".0%", height=380), width="stretch")
    st.caption("Disparity ratio = group approval rate / most-approved group's rate (4/5 rule flags < 0.8). "
               "Equal-opportunity ratio uses approval rate among applicants who repaid.")

with tab6:
    ps = U["psi"]
    c = st.columns(3)
    c[0].metric("Score PSI, dev vs holdout", f"{ps['score']['holdout']['psi']:.4f}")
    c[1].metric("Score PSI, dev vs new batch", f"{ps['score']['kaggle_application_test']['psi']:.4f}")
    nf = ps["features"]["n_act"] + ps["features"]["n_stable"] + ps["features"]["n_watch"]
    c[2].metric("Features needing action", f"{ps['features']['n_act']} / {nf}")
    sd = U["psi_score_distribution"]
    st.plotly_chart(go.Figure([go.Bar(x=sd.score_bin, y=sd[c_], name=c_) for c_ in
                               ["development", "holdout", "kaggle_application_test"]]).update_layout(
        title="Score distribution by decile of the development sample", yaxis_tickformat=".0%", height=380),
        width="stretch")
    st.dataframe(U["psi_features"], hide_index=True, width="stretch")
    st.caption("PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 act. New batch = Kaggle application_test (48,744 applicants).")

with tab7:
    aa = U["adverse_action_samples"]
    st.write(f"{len(aa)} declined applicants. Reasons = the 3 scorecard features where the applicant lost the most points "
             f"vs the best bin. The LLM rewrite (Gemini) is accepted only if it passes length and protected-term checks "
             f"({int(aa.llm_used.sum())}/{len(aa)} passed); otherwise the template is used.")
    sid2 = st.selectbox("Declined applicant", aa.SK_ID_CURR)
    r = aa[aa.SK_ID_CURR == sid2].iloc[0]
    c1, c2 = st.columns(2)
    c1.subheader("Template letter")
    c1.text(r.template_letter)
    c2.subheader("LLM rewrite")
    c2.write(r.llm_letter if r.llm_used else "_(failed checks, template used)_")
