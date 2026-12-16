# Case study: from a credit score to a lending decision

**Situation.** A consumer lender (Home Credit data: 307,511 applications, 8.07% default) needs to decide who gets
a loan. A good AUC is not a decision: the lender needs a cut-off, a reason for every decline, evidence the model
is fair, and a way to know when it stops working.

**Approach.**
1. Built 172 customer features in SQL from 7 tables (~58M rows) and trained two models: a WoE logistic scorecard
   (explainable, points-based) and a LightGBM challenger.
2. Checked whether the predicted probabilities can be trusted as probabilities (calibration), then priced each
   decision: a repaid loan earns the margin, a default loses 45% of the amount.
3. Audited approval rates by gender and age, tested a mitigation, and measured drift on a 48,744-applicant batch.
4. Generated decline letters with the top 3 scorecard reasons, with an optional LLM rewrite that is checked for
   protected terms before use.

**Findings.**
| | Result |
|---|---|
| Accuracy | Holdout AUC 0.762 (scorecard), 0.793 (LightGBM); both calibrated (ECE 0.005) |
| Money | Profit-max cut-off: 1,186M vs 1,076M approve-all (+10.2%) at 10% margin; best approval rate 72% to 95% depending on margin |
| Risk | At 80% approval, LightGBM avoids 54% of credit losses (scorecard 46%) |
| Fairness | Gender ratio 0.95; under-30s at 0.795 under the scorecard (4/5 rule borderline), 0.847 under LightGBM |
| Stability | Score PSI 0.005 on the new batch; one feature (loan term) drifted (PSI 0.74) |

**What I had to fix along the way.** Gender was the #2 driver of the first LightGBM model and marital status was
in the scorecard; both were removed with almost no accuracy cost. Several scorecard attributes gave more points to
riskier bins; a sign-consistent refit fixed that. Removing age proxies did not improve age fairness, so I reported
that rather than claiming a fix.

**Recommendation.** Set the cut-off from the profit curve using the real margin and LGD, not a fixed approval rate.
Use the LightGBM ranking (more accurate and fairer to young applicants) with SHAP reasons if the regulator accepts it;
otherwise keep the scorecard and add a manual-review band just below the cut-off. Monitor PSI monthly and review the
loan-term bins before scoring a cash-loan-heavy book.
