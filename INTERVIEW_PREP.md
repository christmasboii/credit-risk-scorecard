# Interview prep: credit risk scorecard

**1. Why build a logistic scorecard when LightGBM is more accurate?**
Regulators and credit committees need to see why each applicant was declined and that the model behaves sensibly.
A WoE scorecard gives a points table anyone can audit. LightGBM is the challenger: it shows what accuracy is left
on the table (AUC 0.793 vs 0.762, 14% lower realised loss at 80% approval), which informs whether to move.

**2. What is WoE / IV and why bin monotonically?**
WoE = ln(% goods / % bads) in a bin; IV sums (% goods − % bads) × WoE and measures a feature's separating power.
Monotonic bins make the points move in one direction (more risk, fewer points), which is explainable and less overfit.
I refit binning inside each CV fold so the CV score isn't leaky.

**3. What was the sign-consistency problem?**
After selection, some features had positive coefficients on WoE because of collinearity, so riskier bins earned more
points. I iteratively dropped the worst-signed feature and refit until all signs were right (6 dropped, AUC −0.0004).

**4. How did you choose the cut-off?**
Expected profit per loan: margin × amount if repaid, −LGD × amount if defaulted. I swept the cut-off and took the
maximum. With calibrated PDs this matches the break-even rule PD < m / (m + LGD) = 18.2% at 10% margin, which got
within 0.5% of the searched optimum. At 10% margin profit is +10.2% vs approving everyone.

**5. Why check calibration if AUC is good?**
AUC only ranks. The profit rule, expected loss and pricing use the PD's level. Both models were already calibrated
(mean PD 7.99% vs 8.07% observed, ECE 0.005); isotonic and Platt did not help, so I didn't add them.

**6. How did you handle protected attributes?**
Gender was the #2 SHAP driver in the first model and marital status was in the scorecard. Both, plus number of
children, are excluded from training and kept only to audit outcomes. AUC barely changed (< 0.002).

**7. What did the fairness audit show?**
Gender approval ratio 0.95. Under-30s were at 0.795 under the scorecard, at the 4/5-rule line, and 0.847 under
LightGBM. Their real default rate is 11.6% vs 5.0% for 60+. Removing age-proxy features didn't help (AUC down,
ratio slightly worse), so the honest answer is a policy lever (review band) rather than a model tweak.

**8. What is PSI and what did you find?**
Population Stability Index = Σ (actual% − expected%) × ln(actual% / expected%) over bins. Score PSI on the new batch
was 0.005 (stable), but loan term had PSI 0.74: the new batch is 99% cash loans with shorter terms. I'd review the
term bins before using the model on that mix.

**9. How do the decline letters work, and how do you stop the LLM saying something wrong?**
Reasons come from the scorecard: the 3 features where the applicant lost the most points vs the best bin. The LLM
only rewrites the wording. Its output is rejected if it is too long or contains protected terms, and the template is
used instead. 40/40 samples passed. The LLM never chooses the reasons.

**10. What are the main limitations?**
No reject inference (only booked loans have outcomes), assumed margin and LGD, no funding cost or time value,
and an unpublished default definition and currency. In production I'd add reject inference, real LGD by product,
and a challenger rollout with a holdout group.
