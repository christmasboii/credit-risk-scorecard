-- Customer-level aggregates from the six behavioural tables.
-- One row per SK_ID_CURR. All DAYS_* columns are relative to the application date (negative = past).

WITH
-- Credit bureau: loans held at other lenders --------------------------------------------
bb AS (
    SELECT
        SK_ID_BUREAU,
        COUNT(*)                                                     AS bb_months,
        AVG(CASE WHEN STATUS IN ('1','2','3','4','5') THEN 1 ELSE 0 END) AS bb_dpd_share,
        MAX(CASE WHEN STATUS IN ('2','3','4','5') THEN 1 ELSE 0 END) AS bb_dpd30_ever
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
),
bureau_agg AS (
    SELECT
        b.SK_ID_CURR,
        COUNT(*)                                                         AS bur_n_loans,
        SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)        AS bur_n_active,
        SUM(CASE WHEN CREDIT_ACTIVE = 'Bad debt' OR CREDIT_ACTIVE = 'Sold' THEN 1 ELSE 0 END) AS bur_n_bad_or_sold,
        AVG(DAYS_CREDIT)                                                 AS bur_days_credit_mean,
        MAX(DAYS_CREDIT)                                                 AS bur_days_credit_last,
        SUM(CASE WHEN DAYS_CREDIT > -365 THEN 1 ELSE 0 END)              AS bur_n_loans_last_year,
        SUM(AMT_CREDIT_SUM)                                              AS bur_credit_sum,
        SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_CREDIT_SUM_DEBT END) AS bur_active_debt,
        SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_CREDIT_SUM_DEBT END)
            / NULLIF(SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN AMT_CREDIT_SUM END), 0) AS bur_active_debt_ratio,
        MAX(AMT_CREDIT_MAX_OVERDUE)                                      AS bur_max_overdue,
        SUM(AMT_CREDIT_SUM_OVERDUE)                                      AS bur_overdue_now,
        MAX(CREDIT_DAY_OVERDUE)                                          AS bur_max_days_overdue_now,
        SUM(CNT_CREDIT_PROLONG)                                          AS bur_n_prolong,
        AVG(bb.bb_dpd_share)                                             AS bur_bb_dpd_share,
        MAX(bb.bb_dpd30_ever)                                            AS bur_bb_dpd30_ever
    FROM bureau b
    LEFT JOIN bb USING (SK_ID_BUREAU)
    GROUP BY b.SK_ID_CURR
),
-- Previous Home Credit applications -----------------------------------------------------
prev_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                             AS prev_n_apps,
        AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0 END) AS prev_approved_rate,
        AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused'  THEN 1.0 ELSE 0 END) AS prev_refused_rate,
        SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' AND DAYS_DECISION > -365 THEN 1 ELSE 0 END) AS prev_n_refused_last_year,
        AVG(AMT_APPLICATION)                                                 AS prev_amt_application_mean,
        AVG(AMT_CREDIT / NULLIF(AMT_APPLICATION, 0))                         AS prev_credit_to_app_mean,
        MAX(DAYS_DECISION)                                                   AS prev_days_last_decision,
        AVG(CNT_PAYMENT)                                                     AS prev_term_mean,
        AVG(CASE WHEN NAME_YIELD_GROUP = 'high' THEN 1.0 ELSE 0 END)         AS prev_high_yield_share
    FROM previous_application
    GROUP BY SK_ID_CURR
),
-- Instalment repayment behaviour -------------------------------------------------------
inst_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                              AS inst_n,
        AVG(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0 END) AS inst_late_share,
        AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0))                AS inst_days_late_mean,
        MAX(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT)                             AS inst_days_late_max,
        AVG(CASE WHEN AMT_PAYMENT < AMT_INSTALMENT * 0.99 THEN 1.0 ELSE 0 END) AS inst_underpaid_share,
        SUM(AMT_PAYMENT) / NULLIF(SUM(AMT_INSTALMENT), 0)                     AS inst_paid_ratio,
        AVG(CASE WHEN DAYS_INSTALMENT > -365
                 THEN CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0 END END) AS inst_late_share_last_year
    FROM installments_payments
    GROUP BY SK_ID_CURR
),
-- Credit card balances ------------------------------------------------------------------
cc_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                              AS cc_months,
        AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0))                 AS cc_util_mean,
        MAX(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0))                 AS cc_util_max,
        AVG(CASE WHEN MONTHS_BALANCE >= -6
                 THEN AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0) END)   AS cc_util_last6m,
        AVG(AMT_DRAWINGS_ATM_CURRENT)                                         AS cc_atm_drawings_mean,
        MAX(SK_DPD_DEF)                                                       AS cc_max_dpd_def,
        AVG(CASE WHEN SK_DPD_DEF > 0 THEN 1.0 ELSE 0 END)                     AS cc_dpd_share
    FROM credit_card_balance
    GROUP BY SK_ID_CURR
),
-- POS / cash loan monthly status --------------------------------------------------------
pos_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*)                                                 AS pos_months,
        AVG(CASE WHEN SK_DPD_DEF > 0 THEN 1.0 ELSE 0 END)         AS pos_dpd_share,
        MAX(SK_DPD_DEF)                                          AS pos_max_dpd_def,
        AVG(CNT_INSTALMENT_FUTURE)                               AS pos_future_inst_mean
    FROM POS_CASH_balance
    GROUP BY SK_ID_CURR
)
SELECT
    a.*,
    bureau_agg.* EXCLUDE (SK_ID_CURR),
    prev_agg.*   EXCLUDE (SK_ID_CURR),
    inst_agg.*   EXCLUDE (SK_ID_CURR),
    cc_agg.*     EXCLUDE (SK_ID_CURR),
    pos_agg.*    EXCLUDE (SK_ID_CURR)
FROM {base_table} a
LEFT JOIN bureau_agg USING (SK_ID_CURR)
LEFT JOIN prev_agg   USING (SK_ID_CURR)
LEFT JOIN inst_agg   USING (SK_ID_CURR)
LEFT JOIN cc_agg     USING (SK_ID_CURR)
LEFT JOIN pos_agg    USING (SK_ID_CURR)
