-- Day zero is the current application. Each history is reduced to one row
-- per applicant before joining so bureau loans cannot multiply payments.
WITH prior_loans AS (
    SELECT sk_id_curr,
           COUNT(*) AS bureau_count,
           -- Use exactly the same set of known balances for both totals.
           (SUM(amt_credit_sum_debt) FILTER (WHERE usable)
            / NULLIF(SUM(amt_credit_sum) FILTER (WHERE usable), 0)
           )::double precision AS debt_to_credit
    FROM (
        SELECT sk_id_curr, amt_credit_sum, amt_credit_sum_debt,
               amt_credit_sum > 0 AND amt_credit_sum_debt >= 0 AS usable
        FROM bureau
        WHERE days_credit < 0 AND days_credit_update < 0
    ) AS observed
    GROUP BY sk_id_curr
), payments AS (
    -- Without a transaction ID, treat identical records as one payment.
    -- This can undercount equal installments paid in parts on the same day.
    SELECT DISTINCT sk_id_curr, sk_id_prev, num_instalment_version,
           num_instalment_number, days_instalment, days_entry_payment,
           amt_instalment, amt_payment
    FROM installments_payments
    WHERE days_instalment < 0 AND days_entry_payment < 0
      AND num_instalment_version IS NOT NULL
      AND num_instalment_number IS NOT NULL
      AND amt_instalment > 0 AND amt_payment IS NOT NULL
), running AS (
    SELECT payments.*,
           SUM(amt_payment) OVER (
               PARTITION BY sk_id_curr, sk_id_prev, num_instalment_version,
                            num_instalment_number
               ORDER BY days_entry_payment
               RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS paid_to_date
    FROM payments
), settled AS (
    -- Use the first day the full amount was covered. Later top-ups do not
    -- change the settlement date. Exclude inconsistent terms and reversals.
    SELECT sk_id_curr, MIN(days_instalment) AS due_day,
           MIN(days_entry_payment) FILTER (WHERE paid_to_date >= amt_instalment)
               AS settled_day
    FROM running
    GROUP BY sk_id_curr, sk_id_prev, num_instalment_version, num_instalment_number
    HAVING MIN(days_instalment) = MAX(days_instalment)
       AND MIN(amt_instalment) = MAX(amt_instalment)
       AND MIN(amt_payment) >= 0
), prior_payments AS (
    -- Unsettled installments are excluded from both denominators.
    SELECT sk_id_curr,
           COUNT(*) AS paid_installments,
           AVG((settled_day > due_day)::integer)::double precision AS late_payment_rate,
           AVG(GREATEST(settled_day - due_day, 0)) AS mean_days_late
    FROM settled
    WHERE settled_day IS NOT NULL
    GROUP BY sk_id_curr
)
SELECT a.*,
       CASE WHEN amt_income_total > 0 THEN amt_credit / amt_income_total END AS credit_to_income,
       CASE WHEN amt_income_total > 0 THEN amt_annuity / amt_income_total END AS annuity_to_income,
       CASE WHEN amt_goods_price > 0 THEN amt_credit / amt_goods_price END AS credit_to_goods,
       CASE WHEN amt_credit > 0 THEN amt_annuity / amt_credit END AS annuity_to_credit,
       COALESCE(b.bureau_count, 0) AS bureau_count,
       b.debt_to_credit,
       COALESCE(p.paid_installments, 0) AS paid_installments,
       p.late_payment_rate,
       p.mean_days_late
FROM application_train AS a
LEFT JOIN prior_loans AS b USING (sk_id_curr)
LEFT JOIN prior_payments AS p USING (sk_id_curr)
ORDER BY a.row_num;
