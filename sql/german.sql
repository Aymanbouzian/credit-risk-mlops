-- Use only application fields. This quotient excludes interest and fees.
SELECT row_num,
       1.0 * amount / NULLIF(months, 0) AS principal_per_month,
       CASE WHEN months <= 12 THEN '01-12'
            WHEN months <= 24 THEN '13-24'
            WHEN months <= 36 THEN '25-36'
            ELSE '37+' END AS term_band,
       amount * months AS amount_x_months
FROM applications
ORDER BY row_num;
