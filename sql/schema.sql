-- Session-local staging tables. Preserve CSV row order for the Python split.
CREATE TEMP TABLE application_train (
    row_num integer PRIMARY KEY,
    sk_id_curr bigint UNIQUE NOT NULL,
    target integer NOT NULL CHECK (target IN (0, 1)),
    amt_income_total double precision,
    amt_credit double precision,
    amt_annuity double precision,
    amt_goods_price double precision,
    ext_source_2 double precision,
    ext_source_3 double precision,
    name_contract_type text,
    name_income_type text
);

-- The history files can also contain customers outside application_train.
-- Day offsets and installment numbers can be written as decimals in the CSVs.
CREATE TEMP TABLE bureau (
    sk_id_curr bigint NOT NULL,
    sk_id_bureau bigint PRIMARY KEY,
    days_credit double precision,
    days_credit_update double precision,
    amt_credit_sum numeric,
    amt_credit_sum_debt numeric
);

-- Multiple rows can describe partial payments on the same installment.
-- Use exact decimal arithmetic when checking whether a balance was covered.
CREATE TEMP TABLE installments_payments (
    sk_id_curr bigint NOT NULL,
    sk_id_prev bigint NOT NULL,
    num_instalment_version double precision,
    num_instalment_number double precision,
    days_instalment double precision,
    days_entry_payment double precision,
    amt_instalment numeric,
    amt_payment numeric
);
