-- Leakage-free SQL feature engineering pipeline using CTEs & window functions.
-- Excludes expired and hospice discharges (cannot be acutely readmitted).
-- Longitudinal patient history uses strictly prior encounters (1 PRECEDING).

WITH valid_encounters AS (
    SELECT
        e.*,
        p.race,
        p.gender,
        COALESCE(dat.description, 'Unknown') AS admission_type_desc,
        COALESCE(ddd.description, 'Unknown') AS discharge_disposition_desc,
        COALESCE(das.description, 'Unknown') AS admission_source_desc
    FROM encounters e
    INNER JOIN patients p
        ON e.patient_nbr = p.patient_nbr
    LEFT JOIN dim_admission_type dat
        ON e.admission_type_id = dat.admission_type_id
    LEFT JOIN dim_discharge_disposition ddd
        ON e.discharge_disposition_id = ddd.discharge_disposition_id
    LEFT JOIN dim_admission_source das
        ON e.admission_source_id = das.admission_source_id
    WHERE COALESCE(ddd.is_excluded_outcome, 0) = 0
),

-- Strict lookback window over prior encounters for the same patient (zero leakage)
patient_history AS (
    SELECT
        encounter_id,
        ROW_NUMBER() OVER (
            PARTITION BY patient_nbr
            ORDER BY encounter_id
        ) - 1 AS prior_encounter_count,
        COALESCE(
            AVG(time_in_hospital) OVER (
                PARTITION BY patient_nbr
                ORDER BY encounter_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0.0
        ) AS prior_avg_los,
        COALESCE(
            MAX(time_in_hospital) OVER (
                PARTITION BY patient_nbr
                ORDER BY encounter_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS prior_max_los,
        COALESCE(
            SUM(readmitted_30d) OVER (
                PARTITION BY patient_nbr
                ORDER BY encounter_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS prior_readmit_30d_count,
        COALESCE(
            LAG(time_in_hospital, 1) OVER (
                PARTITION BY patient_nbr
                ORDER BY encounter_id
            ),
            time_in_hospital
        ) AS prev_encounter_los
    FROM valid_encounters
),

-- Pivot primary/secondary/tertiary ICD-9 clinical groups and comorbidity flags
diag_features AS (
    SELECT
        encounter_id,
        MAX(CASE WHEN diag_rank = 1 THEN icd9_group END) AS diag_1_group,
        MAX(CASE WHEN diag_rank = 2 THEN icd9_group END) AS diag_2_group,
        MAX(CASE WHEN diag_rank = 3 THEN icd9_group END) AS diag_3_group,
        MAX(CASE WHEN icd9_group = 'Circulatory' THEN 1 ELSE 0 END) AS has_circulatory_dx,
        MAX(CASE WHEN icd9_group = 'Respiratory' THEN 1 ELSE 0 END) AS has_respiratory_dx,
        MAX(CASE WHEN icd9_group = 'Diabetes' THEN 1 ELSE 0 END) AS has_diabetes_dx,
        MAX(CASE WHEN icd9_group = 'Genitourinary' THEN 1 ELSE 0 END) AS has_genitourinary_dx,
        MAX(CASE WHEN icd9_group = 'Neoplasms' THEN 1 ELSE 0 END) AS has_neoplasm_dx,
        COUNT(DISTINCT icd9_group) AS distinct_diag_groups
    FROM encounter_diagnoses
    GROUP BY encounter_id
),

-- Aggregate active antidiabetic prescriptions & dosage adjustments
med_features AS (
    SELECT
        encounter_id,
        COUNT(*) AS active_diabetes_drug_count,
        SUM(CASE WHEN dosage_status = 'Up' THEN 1 ELSE 0 END) AS med_dose_up_count,
        SUM(CASE WHEN dosage_status = 'Down' THEN 1 ELSE 0 END) AS med_dose_down_count,
        SUM(CASE WHEN dosage_status IN ('Up', 'Down') THEN 1 ELSE 0 END) AS med_dose_adjusted_count,
        COALESCE(MAX(CASE WHEN drug_name = 'insulin' THEN dosage_status END), 'No') AS insulin_status,
        COALESCE(MAX(CASE WHEN drug_name = 'metformin' THEN dosage_status END), 'No') AS metformin_status
    FROM encounter_medications
    GROUP BY encounter_id
)

SELECT
    ve.encounter_id,
    ve.patient_nbr,
    ve.readmitted_30d,

    -- Demographics (also retained for post-hoc fairness/equity audit)
    ve.race,
    ve.gender,
    ve.age_bracket,
    ve.age_midpoint,

    -- Encounter & discharge routing features
    ve.admission_type_id,
    ve.discharge_disposition_id,
    ve.admission_source_id,
    ve.payer_code,
    ve.medical_specialty,
    CASE WHEN ve.admission_type_id = 1 THEN 1 ELSE 0 END AS is_emergency_admit,
    CASE WHEN ve.admission_source_id = 7 THEN 1 ELSE 0 END AS admitted_from_er,
    CASE WHEN ve.discharge_disposition_id = 1 THEN 1 ELSE 0 END AS discharged_home,
    CASE WHEN ve.discharge_disposition_id = 6 THEN 1 ELSE 0 END AS discharged_home_health,
    CASE WHEN ve.discharge_disposition_id IN (3, 4, 22, 23, 24) THEN 1 ELSE 0 END AS discharged_snf_rehab,
    CASE WHEN ve.discharge_disposition_id = 7 THEN 1 ELSE 0 END AS left_ama,

    -- Clinical utilization & intensity
    ve.time_in_hospital,
    ve.num_lab_procedures,
    ve.num_procedures,
    ve.num_medications,
    ve.number_outpatient,
    ve.number_emergency,
    ve.number_inpatient,
    ve.number_diagnoses,
    (ve.number_outpatient + ve.number_emergency + ve.number_inpatient) AS total_prior_visits,
    ROUND(CAST(ve.num_lab_procedures AS REAL) / ve.time_in_hospital, 3) AS labs_per_day,
    ROUND(CAST(ve.num_medications AS REAL) / ve.time_in_hospital, 3) AS meds_per_day,
    ROUND(CAST(ve.num_procedures AS REAL) / ve.time_in_hospital, 3) AS procedures_per_day,
    CASE WHEN ve.number_inpatient > 0 THEN 1 ELSE 0 END AS had_prior_inpatient,

    -- Lab & glycemic indicators
    ve.max_glu_serum,
    ve.a1c_result,
    CASE WHEN ve.a1c_result != 'None' THEN 1 ELSE 0 END AS a1c_measured,
    CASE WHEN ve.a1c_result IN ('>7', '>8') THEN 1 ELSE 0 END AS a1c_elevated,
    CASE WHEN ve.max_glu_serum IN ('>200', '>300') THEN 1 ELSE 0 END AS glucose_elevated,
    CASE WHEN ve.med_change = 'Ch' THEN 1 ELSE 0 END AS med_changed_flag,
    CASE WHEN ve.diabetes_med = 'Yes' THEN 1 ELSE 0 END AS on_diabetes_med_flag,

    -- Strict longitudinal history from SQL window functions
    ph.prior_encounter_count,
    ROUND(ph.prior_avg_los, 3) AS prior_avg_los,
    ph.prior_max_los,
    ph.prior_readmit_30d_count,
    (ve.time_in_hospital - ph.prev_encounter_los) AS los_delta_from_prev,

    -- Diagnosis group features
    COALESCE(df.diag_1_group, 'Missing') AS diag_1_group,
    COALESCE(df.diag_2_group, 'Missing') AS diag_2_group,
    COALESCE(df.diag_3_group, 'Missing') AS diag_3_group,
    COALESCE(df.has_circulatory_dx, 0) AS has_circulatory_dx,
    COALESCE(df.has_respiratory_dx, 0) AS has_respiratory_dx,
    COALESCE(df.has_diabetes_dx, 0) AS has_diabetes_dx,
    COALESCE(df.has_genitourinary_dx, 0) AS has_genitourinary_dx,
    COALESCE(df.has_neoplasm_dx, 0) AS has_neoplasm_dx,
    COALESCE(df.distinct_diag_groups, 0) AS distinct_diag_groups,

    -- Antidiabetic medication regimen features
    COALESCE(mf.active_diabetes_drug_count, 0) AS active_diabetes_drug_count,
    COALESCE(mf.med_dose_up_count, 0) AS med_dose_up_count,
    COALESCE(mf.med_dose_down_count, 0) AS med_dose_down_count,
    COALESCE(mf.med_dose_adjusted_count, 0) AS med_dose_adjusted_count,
    COALESCE(mf.insulin_status, 'No') AS insulin_status,
    COALESCE(mf.metformin_status, 'No') AS metformin_status

FROM valid_encounters ve
INNER JOIN patient_history ph
    ON ve.encounter_id = ph.encounter_id
LEFT JOIN diag_features df
    ON ve.encounter_id = df.encounter_id
LEFT JOIN med_features mf
    ON ve.encounter_id = mf.encounter_id
ORDER BY ve.encounter_id;
