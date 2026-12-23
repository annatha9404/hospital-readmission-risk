-- Normalized relational schema for UCI Diabetes 130-US Hospitals (1999-2008)

DROP TABLE IF EXISTS encounter_medications;
DROP TABLE IF EXISTS encounter_diagnoses;
DROP TABLE IF EXISTS encounters;
DROP TABLE IF EXISTS patients;
DROP TABLE IF EXISTS dim_admission_type;
DROP TABLE IF EXISTS dim_discharge_disposition;
DROP TABLE IF EXISTS dim_admission_source;

CREATE TABLE dim_admission_type (
    admission_type_id INTEGER PRIMARY KEY,
    description TEXT NOT NULL
);

CREATE TABLE dim_discharge_disposition (
    discharge_disposition_id INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    is_excluded_outcome INTEGER NOT NULL DEFAULT 0 -- 1 for Expired or Hospice
);

CREATE TABLE dim_admission_source (
    admission_source_id INTEGER PRIMARY KEY,
    description TEXT NOT NULL
);

CREATE TABLE patients (
    patient_nbr INTEGER PRIMARY KEY,
    race TEXT NOT NULL,
    gender TEXT NOT NULL
);

CREATE TABLE encounters (
    encounter_id INTEGER PRIMARY KEY,
    patient_nbr INTEGER NOT NULL,
    age_bracket TEXT NOT NULL,
    age_midpoint REAL NOT NULL,
    admission_type_id INTEGER,
    discharge_disposition_id INTEGER,
    admission_source_id INTEGER,
    time_in_hospital INTEGER NOT NULL,
    payer_code TEXT NOT NULL,
    medical_specialty TEXT NOT NULL,
    num_lab_procedures INTEGER NOT NULL,
    num_procedures INTEGER NOT NULL,
    num_medications INTEGER NOT NULL,
    number_outpatient INTEGER NOT NULL,
    number_emergency INTEGER NOT NULL,
    number_inpatient INTEGER NOT NULL,
    number_diagnoses INTEGER NOT NULL,
    max_glu_serum TEXT NOT NULL,
    a1c_result TEXT NOT NULL,
    med_change TEXT NOT NULL,
    diabetes_med TEXT NOT NULL,
    readmitted TEXT NOT NULL,
    readmitted_30d INTEGER NOT NULL,
    FOREIGN KEY (patient_nbr) REFERENCES patients (patient_nbr),
    FOREIGN KEY (admission_type_id) REFERENCES dim_admission_type (admission_type_id),
    FOREIGN KEY (discharge_disposition_id) REFERENCES dim_discharge_disposition (discharge_disposition_id),
    FOREIGN KEY (admission_source_id) REFERENCES dim_admission_source (admission_source_id)
);

CREATE TABLE encounter_diagnoses (
    encounter_id INTEGER NOT NULL,
    diag_rank INTEGER NOT NULL,
    icd9_code TEXT NOT NULL,
    icd9_group TEXT NOT NULL,
    PRIMARY KEY (encounter_id, diag_rank),
    FOREIGN KEY (encounter_id) REFERENCES encounters (encounter_id)
);

CREATE TABLE encounter_medications (
    encounter_id INTEGER NOT NULL,
    drug_name TEXT NOT NULL,
    dosage_status TEXT NOT NULL,
    PRIMARY KEY (encounter_id, drug_name),
    FOREIGN KEY (encounter_id) REFERENCES encounters (encounter_id)
);

CREATE INDEX idx_encounters_patient ON encounters (patient_nbr, encounter_id);
CREATE INDEX idx_encounters_discharge ON encounters (discharge_disposition_id);
CREATE INDEX idx_diag_encounter ON encounter_diagnoses (encounter_id);
CREATE INDEX idx_med_encounter ON encounter_medications (encounter_id);
