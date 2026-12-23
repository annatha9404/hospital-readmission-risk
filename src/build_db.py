"""Build normalized SQLite database from raw UCI CSVs and verify SQL feature pipeline."""

from __future__ import annotations

import csv
import pathlib
import sqlite3

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CSV = RAW_DIR / "diabetic_data.csv"
IDS_CSV = RAW_DIR / "IDS_mapping.csv"
DB_PATH = PROJECT_ROOT / "data" / "hospital.db"
SCHEMA_SQL = PROJECT_ROOT / "sql" / "schema.sql"
FEATURES_SQL = PROJECT_ROOT / "sql" / "build_features.sql"

# Discharge dispositions indicating death or hospice (cannot be acutely readmitted)
EXCLUDED_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}

AGE_MIDPOINT_MAP = {
    "[0-10)": 5.0,
    "[10-20)": 15.0,
    "[20-30)": 25.0,
    "[30-40)": 35.0,
    "[40-50)": 45.0,
    "[50-60)": 55.0,
    "[60-70)": 65.0,
    "[70-80)": 75.0,
    "[80-90)": 85.0,
    "[90-100)": 95.0,
}

MEDICATION_COLS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]


def map_icd9_group(code: str) -> str:
    """Map raw ICD-9 diagnosis code into standard clinical categories (Strack et al., 2014)."""
    if not code or code == "?":
        return "Missing"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "External_Supplementary"
    try:
        val = float(code)
    except ValueError:
        return "Other"

    if 390 <= val <= 459 or val == 785:
        return "Circulatory"
    if 460 <= val <= 519 or val == 786:
        return "Respiratory"
    if 520 <= val <= 579 or val == 787:
        return "Digestive"
    if 250 <= val < 251:
        return "Diabetes"
    if 800 <= val <= 999:
        return "Injury"
    if 710 <= val <= 739:
        return "Musculoskeletal"
    if 580 <= val <= 629 or val == 788:
        return "Genitourinary"
    if 140 <= val <= 239:
        return "Neoplasms"
    return "Other"


def parse_ids_mapping(path: pathlib.Path) -> dict[str, list[tuple[int, str]]]:
    """Parse multi-section IDS_mapping.csv into dimension table records."""
    sections: dict[str, list[tuple[int, str]]] = {}
    current_key: str | None = None

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or (not row[0].strip() and (len(row) < 2 or not row[1].strip())):
                current_key = None
                continue
            col0 = row[0].strip()
            col1 = row[1].strip() if len(row) > 1 else ""
            if col0.endswith("_id") and col1 == "description":
                current_key = col0
                sections[current_key] = []
            elif current_key is not None and col0.isdigit():
                sections[current_key].append((int(col0), col1 or "NULL"))

    return sections


def build_database(
    data_csv: pathlib.Path = DATA_CSV,
    ids_csv: pathlib.Path = IDS_CSV,
    db_path: pathlib.Path = DB_PATH,
) -> pathlib.Path:
    """Create and populate the normalized SQLite hospital database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    # keep_default_na=False preserves literal 'None' in A1Cresult / max_glu_serum
    df = pd.read_csv(data_csv, keep_default_na=False)
    # Normalize missing markers
    df["race"] = df["race"].replace("?", "Unknown")
    df["gender"] = df["gender"].replace("Unknown/Invalid", "Unknown")
    df["payer_code"] = df["payer_code"].replace("?", "Unknown")
    df["medical_specialty"] = df["medical_specialty"].replace("?", "Unknown")

    # Collapse rare medical specialties into 'Other_Specialty' (keep top 12 + Unknown)
    top_specialties = set(df["medical_specialty"].value_counts().head(13).index)
    df["medical_specialty"] = df["medical_specialty"].where(
        df["medical_specialty"].isin(top_specialties), "Other_Specialty"
    )

    mappings = parse_ids_mapping(ids_csv)

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))

        # Populate dimension tables
        conn.executemany(
            "INSERT INTO dim_admission_type (admission_type_id, description) VALUES (?, ?)",
            mappings["admission_type_id"],
        )
        conn.executemany(
            "INSERT INTO dim_discharge_disposition "
            "(discharge_disposition_id, description, is_excluded_outcome) VALUES (?, ?, ?)",
            [
                (did, desc, 1 if did in EXCLUDED_DISCHARGE_IDS else 0)
                for did, desc in mappings["discharge_disposition_id"]
            ],
        )
        conn.executemany(
            "INSERT INTO dim_admission_source (admission_source_id, description) VALUES (?, ?)",
            mappings["admission_source_id"],
        )

        # Populate normalized patients table (take first known race/gender per patient_nbr)
        patients_df = (
            df.sort_values("encounter_id")
            .groupby("patient_nbr", as_index=False)
            .agg({"race": "first", "gender": "first"})
        )
        conn.executemany(
            "INSERT INTO patients (patient_nbr, race, gender) VALUES (?, ?, ?)",
            patients_df[["patient_nbr", "race", "gender"]].itertuples(index=False, name=None),
        )

        # Populate encounters table
        encounters_df = pd.DataFrame(
            {
                "encounter_id": df["encounter_id"].astype(int),
                "patient_nbr": df["patient_nbr"].astype(int),
                "age_bracket": df["age"],
                "age_midpoint": df["age"].map(AGE_MIDPOINT_MAP).astype(float),
                "admission_type_id": df["admission_type_id"].astype(int),
                "discharge_disposition_id": df["discharge_disposition_id"].astype(int),
                "admission_source_id": df["admission_source_id"].astype(int),
                "time_in_hospital": df["time_in_hospital"].astype(int),
                "payer_code": df["payer_code"],
                "medical_specialty": df["medical_specialty"],
                "num_lab_procedures": df["num_lab_procedures"].astype(int),
                "num_procedures": df["num_procedures"].astype(int),
                "num_medications": df["num_medications"].astype(int),
                "number_outpatient": df["number_outpatient"].astype(int),
                "number_emergency": df["number_emergency"].astype(int),
                "number_inpatient": df["number_inpatient"].astype(int),
                "number_diagnoses": df["number_diagnoses"].astype(int),
                "max_glu_serum": df["max_glu_serum"],
                "a1c_result": df["A1Cresult"],
                "med_change": df["change"],
                "diabetes_med": df["diabetesMed"],
                "readmitted": df["readmitted"],
                "readmitted_30d": (df["readmitted"] == "<30").astype(int),
            }
        )
        conn.executemany(
            """
            INSERT INTO encounters (
                encounter_id, patient_nbr, age_bracket, age_midpoint,
                admission_type_id, discharge_disposition_id, admission_source_id,
                time_in_hospital, payer_code, medical_specialty,
                num_lab_procedures, num_procedures, num_medications,
                number_outpatient, number_emergency, number_inpatient,
                number_diagnoses, max_glu_serum, a1c_result,
                med_change, diabetes_med, readmitted, readmitted_30d
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            encounters_df.itertuples(index=False, name=None),
        )

        # Populate normalized encounter_diagnoses table (ranks 1, 2, 3)
        diag_rows: list[tuple[int, int, str, str]] = []
        enc_ids = df["encounter_id"].astype(int).tolist()
        for rank, col in enumerate(["diag_1", "diag_2", "diag_3"], start=1):
            codes = df[col].astype(str).tolist()
            for eid, code in zip(enc_ids, codes):
                if code and code != "?":
                    diag_rows.append((eid, rank, code, map_icd9_group(code)))
        conn.executemany(
            "INSERT INTO encounter_diagnoses (encounter_id, diag_rank, icd9_code, icd9_group) "
            "VALUES (?, ?, ?, ?)",
            diag_rows,
        )

        # Populate normalized encounter_medications table (active drugs only)
        med_rows: list[tuple[int, str, str]] = []
        for drug in MEDICATION_COLS:
            statuses = df[drug].astype(str).tolist()
            for eid, status in zip(enc_ids, statuses):
                if status != "No":
                    med_rows.append((eid, drug, status))
        conn.executemany(
            "INSERT INTO encounter_medications (encounter_id, drug_name, dosage_status) "
            "VALUES (?, ?, ?)",
            med_rows,
        )

        conn.commit()
    finally:
        conn.close()

    print(
        f"Built SQLite database at {db_path} "
        f"({len(patients_df):,} patients, {len(encounters_df):,} raw encounters, "
        f"{len(diag_rows):,} diagnosis rows, {len(med_rows):,} active medication rows)"
    )
    return db_path


def load_sql_features(db_path: pathlib.Path = DB_PATH) -> pd.DataFrame:
    """Execute sql/build_features.sql against the SQLite database and return the feature matrix."""
    query = FEATURES_SQL.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    return df


if __name__ == "__main__":
    build_database()
    feat_df = load_sql_features()
    pos_rate = feat_df["readmitted_30d"].mean()
    print(
        f"SQL feature matrix ready: {len(feat_df):,} eligible encounters across "
        f"{feat_df['patient_nbr'].nunique():,} unique patients | "
        f"30-day readmission rate: {pos_rate:.2%} | columns: {feat_df.shape[1]}"
    )
