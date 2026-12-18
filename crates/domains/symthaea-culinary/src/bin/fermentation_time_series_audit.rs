// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Intake auditor for the three long-form TSV files in the Dryad 2026 wine
//! temperature / yeast-ecology dataset. It preserves NA and ND separately.
//! The source README identifies rep as a technical replicate, not an
//! independent fermentation batch.

use beverage_benchmark_harness::{parse_flags, read_bytes, reject_unknown_flags, required_flag, sha256_hex, write_json};
use csv::{ReaderBuilder, StringRecord};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;

#[derive(Clone, Copy)]
struct DatasetSpec {
    name: &'static str,
    columns: &'static [&'static str],
    time_column: &'static str,
    group_columns: &'static [&'static str],
    has_temperature: bool,
}

fn spec(dataset: &str) -> Result<DatasetSpec, String> {
    match dataset {
        "figure1" => Ok(DatasetSpec {
            name: "figure1",
            columns: &[
                "time_days", "treatment_temp", "units_treatment_temp",
                "treatment_inoculation", "analyte", "units_analyte", "rep", "value",
            ],
            time_column: "time_days",
            group_columns: &["treatment_temp", "units_treatment_temp", "treatment_inoculation"],
            has_temperature: true,
        }),
        "figure2" => Ok(DatasetSpec {
            name: "figure2",
            columns: &[
                "time_days", "treatment_temp", "units_treatment_temp",
                "analyte", "units_analyte", "rep", "value",
            ],
            time_column: "time_days",
            group_columns: &["treatment_temp", "units_treatment_temp"],
            has_temperature: true,
        }),
        "figure-s1" => Ok(DatasetSpec {
            name: "figure-s1",
            columns: &[
                "treatment", "time_hours", "analyte", "units_analyte", "rep", "value",
            ],
            time_column: "time_hours",
            group_columns: &["treatment"],
            has_temperature: false,
        }),
        _ => Err("--dataset must be figure1, figure2, or figure-s1".to_owned()),
    }
}

#[derive(Debug)]
struct AuditSummary {
    row_count: usize,
    unique_analytes: usize,
    unique_units: usize,
    technical_replicate_levels: usize,
    time_points: usize,
    missing_na: usize,
    missing_nd: usize,
    duplicate_observation_keys: usize,
    column_order_deviation: bool,
    errors: Vec<String>,
    analyte_counts: BTreeMap<String, usize>,
}

fn field<'a>(record: &'a StringRecord, positions: &BTreeMap<String, usize>, name: &str) -> Result<&'a str, String> {
    let position = positions
        .get(name)
        .ok_or_else(|| format!("required column {name} missing"))?;
    record
        .get(*position)
        .ok_or_else(|| format!("record missing value for {name}"))
}

fn audit_bytes(bytes: &[u8], dataset: &str) -> Result<AuditSummary, String> {
    let spec = spec(dataset)?;
    let mut reader = ReaderBuilder::new()
        .delimiter(b'\t')
        .has_headers(true)
        .flexible(false)
        .from_reader(Cursor::new(bytes));

    let headers = reader.headers().map_err(|error| format!("cannot parse TSV header: {error}"))?.clone();
    let positions: BTreeMap<String, usize> = headers
        .iter()
        .enumerate()
        .map(|(index, name)| (name.to_owned(), index))
        .collect();
    if positions.len() != headers.len() {
        return Err("header contains duplicate column names".to_owned());
    }
    let expected: BTreeSet<&str> = spec.columns.iter().copied().collect();
    let actual: BTreeSet<&str> = headers.iter().collect();
    if expected != actual || headers.len() != spec.columns.len() {
        return Err(format!(
            "{} header mismatch: expected {:?}, received {:?}",
            spec.name, spec.columns, headers
        ));
    }
    let column_order_deviation = headers.iter().ne(spec.columns.iter().copied());

    let mut row_count = 0usize;
    let mut missing_na = 0usize;
    let mut missing_nd = 0usize;
    let mut duplicate_observation_keys = 0usize;
    let mut errors = Vec::new();
    let mut analytes = BTreeSet::new();
    let mut units = BTreeSet::new();
    let mut technical_replicates = BTreeSet::new();
    let mut time_points: BTreeSet<String> = BTreeSet::new();
    let mut seen_keys = BTreeSet::new();
    let mut analyte_counts = BTreeMap::new();

    for (row_index, result) in reader.records().enumerate() {
        let record = match result {
            Ok(record) => record,
            Err(error) => {
                if errors.len() < 100 {
                    errors.push(format!("row {}: TSV parse error: {error}", row_index + 2));
                }
                continue;
            }
        };
        row_count += 1;
        let row_number = row_index + 2;
        let time_raw = field(&record, &positions, spec.time_column)?;
        let time = match time_raw.parse::<f64>() {
            Ok(value) if value.is_finite() && value >= 0.0 => value,
            _ => {
                if errors.len() < 100 {
                    errors.push(format!("row {row_number}: invalid non-negative time {:?}", time_raw));
                }
                continue;
            }
        };
        let rep_raw = field(&record, &positions, "rep")?;
        let replicate = match rep_raw.parse::<u32>() {
            Ok(value) if value > 0 => value,
            _ => {
                if errors.len() < 100 {
                    errors.push(format!("row {row_number}: invalid positive technical replicate {:?}", rep_raw));
                }
                continue;
            }
        };
        if spec.has_temperature {
            let temperature_raw = field(&record, &positions, "treatment_temp")?;
            match temperature_raw.parse::<f64>() {
                Ok(value) if value.is_finite() && (-80.0..=120.0).contains(&value) => {}
                _ => {
                    if errors.len() < 100 {
                        errors.push(format!("row {row_number}: invalid treatment temperature {:?}", temperature_raw));
                    }
                    continue;
                }
            }
            let temp_unit = field(&record, &positions, "units_treatment_temp")?;
            if temp_unit.trim().is_empty() {
                if errors.len() < 100 {
                    errors.push(format!("row {row_number}: treatment temperature unit is empty"));
                }
                continue;
            }
        }
        let analyte = field(&record, &positions, "analyte")?.trim();
        let unit = field(&record, &positions, "units_analyte")?.trim();
        if analyte.is_empty() || unit.is_empty() {
            if errors.len() < 100 {
                errors.push(format!("row {row_number}: analyte and analyte unit must be non-empty"));
            }
            continue;
        }
        let value_raw = field(&record, &positions, "value")?.trim();
        if value_raw == "NA" {
            missing_na += 1;
        } else if value_raw == "ND" {
            missing_nd += 1;
        } else {
            match value_raw.parse::<f64>() {
                Ok(value) if value.is_finite() => {}
                _ => {
                    if errors.len() < 100 {
                        errors.push(format!("row {row_number}: value must be finite, NA, or ND; received {:?}", value_raw));
                    }
                    continue;
                }
            }
        }

        let mut group_values = Vec::new();
        let mut empty_group = false;
        for group_column in spec.group_columns {
            let group_value = field(&record, &positions, group_column)?.trim();
            if group_value.is_empty() {
                empty_group = true;
                if errors.len() < 100 {
                    errors.push(format!("row {row_number}: grouping field {group_column} is empty"));
                }
            }
            group_values.push(group_value.to_owned());
        }
        if empty_group {
            continue;
        }

        let mut key_parts = vec![spec.name.to_owned(), format!("{time:.12}"), analyte.to_owned(), unit.to_owned(), replicate.to_string()];
        key_parts.extend(group_values);
        let key = key_parts.join("\u{1f}");
        if !seen_keys.insert(key) {
            duplicate_observation_keys += 1;
            if errors.len() < 100 {
                errors.push(format!("row {row_number}: duplicate observation key"));
            }
        }
        analytes.insert(analyte.to_owned());
        units.insert(unit.to_owned());
        technical_replicates.insert(replicate);
        time_points.insert(format!("{time:.12}"));
        *analyte_counts.entry(analyte.to_owned()).or_insert(0) += 1;
    }

    if row_count == 0 {
        return Err("TSV contains no data rows".to_owned());
    }
    Ok(AuditSummary {
        row_count,
        unique_analytes: analytes.len(),
        unique_units: units.len(),
        technical_replicate_levels: technical_replicates.len(),
        time_points: time_points.len(),
        missing_na,
        missing_nd,
        duplicate_observation_keys,
        column_order_deviation,
        errors,
        analyte_counts,
    })
}

fn run() -> Result<i32, String> {
    let flags = parse_flags(std::env::args().skip(1))?;
    reject_unknown_flags(&flags, &["input", "dataset", "out"])?;
    let input = required_flag(&flags, "input")?;
    let dataset = required_flag(&flags, "dataset")?;
    let output = required_flag(&flags, "out")?;
    let spec = spec(dataset)?;
    let bytes = read_bytes(input)?;
    let digest = sha256_hex(&bytes);
    let summary = audit_bytes(&bytes, dataset)?;
    let status = if summary.errors.is_empty() && summary.duplicate_observation_keys == 0 {
        "audit_ok"
    } else {
        "fail"
    };

    let report: Value = json!({
        "tool": "fermentation_time_series_audit",
        "version": "1.0.0",
        "status": status,
        "source": {
            "source_id": "dryad-onetto-wine-fermentation-2026",
            "doi": "10.5061/dryad.cfxpnvxp3",
            "source_uri": "https://datadryad.org/dataset/doi:10.5061/dryad.cfxpnvxp3",
            "license": "CC0 as declared by the dataset record; verify exact files on acquisition",
            "source_identity": "caller_declared_not_authenticated"
        },
        "input": {"path": input, "dataset": dataset, "sha256": digest},
        "shape": {
            "rows": summary.row_count,
            "columns": spec.columns,
            "column_order_deviation": summary.column_order_deviation
        },
        "quality": {
            "unique_analytes": summary.unique_analytes,
            "unique_analyte_units": summary.unique_units,
            "technical_replicate_levels": summary.technical_replicate_levels,
            "distinct_time_points": summary.time_points,
            "missing_NA": summary.missing_na,
            "missing_ND": summary.missing_nd,
            "duplicate_observation_keys": summary.duplicate_observation_keys,
            "analyte_row_counts": summary.analyte_counts,
            "errors_first_100": summary.errors
        },
        "experimental_unit_warning": "The source README describes rep as a technical replicate. Replicate levels and timepoint rows are not evidence of independent fermentation batches. The source files do not, by themselves, establish an independent-batch split.",
        "claim_limit": "AUDIT_OK means raw TSV contract integrity only. It does not establish source authenticity, independent experimental units, fermentation kinetics, causal inference, predictive performance, industrial transfer, sensory quality or food safety."
    });
    write_json(output, &report)?;
    if status == "audit_ok" { Ok(0) } else { Ok(1) }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("fermentation time-series audit: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figure1(input: &str) -> String {
        format!(
            "time_days\ttreatment_temp\tunits_treatment_temp\ttreatment_inoculation\tanalyte\tunits_analyte\trep\tvalue\n{input}"
        )
    }

    #[test]
    fn accepts_named_columns_and_preserves_missingness() {
        let data = figure1(
            "0\t17\tC\tinoculated\tglucose\tg/L\t1\t5.2\n\
             1\t17\tC\tinoculated\tglucose\tg/L\t1\tNA\n\
             2\t17\tC\tinoculated\tglucose\tg/L\t1\tND\n"
        );
        let summary = audit_bytes(data.as_bytes(), "figure1").expect("audit");
        assert_eq!(summary.row_count, 3);
        assert_eq!(summary.missing_na, 1);
        assert_eq!(summary.missing_nd, 1);
        assert_eq!(summary.technical_replicate_levels, 1);
    }

    #[test]
    fn allows_column_reordering_and_reports_it() {
        let data = "treatment_inoculation\ttime_days\ttreatment_temp\tunits_treatment_temp\tanalyte\tunits_analyte\trep\tvalue\n\
                    inoculated\t0\t17\tC\tglucose\tg/L\t1\t5.2\n";
        let summary = audit_bytes(data.as_bytes(), "figure1").expect("audit");
        assert!(summary.column_order_deviation);
    }

    #[test]
    fn duplicate_observation_key_is_reported() {
        let data = figure1(
            "0\t17\tC\tinoculated\tglucose\tg/L\t1\t5.2\n\
             0\t17\tC\tinoculated\tglucose\tg/L\t1\t5.1\n"
        );
        let summary = audit_bytes(data.as_bytes(), "figure1").expect("audit");
        assert_eq!(summary.duplicate_observation_keys, 1);
        assert!(!summary.errors.is_empty());
    }

    #[test]
    fn wrong_column_set_is_rejected() {
        let data = "time_days\twrong\ttreatment_temp\tunits_treatment_temp\ttreatment_inoculation\tanalyte\tunits_analyte\trep\tvalue\n";
        assert!(audit_bytes(data.as_bytes(), "figure1").is_err());
    }

    #[test]
    fn figure_s1_uses_hours_and_treatment() {
        let data = "treatment\ttime_hours\tanalyte\tunits_analyte\trep\tvalue\ncontrol\t0\tOD600\tAU\t1\t0.1\n";
        let summary = audit_bytes(data.as_bytes(), "figure-s1").expect("audit");
        assert_eq!(summary.row_count, 1);
    }

    #[test]
    fn invalid_dataset_name_is_rejected() {
        assert!(spec("figure-2").is_err());
    }
}
