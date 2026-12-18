// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Audits a locally supplied UCI Wine Quality CSV. It does not download data,
//! authenticate source identity, train a model, or treat the ordinal score as
//! universal sensory ground truth.

use beverage_benchmark_harness::{parse_flags, read_bytes, reject_unknown_flags, required_flag, sha256_hex, write_json};
use csv::ReaderBuilder;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Cursor;

const HEADERS: [&str; 12] = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "quality",
];

#[derive(Debug)]
struct AuditSummary {
    valid_rows: usize,
    invalid_rows: usize,
    total_rows: usize,
    errors: Vec<String>,
    minima: Vec<Option<f64>>,
    maxima: Vec<Option<f64>>,
}

fn plausible(index: usize, value: f64) -> bool {
    if !value.is_finite() {
        return false;
    }
    match index {
        0 => value > 0.0 && value <= 50.0,
        1 | 2 | 4 | 9 => (0.0..=10.0).contains(&value),
        3 => (0.0..=250.0).contains(&value),
        5 | 6 => (0.0..=20_000.0).contains(&value),
        7 => value > 0.0 && value <= 2.0,
        8 => value > 0.0 && value <= 14.0,
        10 => value > 0.0 && value <= 100.0,
        11 => (0.0..=10.0).contains(&value) && value.fract() == 0.0,
        _ => false,
    }
}

fn audit_bytes(bytes: &[u8]) -> Result<AuditSummary, String> {
    let mut reader = ReaderBuilder::new()
        .delimiter(b';')
        .has_headers(true)
        .flexible(false)
        .from_reader(Cursor::new(bytes));

    let headers = reader.headers().map_err(|error| format!("cannot parse CSV header: {error}"))?;
    let actual: Vec<&str> = headers.iter().collect();
    if actual != HEADERS {
        return Err(format!(
            "header mismatch: expected {:?}, received {:?}",
            HEADERS, actual
        ));
    }

    let mut valid_rows = 0usize;
    let mut invalid_rows = 0usize;
    let mut total_rows = 0usize;
    let mut errors = Vec::new();
    let mut minima = vec![None; HEADERS.len()];
    let mut maxima = vec![None; HEADERS.len()];

    for (index, result) in reader.records().enumerate() {
        total_rows += 1;
        let row_number = index + 2;
        let record = match result {
            Ok(record) => record,
            Err(error) => {
                invalid_rows += 1;
                if errors.len() < 100 {
                    errors.push(format!("row {row_number}: CSV parse error: {error}"));
                }
                continue;
            }
        };

        let mut row_valid = true;
        let mut values = Vec::with_capacity(HEADERS.len());
        for (column, raw) in record.iter().enumerate() {
            match raw.trim().parse::<f64>() {
                Ok(value) if plausible(column, value) => values.push(value),
                Ok(value) => {
                    row_valid = false;
                    if errors.len() < 100 {
                        errors.push(format!(
                            "row {row_number}, {}: value {value:?} is outside broad finite-domain bounds",
                            HEADERS[column]
                        ));
                    }
                }
                Err(error) => {
                    row_valid = false;
                    if errors.len() < 100 {
                        errors.push(format!(
                            "row {row_number}, {}: invalid numeric value {:?}: {error}",
                            HEADERS[column], raw
                        ));
                    }
                }
            }
        }

        if row_valid && values.len() == HEADERS.len() {
            valid_rows += 1;
            for (column, value) in values.iter().enumerate() {
                minima[column] = Some(minima[column].map_or(*value, |current| current.min(*value)));
                maxima[column] = Some(maxima[column].map_or(*value, |current| current.max(*value)));
            }
        } else {
            invalid_rows += 1;
        }
    }

    if total_rows == 0 {
        return Err("CSV contains no data rows".to_owned());
    }
    Ok(AuditSummary { valid_rows, invalid_rows, total_rows, errors, minima, maxima })
}

fn run() -> Result<i32, String> {
    let flags = parse_flags(std::env::args().skip(1))?;
    reject_unknown_flags(&flags, &["input", "color", "out"])?;
    let input = required_flag(&flags, "input")?;
    let color = required_flag(&flags, "color")?;
    let output = required_flag(&flags, "out")?;
    if !matches!(color, "red" | "white") {
        return Err("--color must be red or white".to_owned());
    }

    let bytes = read_bytes(input)?;
    let digest = sha256_hex(&bytes);
    let summary = audit_bytes(&bytes)?;
    let status = if summary.invalid_rows == 0 && summary.valid_rows == summary.total_rows {
        "audit_ok"
    } else {
        "fail"
    };

    let columns: Vec<Value> = HEADERS
        .iter()
        .enumerate()
        .map(|(index, name)| json!({
            "name": name,
            "minimum": summary.minima[index],
            "maximum": summary.maxima[index],
            "unit": "not_declared_in_dataset_record"
        }))
        .collect();

    let mut count_map = BTreeMap::new();
    count_map.insert("valid_rows", summary.valid_rows);
    count_map.insert("invalid_rows", summary.invalid_rows);
    count_map.insert("total_rows", summary.total_rows);

    let report = json!({
        "tool": "wine_quality_source_audit",
        "version": "1.0.0",
        "status": status,
        "source": {
            "source_id": "uci-wine-quality-186",
            "source_uri": "https://archive.ics.uci.edu/dataset/186/wine+quality",
            "dataset_doi": "10.24432/C56S3T",
            "source_identity": "caller_declared_not_authenticated",
            "license": "CC BY 4.0; attribution required"
        },
        "input": {
            "path": input,
            "color": color,
            "sha256": digest
        },
        "row_counts": count_map,
        "columns": columns,
        "errors_first_100": summary.errors,
        "claim_limit": "This receipt validates the local CSV structure and broad finite-domain checks only. It does not prove source authenticity, train/test independence, a model score, production transfer, or universal sensory quality. The UCI target is the dataset's recorded ordinal quality score."
    });
    write_json(output, &report)?;
    if status == "audit_ok" { Ok(0) } else { Ok(1) }
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("wine quality source audit: {error}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "fixed acidity;volatile acidity;citric acid;residual sugar;chlorides;free sulfur dioxide;total sulfur dioxide;density;pH;sulphates;alcohol;quality\n";
    const VALID: &str = "7.4;0.70;0.00;1.9;0.076;11;34;0.9978;3.51;0.56;9.4;5\n";

    #[test]
    fn valid_row_is_counted() {
        let summary = audit_bytes(format!("{HEADER}{VALID}").as_bytes()).expect("audit");
        assert_eq!(summary.valid_rows, 1);
        assert_eq!(summary.invalid_rows, 0);
    }

    #[test]
    fn non_finite_value_is_rejected() {
        let row = "7.4;NaN;0.00;1.9;0.076;11;34;0.9978;3.51;0.56;9.4;5\n";
        let summary = audit_bytes(format!("{HEADER}{row}").as_bytes()).expect("audit");
        assert_eq!(summary.invalid_rows, 1);
        assert!(!summary.errors.is_empty());
    }

    #[test]
    fn negative_chemical_value_is_rejected() {
        let row = "7.4;0.70;-0.01;1.9;0.076;11;34;0.9978;3.51;0.56;9.4;5\n";
        let summary = audit_bytes(format!("{HEADER}{row}").as_bytes()).expect("audit");
        assert_eq!(summary.invalid_rows, 1);
    }

    #[test]
    fn non_integer_quality_is_rejected() {
        let row = "7.4;0.70;0.00;1.9;0.076;11;34;0.9978;3.51;0.56;9.4;5.5\n";
        let summary = audit_bytes(format!("{HEADER}{row}").as_bytes()).expect("audit");
        assert_eq!(summary.invalid_rows, 1);
    }

    #[test]
    fn wrong_header_is_rejected() {
        assert!(audit_bytes(b"wrong;header\n1;2\n").is_err());
    }
}
