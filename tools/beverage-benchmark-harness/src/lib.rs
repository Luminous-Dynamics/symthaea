// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared, dependency-light utilities for the isolated beverage benchmark tools.
//! These helpers provide file integrity and reporting only; they do not authenticate
//! the physical origin or scientific validity of a dataset.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut rendered = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut rendered, "{byte:02x}");
    }
    rendered
}

pub fn read_bytes(path: &str) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|error| format!("cannot read {path}: {error}"))
}

pub fn read_json(path: &str) -> Result<(Vec<u8>, Value), String> {
    let bytes = read_bytes(path)?;
    let value = serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid JSON in {path}: {error}"))?;
    Ok((bytes, value))
}

pub fn write_json(path: &str, value: &Value) -> Result<(), String> {
    let rendered = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("cannot serialize JSON receipt: {error}"))?;
    let target = Path::new(path);
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create output directory: {error}"))?;
        }
    }
    fs::write(target, rendered)
        .map_err(|error| format!("cannot write receipt {path}: {error}"))
}

/// Parse command-line key/value flags. Duplicate flags, positional arguments and
/// missing values are rejected instead of being silently ignored.
pub fn parse_flags<I>(args: I) -> Result<BTreeMap<String, String>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut values = BTreeMap::new();
    while let Some(flag) = args.next() {
        if !flag.starts_with("--") || flag.len() <= 2 {
            return Err(format!("expected --flag, received {flag:?}"));
        }
        let key = flag.trim_start_matches("--").to_owned();
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for --{key}"))?;
        if value.starts_with("--") {
            return Err(format!("missing value for --{key}"));
        }
        if values.insert(key.clone(), value).is_some() {
            return Err(format!("duplicate flag --{key}"));
        }
    }
    Ok(values)
}

pub fn required_flag<'a>(
    flags: &'a BTreeMap<String, String>,
    name: &str,
) -> Result<&'a str, String> {
    flags
        .get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("required flag --{name} is missing"))
}

pub fn reject_unknown_flags(
    flags: &BTreeMap<String, String>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in flags.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unknown flag --{key}"));
        }
    }
    Ok(())
}

pub fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_is_stable() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn parser_rejects_duplicate_and_unknown_shape() {
        assert!(parse_flags(vec!["--input".into(), "a".into(), "--input".into(), "b".into()]).is_err());
        assert!(parse_flags(vec!["input".into(), "a".into()]).is_err());
    }

    #[test]
    fn parser_accepts_flags() {
        let flags = parse_flags(vec!["--input".into(), "data.tsv".into()]).expect("flags");
        assert_eq!(required_flag(&flags, "input").expect("input"), "data.tsv");
        assert!(reject_unknown_flags(&flags, &["input"]).is_ok());
    }
}
