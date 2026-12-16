// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Typed protocol and policy boundary for the Physical-Engineering's Last Exam
//! (PLE) version-1 harness protocol.
//!
//! This crate intentionally does not implement a model, solver, WebSocket
//! listener, Docker client, or benchmark grader. It provides typed frames,
//! validation, MCP endpoint allowlisting, frame-size checks, and the protocol's
//! eight-request concurrency window. The caller supplies the agent and
//! transport. It must never inspect grader/reference files or use external
//! network services beyond the declared model endpoint and task-local MCP
//! servers permitted by the PLE rules.

use std::collections::{BTreeMap, HashSet};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use url::Url;

/// PLE serve-protocol version supported by this bridge.
pub const PLE_PROTOCOL_VERSION: u16 = 1;
/// Maximum encoded JSON frame size in bytes, in either direction.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of concurrent evaluator requests.
pub const MAX_IN_FLIGHT_REQUESTS: usize = 8;
/// Maximum UTF-8 request ID size.
pub const MAX_REQUEST_ID_BYTES: usize = 128;
/// Maximum request or response body decoded from base64.
pub const MAX_BODY_BYTES: usize = 10_000_000;
/// Maximum evaluator command timeout.
pub const MAX_EXEC_TIMEOUT_SECONDS: u64 = 600;
/// Largest token count representable exactly by JSON's interoperable number profile.
pub const MAX_SAFE_JSON_INTEGER: u64 = (1_u64 << 53) - 1;

const HTTP_METHODS: &[&str] = &["GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"];

/// Limits supplied by the evaluator in the initial task frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleTaskLimits {
    #[serde(default)]
    pub agent_timeout_sec: Option<u64>,
    #[serde(default = "default_exec_timeout")]
    pub exec_timeout_sec: u64,
    #[serde(default = "default_output_bytes")]
    pub max_output_bytes: usize,
    #[serde(default = "default_write_bytes")]
    pub max_write_bytes: usize,
}

fn default_exec_timeout() -> u64 {
    MAX_EXEC_TIMEOUT_SECONDS
}
fn default_output_bytes() -> usize {
    100_000
}
fn default_write_bytes() -> usize {
    MAX_BODY_BYTES
}

impl Default for PleTaskLimits {
    fn default() -> Self {
        Self {
            agent_timeout_sec: None,
            exec_timeout_sec: default_exec_timeout(),
            max_output_bytes: default_output_bytes(),
            max_write_bytes: default_write_bytes(),
        }
    }
}

/// Task-local MCP endpoint announced by the evaluator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleMcpServer {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub transport: Option<String>,
}

/// Initial evaluator task message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleTask {
    pub protocol: u16,
    pub session: String,
    pub instruction: String,
    #[serde(default)]
    pub workdir: String,
    #[serde(default)]
    pub limits: PleTaskLimits,
    #[serde(default)]
    pub mcp_servers: Vec<PleMcpServer>,
}

impl PleTask {
    /// Validate task envelope and all announced MCP endpoints.
    pub fn validate(&self) -> Result<(), PleProtocolError> {
        if self.protocol != PLE_PROTOCOL_VERSION {
            return Err(PleProtocolError::UnsupportedProtocol(self.protocol));
        }
        non_empty(&self.session, "session")?;
        non_empty(&self.instruction, "instruction")?;
        non_empty(&self.workdir, "workdir")?;
        if let Some(seconds) = self.limits.agent_timeout_sec {
            if seconds == 0 {
                return Err(PleProtocolError::InvalidTaskLimit("agent_timeout_sec"));
            }
        }
        if self.limits.exec_timeout_sec == 0
            || self.limits.exec_timeout_sec > MAX_EXEC_TIMEOUT_SECONDS
        {
            return Err(PleProtocolError::InvalidTaskLimit("exec_timeout_sec"));
        }
        if self.limits.max_output_bytes == 0
            || self.limits.max_write_bytes == 0
            || self.limits.max_write_bytes > MAX_BODY_BYTES
        {
            return Err(PleProtocolError::InvalidTaskLimit("byte_limit"));
        }

        let mut names = HashSet::with_capacity(self.mcp_servers.len());
        for server in &self.mcp_servers {
            non_empty(&server.name, "mcp_server.name")?;
            if !names.insert(server.name.as_str()) {
                return Err(PleProtocolError::DuplicateMcpServer(server.name.clone()));
            }
            let url = Url::parse(&server.url)
                .map_err(|_| PleProtocolError::InvalidMcpServerUrl(server.name.clone()))?;
            if !matches!(url.scheme(), "http" | "https")
                || url.host_str().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
                || url.fragment().is_some()
            {
                return Err(PleProtocolError::InvalidMcpServerUrl(server.name.clone()));
            }
        }
        Ok(())
    }
}

/// Message sent from the evaluator to the harness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EvaluatorFrame {
    Task(PleTask),
    Cancel {
        #[serde(default)]
        reason: Option<String>,
    },
    Result {
        id: String,
        #[serde(flatten)]
        fields: BTreeMap<String, Value>,
    },
}

/// Message sent from the harness to the evaluator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HarnessFrame {
    Exec {
        id: String,
        command: String,
        #[serde(default)]
        timeout_sec: Option<u64>,
    },
    ReadFile {
        id: String,
        path: String,
    },
    WriteFile {
        id: String,
        path: String,
        content_b64: String,
        #[serde(default)]
        append: Option<bool>,
    },
    Http {
        id: String,
        url: String,
        #[serde(default)]
        method: Option<String>,
        #[serde(default)]
        headers: Option<BTreeMap<String, String>>,
        #[serde(default)]
        body_b64: Option<String>,
        #[serde(default)]
        timeout_sec: Option<u64>,
    },
    Log {
        text: String,
    },
    Usage {
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        input_tokens: Option<u64>,
        #[serde(default)]
        output_tokens: Option<u64>,
        #[serde(default)]
        cache_read_tokens: Option<u64>,
    },
    Done {
        final_message: String,
    },
    Error {
        message: String,
    },
}

impl EvaluatorFrame {
    /// Validate an evaluator frame after parsing. Task frames are fully
    /// validated; result identifiers are checked before dispatch.
    pub fn validate(&self) -> Result<(), PleProtocolError> {
        match self {
            Self::Task(task) => task.validate(),
            Self::Result { id, .. } => validate_request_id(id),
            Self::Cancel { reason } => {
                if reason.as_ref().is_some_and(|value| value.len() > 1024) {
                    return Err(PleProtocolError::InvalidTaskLimit("cancel.reason"));
                }
                Ok(())
            }
        }
    }
}

impl HarnessFrame {
    /// Validate the frame, its size, and any session-specific constraints.
    pub fn validate(&self, task: &PleTask) -> Result<(), PleProtocolError> {
        task.validate()?;
        let encoded = serde_json::to_vec(self).map_err(|_| PleProtocolError::Serialization)?;
        if encoded.len() > MAX_FRAME_BYTES {
            return Err(PleProtocolError::FrameTooLarge(encoded.len()));
        }

        match self {
            Self::Exec {
                id,
                command,
                timeout_sec,
            } => {
                validate_request_id(id)?;
                non_empty(command, "command")?;
                no_nul(command, "command")?;
                if timeout_sec.is_some_and(|t| t == 0 || t > task.limits.exec_timeout_sec) {
                    return Err(PleProtocolError::InvalidTimeout);
                }
            }
            Self::ReadFile { id, path } => {
                validate_request_id(id)?;
                validate_path(path, "path")?;
            }
            Self::WriteFile {
                id,
                path,
                content_b64,
                ..
            } => {
                validate_request_id(id)?;
                validate_path(path, "path")?;
                let bytes = decode_body(content_b64)?;
                if bytes.len() > task.limits.max_write_bytes {
                    return Err(PleProtocolError::BodyTooLarge(bytes.len()));
                }
            }
            Self::Http {
                id,
                url,
                method,
                headers,
                body_b64,
                timeout_sec,
            } => {
                validate_request_id(id)?;
                validate_mcp_target(url, &task.mcp_servers)?;
                if method
                    .as_deref()
                    .is_some_and(|m| !HTTP_METHODS.contains(&m.to_ascii_uppercase().as_str()))
                {
                    return Err(PleProtocolError::InvalidHttpMethod);
                }
                if headers.as_ref().is_some_and(|values| {
                    values.keys().any(|key| {
                        let lower = key.to_ascii_lowercase();
                        matches!(
                            lower.as_str(),
                            "host"
                                | "content-length"
                                | "transfer-encoding"
                                | "connection"
                                | "keep-alive"
                                | "upgrade"
                                | "te"
                                | "trailer"
                        ) || lower.starts_with("proxy-")
                    })
                }) {
                    return Err(PleProtocolError::ForbiddenHttpHeader);
                }
                if let Some(body) = body_b64 {
                    let bytes = decode_body(body)?;
                    if bytes.len() > MAX_BODY_BYTES {
                        return Err(PleProtocolError::BodyTooLarge(bytes.len()));
                    }
                }
                if timeout_sec.is_some_and(|t| t == 0 || t > MAX_EXEC_TIMEOUT_SECONDS) {
                    return Err(PleProtocolError::InvalidTimeout);
                }
            }
            Self::Log { text } => {
                if text.len() > MAX_FRAME_BYTES / 2 {
                    return Err(PleProtocolError::FrameTooLarge(text.len()));
                }
            }
            Self::Usage {
                model,
                input_tokens,
                output_tokens,
                cache_read_tokens,
            } => {
                if model.as_ref().is_some_and(|m| m.len() > 1024) {
                    return Err(PleProtocolError::InvalidUsage);
                }
                for count in [input_tokens, output_tokens, cache_read_tokens]
                    .into_iter()
                    .flatten()
                {
                    if *count > MAX_SAFE_JSON_INTEGER {
                        return Err(PleProtocolError::InvalidUsage);
                    }
                }
            }
            Self::Done { final_message } => {
                if final_message.len() > 1_000_000 {
                    return Err(PleProtocolError::FinalMessageTooLarge);
                }
            }
            Self::Error { message } => {
                if message.trim().is_empty() {
                    return Err(PleProtocolError::EmptyField("error.message"));
                }
            }
        }
        Ok(())
    }
}

/// A bounded set of in-flight evaluator request identifiers.
#[derive(Debug, Default)]
pub struct PleRequestWindow {
    in_flight: HashSet<String>,
}

impl PleRequestWindow {
    /// Register a request before sending it. Enforces the protocol's concurrency limit.
    pub fn register(&mut self, id: &str) -> Result<(), PleProtocolError> {
        validate_request_id(id)?;
        if self.in_flight.contains(id) {
            return Err(PleProtocolError::DuplicateRequestId(id.to_owned()));
        }
        if self.in_flight.len() >= MAX_IN_FLIGHT_REQUESTS {
            return Err(PleProtocolError::TooManyInFlight);
        }
        self.in_flight.insert(id.to_owned());
        Ok(())
    }

    /// Complete a request only if its identifier is currently in flight.
    pub fn complete(&mut self, id: &str) -> Result<(), PleProtocolError> {
        if !self.in_flight.remove(id) {
            return Err(PleProtocolError::UnknownRequestId(id.to_owned()));
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.in_flight.len()
    }
    pub fn is_empty(&self) -> bool {
        self.in_flight.is_empty()
    }
}

/// PLE bridge validation failures.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PleProtocolError {
    #[error("unsupported PLE protocol version: {0}")]
    UnsupportedProtocol(u16),
    #[error("{0} cannot be empty")]
    EmptyField(&'static str),
    #[error("invalid task limit: {0}")]
    InvalidTaskLimit(&'static str),
    #[error("duplicate MCP server name: {0}")]
    DuplicateMcpServer(String),
    #[error("invalid MCP server URL for {0}")]
    InvalidMcpServerUrl(String),
    #[error("invalid request identifier")]
    InvalidRequestId,
    #[error("request identifier is already in flight: {0}")]
    DuplicateRequestId(String),
    #[error("request identifier is not in flight: {0}")]
    UnknownRequestId(String),
    #[error("more than eight requests would be in flight")]
    TooManyInFlight,
    #[error("NUL byte is not permitted in {0}")]
    NulByte(&'static str),
    #[error("invalid HTTP path or URL")]
    InvalidHttpPath,
    #[error("HTTP target is not under a task-declared MCP server")]
    HttpTargetNotAllowed,
    #[error("HTTP method is not supported by the PLE protocol")]
    InvalidHttpMethod,
    #[error("HTTP framing/host header is controlled by the evaluator")]
    ForbiddenHttpHeader,
    #[error("invalid base64 body")]
    InvalidBase64,
    #[error("body exceeds the PLE limit: {0} bytes")]
    BodyTooLarge(usize),
    #[error("timeout is outside the allowed task range")]
    InvalidTimeout,
    #[error("usage report is outside the supported JSON numeric range")]
    InvalidUsage,
    #[error("final message exceeds the supported size")]
    FinalMessageTooLarge,
    #[error("serialized frame exceeds the maximum: {0} bytes")]
    FrameTooLarge(usize),
    #[error("JSON serialization failed")]
    Serialization,
}

fn validate_request_id(id: &str) -> Result<(), PleProtocolError> {
    if id.trim().is_empty() || id.len() > MAX_REQUEST_ID_BYTES {
        return Err(PleProtocolError::InvalidRequestId);
    }
    Ok(())
}

fn validate_path(path: &str, field: &'static str) -> Result<(), PleProtocolError> {
    non_empty(path, field)?;
    no_nul(path, field)
}

fn non_empty(value: &str, field: &'static str) -> Result<(), PleProtocolError> {
    if value.trim().is_empty() {
        Err(PleProtocolError::EmptyField(field))
    } else {
        Ok(())
    }
}

fn no_nul(value: &str, field: &'static str) -> Result<(), PleProtocolError> {
    if value.contains('\0') {
        Err(PleProtocolError::NulByte(field))
    } else {
        Ok(())
    }
}

fn decode_body(value: &str) -> Result<Vec<u8>, PleProtocolError> {
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .map_err(|_| PleProtocolError::InvalidBase64)
}

fn validate_mcp_target(target: &str, servers: &[PleMcpServer]) -> Result<(), PleProtocolError> {
    // Reject encoded path separators and path parameters before URL parsing.
    let lower = target.to_ascii_lowercase();
    if target.contains('\\')
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%2e")
        || lower.contains("%3b")
        || target.contains(';')
    {
        return Err(PleProtocolError::InvalidHttpPath);
    }

    let parsed = Url::parse(target).map_err(|_| PleProtocolError::InvalidHttpPath)?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
    {
        return Err(PleProtocolError::InvalidHttpPath);
    }

    // Reject literal dot-segments in the raw path as well as normalized paths.
    let raw_authority_end = target
        .find("://")
        .map(|i| i + 3)
        .ok_or(PleProtocolError::InvalidHttpPath)?;
    let raw_path_start = target[raw_authority_end..]
        .find('/')
        .map(|i| raw_authority_end + i);
    if let Some(start) = raw_path_start {
        let raw_path = target[start..].split(['?', '#']).next().unwrap_or("");
        if raw_path
            .split('/')
            .any(|segment| segment == "." || segment == "..")
        {
            return Err(PleProtocolError::InvalidHttpPath);
        }
    }

    for server in servers {
        let base = Url::parse(&server.url)
            .map_err(|_| PleProtocolError::InvalidMcpServerUrl(server.name.clone()))?;
        if parsed.origin() != base.origin() {
            continue;
        }
        let mut base_path = base.path().to_owned();
        if !base_path.ends_with('/') {
            base_path.push('/');
        }
        let allowed_exact = parsed.path() == base.path();
        let allowed_child = parsed.path().starts_with(&base_path);
        if allowed_exact || allowed_child {
            return Ok(());
        }
    }
    Err(PleProtocolError::HttpTargetNotAllowed)
}

/// Parse one evaluator or harness frame and reject over-sized/malformed JSON.
pub fn parse_evaluator_frame(bytes: &[u8]) -> Result<EvaluatorFrame, PleProtocolError> {
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(PleProtocolError::FrameTooLarge(bytes.len()));
    }
    serde_json::from_slice(bytes).map_err(|_| PleProtocolError::Serialization)
}

/// Serialize a harness frame after policy validation.
pub fn serialize_harness_frame(
    frame: &HarnessFrame,
    task: &PleTask,
) -> Result<Vec<u8>, PleProtocolError> {
    frame.validate(task)?;
    let bytes = serde_json::to_vec(frame).map_err(|_| PleProtocolError::Serialization)?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(PleProtocolError::FrameTooLarge(bytes.len()));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> PleTask {
        PleTask {
            protocol: 1,
            session: "session-001".into(),
            instruction: "Produce an engineering deliverable.".into(),
            workdir: "/app".into(),
            limits: PleTaskLimits::default(),
            mcp_servers: vec![PleMcpServer {
                name: "cad".into(),
                url: "http://127.0.0.1:8000/mcp/".into(),
                transport: Some("streamable-http".into()),
            }],
        }
    }

    #[test]
    fn task_message_round_trips_as_protocol_v1() {
        let frame = EvaluatorFrame::Task(task());
        let encoded = serde_json::to_vec(&frame).unwrap();
        let decoded: EvaluatorFrame = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn parser_accepts_cancel_and_result_frames() {
        assert!(matches!(
            parse_evaluator_frame(br#"{"type":"cancel","reason":"timeout"}"#).unwrap(),
            EvaluatorFrame::Cancel { reason: Some(reason) } if reason == "timeout"
        ));
        assert!(matches!(
            parse_evaluator_frame(br#"{"type":"result","id":"1","ok":true}"#).unwrap(),
            EvaluatorFrame::Result { id, .. } if id == "1"
        ));
    }

    #[test]
    fn rejects_unknown_protocol_version() {
        let mut t = task();
        t.protocol = 2;
        assert_eq!(t.validate(), Err(PleProtocolError::UnsupportedProtocol(2)));
    }

    #[test]
    fn rejects_duplicate_mcp_server_names() {
        let mut t = task();
        t.mcp_servers.push(t.mcp_servers[0].clone());
        assert_eq!(
            t.validate(),
            Err(PleProtocolError::DuplicateMcpServer("cad".into()))
        );
    }

    #[test]
    fn rejects_zero_or_oversized_timeout() {
        let t = task();
        assert_eq!(
            HarnessFrame::Exec {
                id: "1".into(),
                command: "ls".into(),
                timeout_sec: Some(0)
            }
            .validate(&t),
            Err(PleProtocolError::InvalidTimeout)
        );
        assert_eq!(
            HarnessFrame::Exec {
                id: "1".into(),
                command: "ls".into(),
                timeout_sec: Some(601)
            }
            .validate(&t),
            Err(PleProtocolError::InvalidTimeout)
        );
    }

    #[test]
    fn rejects_empty_commands_paths_and_nul_bytes() {
        let t = task();
        assert!(matches!(
            HarnessFrame::Exec {
                id: "1".into(),
                command: " ".into(),
                timeout_sec: None
            }
            .validate(&t),
            Err(PleProtocolError::EmptyField("command"))
        ));
        assert!(matches!(
            HarnessFrame::ReadFile {
                id: "1".into(),
                path: "a\0b".into()
            }
            .validate(&t),
            Err(PleProtocolError::NulByte("path"))
        ));
    }

    #[test]
    fn rejects_request_ids_over_128_bytes() {
        let t = task();
        let frame = HarnessFrame::ReadFile {
            id: "x".repeat(129),
            path: "/app/a".into(),
        };
        assert_eq!(frame.validate(&t), Err(PleProtocolError::InvalidRequestId));
    }

    #[test]
    fn request_window_enforces_eight_and_releases_only_known_ids() {
        let mut window = PleRequestWindow::default();
        for n in 0..MAX_IN_FLIGHT_REQUESTS {
            window.register(&n.to_string()).unwrap();
        }
        assert_eq!(window.len(), 8);
        assert_eq!(
            window.register("ninth"),
            Err(PleProtocolError::TooManyInFlight)
        );
        window.complete("0").unwrap();
        window.register("ninth").unwrap();
        assert_eq!(
            window.complete("missing"),
            Err(PleProtocolError::UnknownRequestId("missing".into()))
        );
    }

    #[test]
    fn request_window_rejects_duplicate_ids() {
        let mut window = PleRequestWindow::default();
        window.register("same").unwrap();
        assert_eq!(
            window.register("same"),
            Err(PleProtocolError::DuplicateRequestId("same".into()))
        );
    }

    #[test]
    fn writes_require_valid_base64_and_respect_ten_megabyte_limit() {
        let t = task();
        assert!(
            HarnessFrame::WriteFile {
                id: "1".into(),
                path: "/app/report.md".into(),
                content_b64: "not base64".into(),
                append: None
            }
            .validate(&t)
            .is_err()
        );
        let too_large =
            base64::engine::general_purpose::STANDARD.encode(vec![0_u8; MAX_BODY_BYTES + 1]);
        assert_eq!(
            HarnessFrame::WriteFile {
                id: "2".into(),
                path: "/app/report.bin".into(),
                content_b64: too_large,
                append: None
            }
            .validate(&t),
            Err(PleProtocolError::BodyTooLarge(MAX_BODY_BYTES + 1))
        );
    }

    #[test]
    fn http_is_restricted_to_task_local_mcp_servers() {
        let t = task();
        let allowed = HarnessFrame::Http {
            id: "1".into(),
            url: "http://127.0.0.1:8000/mcp/tools/call".into(),
            method: Some("POST".into()),
            headers: None,
            body_b64: None,
            timeout_sec: None,
        };
        assert!(allowed.validate(&t).is_ok());

        let external = HarnessFrame::Http {
            id: "2".into(),
            url: "https://example.com/search".into(),
            method: Some("GET".into()),
            headers: None,
            body_b64: None,
            timeout_sec: None,
        };
        assert_eq!(
            external.validate(&t),
            Err(PleProtocolError::HttpTargetNotAllowed)
        );
    }

    #[test]
    fn http_rejects_encoded_slashes_dot_segments_and_path_parameters() {
        let t = task();
        for bad in [
            "http://127.0.0.1:8000/mcp/%2fadmin",
            "http://127.0.0.1:8000/mcp/../admin",
            "http://127.0.0.1:8000/mcp/tools;v=1",
            "http://127.0.0.1:8000/mcp/%5cadmin",
        ] {
            let frame = HarnessFrame::Http {
                id: "1".into(),
                url: bad.into(),
                method: None,
                headers: None,
                body_b64: None,
                timeout_sec: None,
            };
            assert!(frame.validate(&t).is_err(), "must reject {bad}");
        }
    }

    #[test]
    fn evaluator_task_frames_are_validated_after_deserialization() {
        let valid = EvaluatorFrame::Task(task());
        assert!(valid.validate().is_ok());

        let invalid_result = EvaluatorFrame::Result {
            id: String::new(),
            fields: BTreeMap::new(),
        };
        assert_eq!(
            invalid_result.validate(),
            Err(PleProtocolError::InvalidRequestId)
        );
    }

    #[test]
    fn http_rejects_all_hop_by_hop_and_proxy_headers() {
        let t = task();
        for header in [
            "Keep-Alive",
            "Upgrade",
            "TE",
            "Trailer",
            "Proxy-Authorization",
            "Proxy-Connection",
        ] {
            let frame = HarnessFrame::Http {
                id: "1".into(),
                url: "http://127.0.0.1:8000/mcp/".into(),
                method: Some("POST".into()),
                headers: Some(BTreeMap::from([(header.into(), "value".into())])),
                body_b64: None,
                timeout_sec: None,
            };
            assert_eq!(
                frame.validate(&t),
                Err(PleProtocolError::ForbiddenHttpHeader),
                "must reject {header}"
            );
        }
    }

    #[test]
    fn http_rejects_encoded_dot_segments_even_when_url_parser_normalizes_them() {
        let t = task();
        for path in [
            "http://127.0.0.1:8000/mcp/%2e%2e/admin",
            "http://127.0.0.1:8000/mcp/%2E/admin",
        ] {
            let frame = HarnessFrame::Http {
                id: "1".into(),
                url: path.into(),
                method: None,
                headers: None,
                body_b64: None,
                timeout_sec: None,
            };
            assert!(frame.validate(&t).is_err(), "must reject {path}");
        }
    }

    #[test]
    fn http_rejects_controlled_headers_and_bad_methods() {
        let t = task();
        let bad_header = HarnessFrame::Http {
            id: "1".into(),
            url: "http://127.0.0.1:8000/mcp/".into(),
            method: Some("POST".into()),
            headers: Some(BTreeMap::from([("Host".into(), "attacker".into())])),
            body_b64: None,
            timeout_sec: None,
        };
        assert_eq!(
            bad_header.validate(&t),
            Err(PleProtocolError::ForbiddenHttpHeader)
        );

        let bad_method = HarnessFrame::Http {
            id: "2".into(),
            url: "http://127.0.0.1:8000/mcp/".into(),
            method: Some("TRACE".into()),
            headers: None,
            body_b64: None,
            timeout_sec: None,
        };
        assert_eq!(
            bad_method.validate(&t),
            Err(PleProtocolError::InvalidHttpMethod)
        );
    }

    #[test]
    fn usage_enforces_exact_json_integer_range() {
        let t = task();
        let good = HarnessFrame::Usage {
            model: Some("model".into()),
            input_tokens: Some(MAX_SAFE_JSON_INTEGER),
            output_tokens: None,
            cache_read_tokens: Some(0),
        };
        assert!(good.validate(&t).is_ok());
        let bad = HarnessFrame::Usage {
            model: None,
            input_tokens: Some(MAX_SAFE_JSON_INTEGER + 1),
            output_tokens: None,
            cache_read_tokens: None,
        };
        assert_eq!(bad.validate(&t), Err(PleProtocolError::InvalidUsage));
    }

    #[test]
    fn frame_limit_is_enforced() {
        let t = task();
        let huge = HarnessFrame::Log {
            text: "x".repeat(MAX_FRAME_BYTES),
        };
        assert!(matches!(
            huge.validate(&t),
            Err(PleProtocolError::FrameTooLarge(_))
        ));
    }

    #[test]
    fn serializer_validates_before_emitting_frames() {
        let t = task();
        let good = HarnessFrame::Done {
            final_message: "completed".into(),
        };
        let encoded = serialize_harness_frame(&good, &t).unwrap();
        assert!(encoded.len() < MAX_FRAME_BYTES);
        let bad = HarnessFrame::Exec {
            id: "1".into(),
            command: "".into(),
            timeout_sec: None,
        };
        assert!(serialize_harness_frame(&bad, &t).is_err());
    }
}
