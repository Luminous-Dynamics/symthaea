// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! FoveationManager: coordinates dorsal→ventral foveation dispatch.
//!
//! Manages a priority queue of salient regions, dispatches the most
//! surprising ones to the background ventral pipeline, and collects
//! completed results for GWT injection.

use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::sync::{mpsc, Arc};

/// Default byte budget for immutable source-frame retention (64 MiB).
/// This bounds pixel payloads rather than assuming every display frame has
/// the same dimensions or channel count.
const DEFAULT_MAX_RETAINED_SOURCE_BYTES: usize = 64 * 1024 * 1024;
/// Bound source-registry growth; one stable source ID is reused across epochs.
const MAX_TRACKED_CAPTURE_SOURCES: usize = 16;
/// Avoid unbounded or accidentally personal identifiers in the capture registry.
const MAX_CAPTURE_SOURCE_ID_BYTES: usize = 256;

use crate::channel::FoveationChannel;
use crate::crop::extract_crop;
use crate::types::{
    CaptureFrameIdentity, CaptureSourceIdentity, CaptureTimestampOrigin, FoveationConfig,
    FoveationRequest, FoveationResult, FoveationTelemetry, FrameBuffer,
};

/// Prioritized request wrapper for the BinaryHeap (highest surprise first).
#[derive(Debug, Clone)]
struct PrioritizedRequest {
    grid_row: usize,
    grid_col: usize,
    surprise: f32,
    source_id: String,
    source_epoch: u64,
    timestamp_origin: CaptureTimestampOrigin,
    frame_id: u64,
    timestamp_us: u64,
    velocity: [f32; 2],
}

/// Complete identity of one retained source frame.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceFrameKey {
    source_id: String,
    source_epoch: u64,
    timestamp_origin: CaptureTimestampOrigin,
    frame_id: u64,
    timestamp_us: u64,
}

/// Immutable pixels plus the capture-session identity that produced them.
#[derive(Debug, Clone)]
struct StoredSourceFrame {
    source: CaptureSourceIdentity,
    timestamp_origin: CaptureTimestampOrigin,
    frame: FrameBuffer,
}

/// Last accepted ordering information for one stable source ID.
///
/// Keeping this small high-water mark after pixel eviction prevents a source
/// from reusing an old frame identity with different pixels.
#[derive(Debug, Clone, Copy)]
struct SourceProgress {
    source_epoch: u64,
    timestamp_origin: CaptureTimestampOrigin,
    last_sequence: u64,
    last_captured_at_us: u64,
}

impl PartialEq for PrioritizedRequest {
    fn eq(&self, other: &Self) -> bool {
        self.surprise.total_cmp(&other.surprise) == std::cmp::Ordering::Equal
    }
}

impl Eq for PrioritizedRequest {}

impl PartialOrd for PrioritizedRequest {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrioritizedRequest {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.surprise.total_cmp(&other.surprise)
    }
}

/// Manages the foveation bridge between dorsal surprise and ventral recognition.
///
/// # Lifecycle
///
/// 1. `on_frame()` — store the latest full-res frame for cropping
/// 2. `on_saliency()` — enqueue salient patches from the SurpriseMap
/// 3. `tick()` — dispatch highest-priority request + collect completed results
/// 4. `drain_results()` — pop all ready results for GWT injection
pub struct FoveationManager {
    config: FoveationConfig,
    channel: FoveationChannel,
    pending: BinaryHeap<PrioritizedRequest>,
    max_pending_requests: usize,
    pending_requests_dropped: u64,
    in_flight: Vec<mpsc::Receiver<FoveationResult>>,
    results: VecDeque<FoveationResult>,
    last_dispatch_us: u64,
    next_id: u64,
    /// Complete key of the newest accepted frame; the pixel allocation lives only
    /// in `frame_history`, avoiding a second full-resolution copy.
    latest_frame_key: Option<SourceFrameKey>,
    /// Immutable source frames with source/session identity, bounded by pixel bytes.
    frame_history: VecDeque<Arc<StoredSourceFrame>>,
    /// Bounded per-source high-water marks survive pixel eviction.
    source_progress: HashMap<String, SourceProgress>,
    non_monotonic_source_frames: u64,
    source_registry_rejections: u64,
    retained_source_bytes: usize,
    max_retained_source_bytes: usize,
    stale_requests_dropped: u64,
    source_frame_evictions: u64,
    oversized_source_frames: u64,
    invalid_source_frames: u64,
    frame_identity_collisions: u64,
    patch_size: usize,
    // Neuromodulated effective parameters (updated via modulate())
    effective_surprise_threshold: f32,
    effective_max_concurrent: usize,
    // Telemetry counters
    total_dispatched: u64,
    total_completed: u64,
    avg_processing_time_us: f32,
    last_confidence: f32,
}

impl FoveationManager {
    /// Create a new FoveationManager with the default 64 MiB source-frame budget.
    pub fn new(config: FoveationConfig, patch_size: usize) -> Self {
        Self::new_with_frame_history_budget(
            config,
            patch_size,
            DEFAULT_MAX_RETAINED_SOURCE_BYTES,
        )
    }

    /// Create a manager with an explicit byte budget for retained source frames.
    ///
    /// The pending priority queue defaults to four times the channel depth
    /// (minimum one request); use `new_with_limits` to override both limits.
    pub fn new_with_frame_history_budget(
        config: FoveationConfig,
        patch_size: usize,
        max_retained_source_bytes: usize,
    ) -> Self {
        let max_pending_requests = config.channel_depth.saturating_mul(4).max(1);
        Self::new_with_limits(
            config,
            patch_size,
            max_retained_source_bytes,
            max_pending_requests,
        )
    }

    /// Create a manager with explicit source-frame byte and pending-request limits.
    ///
    /// A zero pending limit disables queuing. When the queue is full, a new
    /// request replaces the lowest-priority pending request only when its
    /// surprise score is strictly higher; otherwise the new request is dropped.
    pub fn new_with_limits(
        config: FoveationConfig,
        patch_size: usize,
        max_retained_source_bytes: usize,
        max_pending_requests: usize,
    ) -> Self {
        let channel = FoveationChannel::spawn(&config);
        let effective_surprise_threshold = config.min_surprise_threshold;
        let effective_max_concurrent = config.max_concurrent;
        Self {
            config,
            channel,
            pending: BinaryHeap::new(),
            max_pending_requests,
            pending_requests_dropped: 0,
            in_flight: Vec::new(),
            results: VecDeque::new(),
            last_dispatch_us: 0,
            next_id: 0,
            latest_frame_key: None,
            frame_history: VecDeque::new(),
            source_progress: HashMap::new(),
            non_monotonic_source_frames: 0,
            source_registry_rejections: 0,
            retained_source_bytes: 0,
            max_retained_source_bytes,
            stale_requests_dropped: 0,
            source_frame_evictions: 0,
            oversized_source_frames: 0,
            invalid_source_frames: 0,
            frame_identity_collisions: 0,
            patch_size,
            effective_surprise_threshold,
            effective_max_concurrent,
            total_dispatched: 0,
            total_completed: 0,
            avg_processing_time_us: 0.0,
            last_confidence: 0.0,
        }
    }

    /// Store an immutable source frame for future cropping under an explicitly
    /// synthetic legacy source/timestamp identity.
    pub fn on_frame(&mut self, frame: FrameBuffer) {
        let capture = CaptureFrameIdentity::legacy(frame.frame_id, frame.timestamp_us);
        self.on_frame_with_capture(frame, capture);
    }

    /// Compatibility adapter for callers that know the source but not its clock.
    ///
    /// This marks the timestamp as backend-monotonic only for callers whose
    /// contract guarantees that property. New capture integrations should use
    /// `on_frame_with_capture` and state the timestamp origin explicitly.
    pub fn on_frame_with_source(
        &mut self,
        frame: FrameBuffer,
        source: CaptureSourceIdentity,
    ) {
        let capture = CaptureFrameIdentity {
            source,
            sequence: frame.frame_id,
            captured_at_us: frame.timestamp_us,
            timestamp_origin: CaptureTimestampOrigin::BackendMonotonic,
        };
        self.on_frame_with_capture(frame, capture);
    }

    /// Store a source frame with complete capture/session/clock provenance.
    ///
    /// Sequence and timestamp must describe the same source frame as the
    /// FrameBuffer. Inconsistent metadata is rejected before retention.
    pub fn on_frame_with_capture(
        &mut self,
        frame: FrameBuffer,
        capture: CaptureFrameIdentity,
    ) {
        let source = capture.source.clone();
        let expected_len = (frame.width as usize)
            .checked_mul(frame.height as usize)
            .and_then(|pixels| pixels.checked_mul(frame.channels));

        if source.source_id.trim().is_empty()
            || source.source_id.len() > MAX_CAPTURE_SOURCE_ID_BYTES
            || capture.sequence != frame.frame_id
            || capture.captured_at_us != frame.timestamp_us
            || frame.width == 0
            || frame.height == 0
            || !matches!(frame.channels, 1 | 3)
            || expected_len != Some(frame.pixels.len())
        {
            self.invalid_source_frames += 1;
            self.latest_frame_key = None;
            return;
        }

        let key = SourceFrameKey {
            source_id: source.source_id.clone(),
            source_epoch: source.source_epoch,
            timestamp_origin: capture.timestamp_origin,
            frame_id: frame.frame_id,
            timestamp_us: frame.timestamp_us,
        };
        let frame_bytes = frame.pixels.len();

        // A repeated identity is acceptable only when it denotes identical
        // source data. Rebinding an identity to different pixels would make
        // every downstream semantic claim ambiguous, so invalidate the store.
        let same_identity = self.frame_history.iter().find(|existing| {
            existing.source == source
                && existing.frame.frame_id == key.frame_id
                && existing.frame.timestamp_us == key.timestamp_us
                && existing.timestamp_origin == key.timestamp_origin
        });
        if let Some(existing) = same_identity {
            let identical = existing.frame.width == frame.width
                && existing.frame.height == frame.height
                && existing.frame.channels == frame.channels
                && existing.frame.pixels == frame.pixels;
            if identical {
                // A replay of the current latest frame is idempotent. Replaying
                // an older retained frame must not rewind active perception.
                if self.latest_frame_key.as_ref() != Some(&key) {
                    self.latest_frame_key = None;
                }
                return;
            }

            self.frame_history.clear();
            self.retained_source_bytes = 0;
            self.latest_frame_key = None;
            self.frame_identity_collisions += 1;
            return;
        }

        // Retain only a small high-water mark per stable source ID. This
        // survives pixel eviction, preventing an evicted (frame_id, timestamp)
        // from being replayed with different pixels and mistaken for new data.
        if let Some(progress) = self.source_progress.get_mut(&source.source_id) {
            if source.source_epoch < progress.source_epoch {
                self.non_monotonic_source_frames += 1;
                self.latest_frame_key = None;
                return;
            }

            if source.source_epoch > progress.source_epoch {
                progress.source_epoch = source.source_epoch;
                progress.timestamp_origin = capture.timestamp_origin;
                progress.last_sequence = frame.frame_id;
                progress.last_captured_at_us = frame.timestamp_us;
            } else if capture.timestamp_origin != progress.timestamp_origin
                || frame.frame_id <= progress.last_sequence
                || frame.timestamp_us < progress.last_captured_at_us
            {
                self.non_monotonic_source_frames += 1;
                self.latest_frame_key = None;
                return;
            } else {
                progress.last_sequence = frame.frame_id;
                progress.last_captured_at_us = frame.timestamp_us;
            }
        } else {
            if self.source_progress.len() >= MAX_TRACKED_CAPTURE_SOURCES {
                self.source_registry_rejections += 1;
                self.latest_frame_key = None;
                return;
            }
            self.source_progress.insert(
                source.source_id.clone(),
                SourceProgress {
                    source_epoch: source.source_epoch,
                    timestamp_origin: capture.timestamp_origin,
                    last_sequence: frame.frame_id,
                    last_captured_at_us: frame.timestamp_us,
                },
            );
        }

        if frame_bytes > self.max_retained_source_bytes {
            self.oversized_source_frames += 1;
            self.latest_frame_key = None;
            return;
        }

        // Evict the oldest frames until the new allocation fits. This
        // subtraction-first form avoids overflow in byte accounting.
        let retained_limit = self.max_retained_source_bytes - frame_bytes;
        while self.retained_source_bytes > retained_limit {
            let Some(evicted) = self.frame_history.pop_front() else {
                break;
            };
            self.retained_source_bytes = self
                .retained_source_bytes
                .saturating_sub(evicted.frame.pixels.len());
            self.source_frame_evictions += 1;
        }

        self.retained_source_bytes += frame_bytes;
        self.frame_history.push_back(Arc::new(StoredSourceFrame {
            source,
            timestamp_origin: capture.timestamp_origin,
            frame,
        }));
        self.latest_frame_key = Some(key);
    }

    /// Find the exact source frame for a queued request. A matching frame
    /// number and timestamp are insufficient without source ID and epoch.
    fn frame_for_request(
        &self,
        request: &PrioritizedRequest,
    ) -> Option<&Arc<StoredSourceFrame>> {
        self.frame_history.iter().find(|stored| {
            stored.source.source_id == request.source_id
                && stored.source.source_epoch == request.source_epoch
                && stored.frame.frame_id == request.frame_id
                && stored.frame.timestamp_us == request.timestamp_us
                && stored.timestamp_origin == request.timestamp_origin
        })
    }

    /// Number of queued requests dropped because their source frame aged out
    /// of the bounded history before dispatch.
    pub fn stale_requests_dropped(&self) -> u64 {
        self.stale_requests_dropped
    }

    /// Maximum number of queued requests retained before priority admission drops work.
    pub fn max_pending_requests(&self) -> usize {
        self.max_pending_requests
    }

    /// Number of pending requests rejected or displaced by priority admission.
    pub fn pending_requests_dropped(&self) -> u64 {
        self.pending_requests_dropped
    }

    /// Number of pixel-payload bytes currently retained for source frames.
    pub fn retained_source_bytes(&self) -> usize {
        self.retained_source_bytes
    }

    /// Configured upper bound for retained source-frame pixel payloads.
    pub fn max_retained_source_bytes(&self) -> usize {
        self.max_retained_source_bytes
    }

    /// Number of source frames evicted to stay within the byte budget.
    pub fn source_frame_evictions(&self) -> u64 {
        self.source_frame_evictions
    }

    /// Number of frames rejected because their pixel payload exceeded the budget.
    pub fn oversized_source_frames(&self) -> u64 {
        self.oversized_source_frames
    }

    /// Number of malformed frames rejected before they could be observed.
    pub fn invalid_source_frames(&self) -> u64 {
        self.invalid_source_frames
    }

    /// Number of duplicate frame identities that referred to different pixels.
    pub fn frame_identity_collisions(&self) -> u64 {
        self.frame_identity_collisions
    }

    /// Number of source frames rejected for replayed or backward sequence/time.
    pub fn non_monotonic_source_frames(&self) -> u64 {
        self.non_monotonic_source_frames
    }

    /// Number of previously unseen source IDs rejected after the registry limit.
    pub fn source_registry_rejections(&self) -> u64 {
        self.source_registry_rejections
    }

    /// Number of stable source IDs currently tracked by the bounded high-water registry.
    pub fn tracked_capture_sources(&self) -> usize {
        self.source_progress.len()
    }

    /// Admit a request into a bounded priority queue.
    ///
    /// Under pressure, preserve the highest-surprise pending work. The drop
    /// counter includes both rejected arrivals and previously queued requests
    /// displaced by a higher-priority arrival.
    fn enqueue_request(&mut self, request: PrioritizedRequest) {
        if self.max_pending_requests == 0 {
            self.pending_requests_dropped += 1;
            return;
        }

        if self.pending.len() < self.max_pending_requests {
            self.pending.push(request);
            return;
        }

        let lowest_index = self
            .pending
            .as_slice()
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.surprise.total_cmp(&right.surprise))
            .map(|(index, _)| index);

        let Some(lowest_index) = lowest_index else {
            self.pending_requests_dropped += 1;
            return;
        };

        let should_replace = request.surprise
            > self.pending.as_slice()[lowest_index].surprise;
        if should_replace {
            let mut requests = std::mem::take(&mut self.pending).into_vec();
            requests[lowest_index] = request;
            self.pending = BinaryHeap::from(requests);
        }
        self.pending_requests_dropped += 1;
    }

    /// Enqueue salient patches from the dorsal stream.
    ///
    /// `patches` is a slice of `(row, col, surprise_value, velocity)` tuples,
    /// typically from `SurpriseMap::salient_patches()` combined with motion vectors.
    /// The velocity `[dx, dy]` in pixels/frame is used for predictive binding:
    /// when the ventral result arrives 100-200ms later, the cognitive loop
    /// compensates for object motion.
    pub fn on_saliency(&mut self, patches: &[(usize, usize, f32, [f32; 2])]) {
        let Some(frame_key) = self.latest_frame_key.as_ref() else {
            return; // No valid, retained source frame
        };
        let source_id = frame_key.source_id.clone();
        let source_epoch = frame_key.source_epoch;
        let frame_id = frame_key.frame_id;
        let timestamp_us = frame_key.timestamp_us;
        let timestamp_origin = frame_key.timestamp_origin;

        for &(row, col, surprise, velocity) in patches {
            if surprise >= self.effective_surprise_threshold {
                self.enqueue_request(PrioritizedRequest {
                    grid_row: row,
                    grid_col: col,
                    surprise,
                    source_id: source_id.clone(),
                    source_epoch,
                    timestamp_origin,
                    frame_id,
                    timestamp_us,
                    velocity,
                });
            }
        }
    }

    /// Main tick: dispatch one request (if budget allows) and collect results.
    ///
    /// Call this once per cognitive cycle. It:
    /// 1. Collects any completed in-flight results
    /// 2. Dispatches the highest-priority pending request (if budget allows)
    pub fn tick(&mut self, now_us: u64) {
        // Collect completed results
        self.collect_results();

        // Check dispatch budget (uses neuromodulated effective value)
        if self.in_flight.len() >= self.effective_max_concurrent {
            return;
        }

        let cooldown_us = self.config.cooldown_ms * 1000;
        if now_us.saturating_sub(self.last_dispatch_us) < cooldown_us {
            return;
        }

        // Dispatch highest-priority pending request from its exact source frame.
        if let Some(prioritized) = self.pending.pop() {
            let source_frame = self.frame_for_request(&prioritized).cloned();
            let Some(source_frame) = source_frame else {
                // The source frame aged out of the bounded history. Dropping is
                // safer than cropping newer pixels and retaining stale metadata.
                self.stale_requests_dropped += 1;
                return;
            };
            let frame = &source_frame.frame;

            let (crop_pixels, crop_width, crop_height) = extract_crop(
                frame,
                prioritized.grid_row,
                prioritized.grid_col,
                self.patch_size,
                1, // 1 patch padding for context
                self.config.max_crop_pixels,
            );

            if crop_width > 0 && crop_height > 0 {
                let id = self.next_id;
                self.next_id += 1;

                let request = FoveationRequest {
                    id,
                    crop_pixels,
                    crop_width,
                    crop_height,
                    channels: frame.channels,
                    grid_row: prioritized.grid_row,
                    grid_col: prioritized.grid_col,
                    surprise_value: prioritized.surprise,
                    source: CaptureSourceIdentity {
                        source_id: prioritized.source_id.clone(),
                        source_epoch: prioritized.source_epoch,
                    },
                    timestamp_origin: prioritized.timestamp_origin,
                    frame_id: prioritized.frame_id,
                    timestamp_us: prioritized.timestamp_us,
                    velocity: prioritized.velocity,
                };

                match self.channel.request(request) {
                    Ok(rx) => {
                        self.in_flight.push(rx);
                        self.last_dispatch_us = now_us;
                        self.total_dispatched += 1;
                    }
                    Err(_) => {
                        // Channel full — re-enqueue while the source frame remains retained.
                        self.pending.push(prioritized);
                    }
                }
            }
        }
    }

    /// Collect completed results from in-flight receivers.
    fn collect_results(&mut self) {
        let mut still_in_flight = Vec::new();

        for rx in self.in_flight.drain(..) {
            match rx.try_recv() {
                Ok(result) => {
                    self.total_completed += 1;
                    // Exponential moving average of processing time
                    let alpha = 0.2;
                    self.avg_processing_time_us = self.avg_processing_time_us * (1.0 - alpha)
                        + result.processing_time_us as f32 * alpha;
                    self.last_confidence = result.confidence;
                    self.results.push_back(result);
                }
                Err(mpsc::TryRecvError::Empty) => {
                    // Still processing
                    still_in_flight.push(rx);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    // Thread died — discard
                }
            }
        }

        self.in_flight = still_in_flight;
    }

    /// Drain all ready results for GWT injection.
    pub fn drain_results(&mut self) -> Vec<FoveationResult> {
        self.results.drain(..).collect()
    }

    /// Get current telemetry for CycleMetadata.
    pub fn telemetry(&self) -> FoveationTelemetry {
        FoveationTelemetry {
            pending_count: self.pending.len(),
            in_flight_count: self.in_flight.len(),
            ready_count: self.results.len(),
            total_dispatched: self.total_dispatched,
            total_completed: self.total_completed,
            avg_processing_time_us: self.avg_processing_time_us,
            last_confidence: self.last_confidence,
        }
    }

    /// Number of pending requests in the queue.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Number of in-flight requests.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// Number of ready results.
    pub fn ready_count(&self) -> usize {
        self.results.len()
    }

    /// Clear the pending queue.
    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Access the current config.
    pub fn config(&self) -> &FoveationConfig {
        &self.config
    }

    /// Apply neuromodulated budgeting from the cognitive loop.
    ///
    /// Called once per tick with the current neuromodulator levels (0.0–2.0).
    ///
    /// * **Noradrenaline (NE)** modulates the surprise threshold (attention aperture):
    ///   - Low NE (< 1.0): broadens attention → lowers threshold (more foveations)
    ///   - High NE (> 1.0): narrows attention → raises threshold (fewer, more urgent)
    ///
    /// * **Dopamine (DA)** modulates compute budget (concurrent capacity):
    ///   - Low DA (< 1.0): reduces budget → fewer concurrent foveations
    ///   - High DA (> 1.0): increases budget → more concurrent foveations
    ///
    /// Both scale around 1.0 as baseline (no modulation).
    pub fn modulate(&mut self, ne: f32, da: f32) {
        let ne = ne.clamp(0.0, 2.0);
        let da = da.clamp(0.0, 2.0);

        // NE scales surprise threshold: base * ne (higher NE → higher threshold)
        self.effective_surprise_threshold = self.config.min_surprise_threshold * ne.max(0.1);

        // DA scales max concurrent: base * da, rounded, min 1
        let base = self.config.max_concurrent as f32;
        self.effective_max_concurrent = (base * da).round().max(1.0) as usize;
    }

    /// Current effective surprise threshold (after neuromodulation).
    pub fn effective_surprise_threshold(&self) -> f32 {
        self.effective_surprise_threshold
    }

    /// Current effective max concurrent (after neuromodulation).
    pub fn effective_max_concurrent(&self) -> usize {
        self.effective_max_concurrent
    }

    /// Predict current grid position given velocity and processing latency.
    ///
    /// Because ventral processing takes 50-200ms, the recognized object may
    /// have moved since the crop was captured. This compensates by projecting
    /// the original grid position forward in time using the motion vector.
    pub fn predict_current_position(result: &crate::types::FoveationResult) -> (usize, usize) {
        let dt_frames = result.processing_time_us as f32 / 20_000.0; // ~50fps
        let pred_row = result.grid_row as f32 + result.velocity[1] * dt_frames;
        let pred_col = result.grid_col as f32 + result.velocity[0] * dt_frames;
        (
            pred_row.round().max(0.0) as usize,
            pred_col.round().max(0.0) as usize,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(w: u32, h: u32, val: u8) -> FrameBuffer {
        FrameBuffer {
            pixels: vec![val; (w * h) as usize],
            width: w,
            height: h,
            channels: 1,
            frame_id: 1,
            timestamp_us: 1_000_000,
        }
    }

    fn default_manager() -> FoveationManager {
        FoveationManager::new(FoveationConfig::default(), 8)
    }
    
    #[test]
    fn queued_request_resolves_its_original_frame_after_newer_frame_arrives() {
        let mut mgr = default_manager();
        let original = make_frame(64, 64, 17);
        let request = PrioritizedRequest {
            grid_row: 0,
            grid_col: 0,
            surprise: 0.9,
            source_id: "legacy-unspecified".into(),
            source_epoch: 0,
            timestamp_origin: CaptureTimestampOrigin::Synthetic,
            frame_id: original.frame_id,
            timestamp_us: original.timestamp_us,
            velocity: [0.0, 0.0],
        };
        mgr.on_frame(original.clone());
        mgr.on_frame(FrameBuffer {
            pixels: vec![99; 64 * 64],
            width: 64,
            height: 64,
            channels: 1,
            frame_id: 2,
            timestamp_us: 2_000_000,
        });

        let resolved = mgr.frame_for_request(&request).expect("original frame retained");
        assert_eq!(resolved.frame.frame_id, original.frame_id);
        assert_eq!(resolved.frame.timestamp_us, original.timestamp_us);
        assert_eq!(resolved.frame.pixels[0], 17);
    }

    #[test]
    fn source_frame_history_is_bounded_by_bytes_and_old_requests_are_not_rebound() {
        let mut mgr = FoveationManager::new_with_frame_history_budget(
            FoveationConfig::default(),
            8,
            128,
        );
        for frame_id in 0..3 {
            mgr.on_frame(FrameBuffer {
                pixels: vec![frame_id as u8; 8 * 8],
                width: 8,
                height: 8,
                channels: 1,
                frame_id,
                timestamp_us: frame_id * 1_000,
            });
        }
        let expired = PrioritizedRequest {
            grid_row: 0,
            grid_col: 0,
            surprise: 1.0,
            source_id: "legacy-unspecified".into(),
            source_epoch: 0,
            timestamp_origin: CaptureTimestampOrigin::Synthetic,
            frame_id: 0,
            timestamp_us: 0,
            velocity: [0.0, 0.0],
        };
        assert!(mgr.frame_for_request(&expired).is_none());
        assert_eq!(mgr.frame_history.len(), 2);
        assert_eq!(mgr.retained_source_bytes(), 128);
        assert_eq!(mgr.source_frame_evictions(), 1);
    }

    #[test]
    fn reused_frame_id_and_timestamp_from_another_source_do_not_alias() {
        let mut mgr = default_manager();
        mgr.on_frame_with_source(
            FrameBuffer {
                pixels: vec![11; 64 * 64],
                width: 64,
                height: 64,
                channels: 1,
                frame_id: 7,
                timestamp_us: 70_000,
            },
            CaptureSourceIdentity::new("portal-A", 1).unwrap(),
        );
        mgr.on_frame_with_source(
            FrameBuffer {
                pixels: vec![22; 64 * 64],
                width: 64,
                height: 64,
                channels: 1,
                frame_id: 7,
                timestamp_us: 70_000,
            },
            CaptureSourceIdentity::new("portal-B", 1).unwrap(),
        );

        let request_a = PrioritizedRequest {
            grid_row: 0,
            grid_col: 0,
            surprise: 0.9,
            source_id: "portal-A".into(),
            source_epoch: 1,
            timestamp_origin: CaptureTimestampOrigin::BackendMonotonic,
            frame_id: 7,
            timestamp_us: 70_000,
            velocity: [0.0, 0.0],
        };
        let request_b = PrioritizedRequest {
            source_id: "portal-B".into(),
            ..request_a.clone()
        };

        let frame_a = mgr.frame_for_request(&request_a).unwrap();
        let frame_b = mgr.frame_for_request(&request_b).unwrap();
        assert_eq!(frame_a.frame.pixels[0], 11);
        assert_eq!(frame_b.frame.pixels[0], 22);
        assert_ne!(frame_a.source, frame_b.source);
    }

    #[test]
    fn evicted_frame_identity_cannot_be_replayed_with_different_pixels() {
        let mut mgr = FoveationManager::new_with_frame_history_budget(
            FoveationConfig::default(),
            8,
            128,
        );
        let source = CaptureSourceIdentity::new("portal-replay-test", 5).unwrap();

        for sequence in 1..=3 {
            mgr.on_frame_with_source(
                FrameBuffer {
                    pixels: vec![sequence as u8; 8 * 8],
                    width: 8,
                    height: 8,
                    channels: 1,
                    frame_id: sequence,
                    timestamp_us: sequence * 1_000,
                },
                source.clone(),
            );
        }
        assert_eq!(mgr.frame_history.len(), 2);
        assert_eq!(mgr.source_frame_evictions(), 1);
        let retained_before = mgr.retained_source_bytes();

        // Sequence 1 has been evicted; a changed payload under the same source
        // identity must still be rejected by the source high-water mark.
        mgr.on_frame_with_source(
            FrameBuffer {
                pixels: vec![99; 8 * 8],
                width: 8,
                height: 8,
                channels: 1,
                frame_id: 1,
                timestamp_us: 1_000,
            },
            source,
        );

        assert_eq!(mgr.non_monotonic_source_frames(), 1);
        assert_eq!(mgr.retained_source_bytes(), retained_before);
        assert!(mgr.latest_frame_key.is_none());
    }

    #[test]
    fn source_epoch_advance_resets_sequence_high_water_mark() {
        let mut mgr = default_manager();
        let source = CaptureSourceIdentity::new("portal-epoch-reset", 1).unwrap();
        mgr.on_frame_with_source(
            FrameBuffer {
                pixels: vec![11; 8 * 8],
                width: 8,
                height: 8,
                channels: 1,
                frame_id: 100,
                timestamp_us: 9_000_000,
            },
            source,
        );
        mgr.on_frame_with_source(
            FrameBuffer {
                pixels: vec![22; 8 * 8],
                width: 8,
                height: 8,
                channels: 1,
                frame_id: 0,
                timestamp_us: 0,
            },
            CaptureSourceIdentity::new("portal-epoch-reset", 2).unwrap(),
        );

        assert_eq!(mgr.non_monotonic_source_frames(), 0);
        assert_eq!(mgr.latest_frame_key.as_ref().unwrap().source_epoch, 2);
        assert_eq!(mgr.latest_frame_key.as_ref().unwrap().frame_id, 0);
    }

    #[test]
    fn timestamp_clock_domain_cannot_change_without_new_epoch() {
        let mut mgr = default_manager();
        let source = CaptureSourceIdentity::new("portal-clock-domain", 1).unwrap();
        mgr.on_frame_with_capture(
            make_frame(8, 8, 10),
            CaptureFrameIdentity {
                source: source.clone(),
                sequence: 1,
                captured_at_us: 10_000,
                timestamp_origin: CaptureTimestampOrigin::BackendMonotonic,
            },
        );
        mgr.on_frame_with_capture(
            make_frame(8, 8, 11),
            CaptureFrameIdentity {
                source: source.clone(),
                sequence: 2,
                captured_at_us: 11_000,
                timestamp_origin: CaptureTimestampOrigin::AdapterIngressMonotonic,
            },
        );
        assert_eq!(mgr.non_monotonic_source_frames(), 1);
        assert!(mgr.latest_frame_key.is_none());

        mgr.on_frame_with_capture(
            make_frame(8, 8, 12),
            CaptureFrameIdentity {
                source: CaptureSourceIdentity::new("portal-clock-domain", 2).unwrap(),
                sequence: 0,
                captured_at_us: 1_000,
                timestamp_origin: CaptureTimestampOrigin::AdapterIngressMonotonic,
            },
        );
        assert_eq!(mgr.non_monotonic_source_frames(), 1);
        assert_eq!(mgr.latest_frame_key.as_ref().unwrap().source_epoch, 2);
    }

    #[test]
    fn source_registry_is_bounded() {
        let mut mgr = default_manager();
        for index in 0..MAX_TRACKED_CAPTURE_SOURCES {
            mgr.on_frame_with_source(
                make_frame(8, 8, index as u8),
                CaptureSourceIdentity::new(format!("source-{index}"), 1).unwrap(),
            );
        }
        mgr.on_frame_with_source(
            make_frame(8, 8, 250),
            CaptureSourceIdentity::new("one-too-many", 1).unwrap(),
        );

        assert_eq!(mgr.tracked_capture_sources(), MAX_TRACKED_CAPTURE_SOURCES);
        assert_eq!(mgr.source_registry_rejections(), 1);
    }

    #[test]
    fn capture_source_identity_survives_foveation_dispatch() {
        let config = FoveationConfig {
            cooldown_ms: 0,
            max_concurrent: 1,
            ..FoveationConfig::default()
        };
        let mut mgr = FoveationManager::new(config, 8);
        let source = CaptureSourceIdentity::new("portal-live-test", 44).unwrap();
        mgr.on_frame_with_capture(
            FrameBuffer {
                pixels: vec![128; 64 * 64],
                width: 64,
                height: 64,
                channels: 1,
                frame_id: 123,
                timestamp_us: 456_000,
            },
            CaptureFrameIdentity {
                source: source.clone(),
                sequence: 123,
                captured_at_us: 456_000,
                timestamp_origin: CaptureTimestampOrigin::AdapterIngressMonotonic,
            },
        );
        mgr.on_saliency(&[(0, 0, 0.95, [0.0, 0.0])]);
        mgr.tick(1_000_000);

        for attempt in 0..50 {
            if mgr.ready_count() > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
            mgr.tick(1_100_000 + attempt * 100_000);
        }

        let results = mgr.drain_results();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].source, source);
        assert_eq!(
            results[0].timestamp_origin,
            CaptureTimestampOrigin::AdapterIngressMonotonic
        );
        assert_eq!(results[0].source_frame_id, 123);
        assert_eq!(results[0].source_timestamp_us, 456_000);
    }

    #[test]
    fn source_epoch_separates_restarted_capture_sessions() {
        let mut mgr = default_manager();
        mgr.on_frame_with_source(
            make_frame(8, 8, 11),
            CaptureSourceIdentity::new("portal-A", 1).unwrap(),
        );
        let old_session = PrioritizedRequest {
            grid_row: 0,
            grid_col: 0,
            surprise: 0.9,
            source_id: "portal-A".into(),
            source_epoch: 1,
            timestamp_origin: CaptureTimestampOrigin::BackendMonotonic,
            frame_id: 1,
            timestamp_us: 1_000_000,
            velocity: [0.0, 0.0],
        };
        mgr.on_frame_with_source(
            make_frame(8, 8, 22),
            CaptureSourceIdentity::new("portal-A", 2).unwrap(),
        );

        let old = mgr.frame_for_request(&old_session).unwrap();
        assert_eq!(old.frame.pixels[0], 11);
        assert_eq!(mgr.latest_frame_key.as_ref().unwrap().source_epoch, 2);
    }

    #[test]
    fn empty_source_identity_is_rejected() {
        let mut mgr = default_manager();
        mgr.on_frame_with_source(make_frame(8, 8, 1), CaptureSourceIdentity {
            source_id: "  ".into(),
            source_epoch: 1,
        });
        assert_eq!(mgr.invalid_source_frames(), 1);
        assert_eq!(mgr.retained_source_bytes(), 0);
        assert!(mgr.latest_frame_key.is_none());
    }

    #[test]
    fn pending_queue_is_bounded_and_keeps_highest_surprise_requests() {
        let mut mgr = FoveationManager::new_with_limits(
            FoveationConfig::default(),
            8,
            1024,
            2,
        );
        mgr.on_frame(make_frame(64, 64, 1));
        mgr.on_saliency(&[
            (0, 0, 0.6, [0.0, 0.0]),
            (1, 1, 0.9, [0.0, 0.0]),
            (2, 2, 0.7, [0.0, 0.0]),
        ]);

        assert_eq!(mgr.pending_count(), 2);
        assert_eq!(mgr.max_pending_requests(), 2);
        assert_eq!(mgr.pending_requests_dropped(), 1);

        let first = mgr.pending.pop().expect("highest-priority request");
        let second = mgr.pending.pop().expect("second-highest request");
        assert!((first.surprise - 0.9).abs() < f32::EPSILON);
        assert!((second.surprise - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn pending_queue_zero_capacity_rejects_all_requests() {
        let mut mgr = FoveationManager::new_with_limits(
            FoveationConfig::default(),
            8,
            1024,
            0,
        );
        mgr.on_frame(make_frame(64, 64, 1));
        mgr.on_saliency(&[
            (0, 0, 0.8, [0.0, 0.0]),
            (1, 1, 0.9, [0.0, 0.0]),
        ]);

        assert_eq!(mgr.pending_count(), 0);
        assert_eq!(mgr.pending_requests_dropped(), 2);
    }

    #[test]
    fn oversized_frame_is_not_retained_or_used_for_new_saliency() {
        let mut mgr = FoveationManager::new_with_frame_history_budget(
            FoveationConfig::default(),
            8,
            64,
        );
        mgr.on_frame(make_frame(8, 8, 1));
        mgr.on_frame(FrameBuffer {
            pixels: vec![2; 16 * 8],
            width: 16,
            height: 8,
            channels: 1,
            frame_id: 2,
            timestamp_us: 2_000_000,
        });

        assert_eq!(mgr.oversized_source_frames(), 1);
        assert_eq!(mgr.retained_source_bytes(), 64);
        assert!(mgr.latest_frame_key.is_none());
        mgr.on_saliency(&[(0, 0, 0.9, [0.0, 0.0])]);
        assert_eq!(mgr.pending_count(), 0);
    }

    #[test]
    fn malformed_frame_layout_is_rejected() {
        let mut mgr = default_manager();
        mgr.on_frame(FrameBuffer {
            pixels: vec![7; 63],
            width: 8,
            height: 8,
            channels: 1,
            frame_id: 1,
            timestamp_us: 1_000,
        });

        assert_eq!(mgr.invalid_source_frames(), 1);
        assert_eq!(mgr.retained_source_bytes(), 0);
        assert!(mgr.latest_frame_key.is_none());
    }

    #[test]
    fn identical_repeated_frame_identity_does_not_duplicate_storage() {
        let mut mgr = default_manager();
        let frame = make_frame(64, 64, 17);
        mgr.on_frame(frame.clone());
        mgr.on_frame(frame);

        assert_eq!(mgr.frame_history.len(), 1);
        assert_eq!(mgr.retained_source_bytes(), 64 * 64);
        assert_eq!(mgr.frame_identity_collisions(), 0);
    }

    #[test]
    fn conflicting_repeated_frame_identity_invalidates_retained_sources() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(8, 8, 17));
        mgr.on_frame(make_frame(8, 8, 99));

        assert_eq!(mgr.frame_identity_collisions(), 1);
        assert_eq!(mgr.retained_source_bytes(), 0);
        assert!(mgr.frame_history.is_empty());
        assert!(mgr.latest_frame_key.is_none());
    }

    #[test]
    fn test_manager_construction() {
        let mgr = default_manager();
        assert_eq!(mgr.pending_count(), 0);
        assert_eq!(mgr.in_flight_count(), 0);
        assert_eq!(mgr.ready_count(), 0);
    }

    #[test]
    fn test_on_frame_stores_buffer() {
        let mut mgr = default_manager();
        assert!(mgr.latest_frame_key.is_none());

        mgr.on_frame(make_frame(64, 64, 128));
        assert_eq!(
            mgr.latest_frame_key.as_ref().map(|key| (key.frame_id, key.timestamp_us)),
            Some((1, 1_000_000))
        );
        assert_eq!(mgr.frame_history.len(), 1);
    }

    #[test]
    fn test_on_saliency_filters_by_threshold() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));

        // Default threshold is 0.5
        let patches = vec![
            (0, 0, 0.3, [0.0, 0.0]), // Below threshold
            (1, 1, 0.7, [0.0, 0.0]), // Above threshold
            (2, 2, 0.9, [0.0, 0.0]), // Above threshold
            (3, 3, 0.1, [0.0, 0.0]), // Below threshold
        ];
        mgr.on_saliency(&patches);

        assert_eq!(
            mgr.pending_count(),
            2,
            "Only patches above 0.5 should be enqueued"
        );
    }

    #[test]
    fn test_on_saliency_without_frame_is_noop() {
        let mut mgr = default_manager();
        // No frame stored yet
        mgr.on_saliency(&[(0, 0, 0.9, [0.0, 0.0])]);
        assert_eq!(mgr.pending_count(), 0);
    }

    #[test]
    fn test_priority_ordering() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));

        let patches = vec![
            (0, 0, 0.6, [0.0, 0.0]),
            (1, 1, 0.9, [1.5, -0.3]), // highest — also has velocity
            (2, 2, 0.7, [0.0, 0.0]),
        ];
        mgr.on_saliency(&patches);

        // Pop should give highest first
        let top = mgr.pending.pop().unwrap();
        assert_eq!(top.grid_row, 1);
        assert_eq!(top.grid_col, 1);
        assert!((top.surprise - 0.9).abs() < 1e-6);
    }

    #[test]
    fn test_tick_dispatches_and_collects() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[(2, 3, 0.8, [0.5, -0.2])]);

        // First tick: dispatch
        mgr.tick(1_000_000);
        assert_eq!(mgr.pending_count(), 0);
        assert_eq!(mgr.total_dispatched, 1);

        // Wait for background thread to complete
        std::thread::sleep(std::time::Duration::from_millis(100));

        // Second tick: collect
        mgr.tick(1_100_000);
        assert!(mgr.ready_count() > 0 || mgr.in_flight_count() > 0);

        // Keep ticking until result arrives
        for i in 0..10 {
            if mgr.ready_count() > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
            mgr.tick(1_200_000 + i * 100_000);
        }

        let results = mgr.drain_results();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].grid_row, 2);
        assert_eq!(results[0].grid_col, 3);
        assert_eq!(results[0].semantic_hv.dim(), 16_384);
        // Verify velocity propagated through the full pipeline
        assert!((results[0].velocity[0] - 0.5).abs() < 1e-6);
        assert!((results[0].velocity[1] - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn test_tick_respects_max_concurrent() {
        let config = FoveationConfig {
            max_concurrent: 1,
            cooldown_ms: 0, // no cooldown for test
            ..FoveationConfig::default()
        };
        let mut mgr = FoveationManager::new(config, 8);
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[(0, 0, 0.8, [0.0, 0.0]), (1, 1, 0.9, [0.0, 0.0])]);

        // First tick: dispatch one
        mgr.tick(1_000_000);
        assert_eq!(mgr.total_dispatched, 1);

        // Second tick immediately: should NOT dispatch (1 in-flight, max=1)
        mgr.tick(1_000_001);
        assert_eq!(mgr.total_dispatched, 1);
        assert_eq!(mgr.pending_count(), 1); // Still one pending
    }

    #[test]
    fn test_tick_respects_cooldown() {
        let config = FoveationConfig {
            max_concurrent: 10,
            cooldown_ms: 100, // 100ms cooldown
            ..FoveationConfig::default()
        };
        let mut mgr = FoveationManager::new(config, 8);
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[(0, 0, 0.8, [0.0, 0.0]), (1, 1, 0.9, [0.0, 0.0])]);

        // First tick at t=1_000_000us
        mgr.tick(1_000_000);
        assert_eq!(mgr.total_dispatched, 1);

        // Second tick at t=1_050_000us (50ms later, within cooldown)
        mgr.tick(1_050_000);
        assert_eq!(
            mgr.total_dispatched, 1,
            "Should not dispatch within cooldown"
        );

        // Third tick at t=1_200_000us (200ms later, past cooldown)
        mgr.tick(1_200_000);
        assert_eq!(mgr.total_dispatched, 2, "Should dispatch after cooldown");
    }

    #[test]
    fn test_drain_results_empties() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[(2, 2, 0.9, [0.0, 0.0])]);

        mgr.tick(1_000_000);
        std::thread::sleep(std::time::Duration::from_millis(200));
        mgr.tick(2_000_000);

        let results = mgr.drain_results();
        let results2 = mgr.drain_results();

        assert!(!results.is_empty() || results2.is_empty());
        // After drain, ready_count should be 0
        assert_eq!(mgr.ready_count(), 0);
    }

    #[test]
    fn test_telemetry() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[(1, 1, 0.7, [0.0, 0.0]), (2, 2, 0.8, [0.0, 0.0])]);

        let tel = mgr.telemetry();
        assert_eq!(tel.pending_count, 2);
        assert_eq!(tel.in_flight_count, 0);
        assert_eq!(tel.ready_count, 0);
        assert_eq!(tel.total_dispatched, 0);
    }

    #[test]
    fn test_clear_pending() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));
        mgr.on_saliency(&[
            (0, 0, 0.6, [0.0, 0.0]),
            (1, 1, 0.8, [0.0, 0.0]),
            (2, 2, 0.9, [0.0, 0.0]),
        ]);

        assert_eq!(mgr.pending_count(), 3);
        mgr.clear_pending();
        assert_eq!(mgr.pending_count(), 0);
    }

    #[test]
    fn test_multiple_frames_updates_buffer() {
        let mut mgr = default_manager();

        mgr.on_frame(make_frame(64, 64, 100));
        assert_eq!(
            mgr.latest_frame_key.as_ref().map(|key| (key.frame_id, key.timestamp_us)),
            Some((1, 1_000_000))
        );

        let mut frame2 = make_frame(64, 64, 200);
        frame2.frame_id = 2;
        mgr.on_frame(frame2);
        assert_eq!(
            mgr.latest_frame_key.as_ref().map(|key| (key.frame_id, key.timestamp_us)),
            Some((2, 1_000_000))
        );
    }

    #[test]
    fn test_full_pipeline_multiple_saliency_cycles() {
        let config = FoveationConfig {
            max_concurrent: 2,
            cooldown_ms: 0,
            min_surprise_threshold: 0.3,
            ..FoveationConfig::default()
        };
        let mut mgr = FoveationManager::new(config, 8);
        mgr.on_frame(make_frame(64, 64, 128));

        // Simulate 3 saliency cycles
        for cycle in 0..3 {
            mgr.on_saliency(&[
                (cycle, 0, 0.5 + cycle as f32 * 0.1, [0.0, 0.0]),
                (cycle, 1, 0.4, [0.0, 0.0]),
            ]);
            mgr.tick(cycle as u64 * 200_000);
        }

        // Wait for all to complete
        std::thread::sleep(std::time::Duration::from_millis(300));

        // Collect everything
        for i in 0..5 {
            mgr.tick(1_000_000 + i * 200_000);
        }

        let results = mgr.drain_results();
        assert!(
            !results.is_empty(),
            "Should have at least one completed result"
        );
        for r in &results {
            assert_eq!(r.semantic_hv.dim(), 16_384);
            assert!(r.confidence >= 0.0);
        }
    }

    #[test]
    fn test_modulate_default_is_baseline() {
        let mgr = default_manager();
        // Before modulate(), effective values match config
        assert!(
            (mgr.effective_surprise_threshold() - 0.5).abs() < 1e-6,
            "Default threshold should be 0.5"
        );
        assert_eq!(mgr.effective_max_concurrent(), 2);
    }

    #[test]
    fn test_modulate_high_ne_raises_threshold() {
        let mut mgr = default_manager();
        mgr.modulate(1.5, 1.0); // high NE, neutral DA

        // Threshold should increase: 0.5 * 1.5 = 0.75
        assert!(
            (mgr.effective_surprise_threshold() - 0.75).abs() < 1e-4,
            "High NE should raise threshold, got {}",
            mgr.effective_surprise_threshold()
        );
        assert_eq!(mgr.effective_max_concurrent(), 2); // DA=1.0, unchanged
    }

    #[test]
    fn test_modulate_low_ne_lowers_threshold() {
        let mut mgr = default_manager();
        mgr.modulate(0.5, 1.0); // low NE

        // Threshold should decrease: 0.5 * 0.5 = 0.25
        assert!(
            (mgr.effective_surprise_threshold() - 0.25).abs() < 1e-4,
            "Low NE should lower threshold, got {}",
            mgr.effective_surprise_threshold()
        );
    }

    #[test]
    fn test_modulate_high_da_increases_budget() {
        let mut mgr = default_manager();
        mgr.modulate(1.0, 2.0); // neutral NE, high DA

        // Budget: 2 * 2.0 = 4
        assert_eq!(
            mgr.effective_max_concurrent(),
            4,
            "High DA should increase budget"
        );
    }

    #[test]
    fn test_modulate_low_da_decreases_budget() {
        let mut mgr = default_manager();
        mgr.modulate(1.0, 0.3); // neutral NE, low DA

        // Budget: round(2 * 0.3) = round(0.6) = 1 (min 1)
        assert_eq!(
            mgr.effective_max_concurrent(),
            1,
            "Low DA should decrease budget to min 1"
        );
    }

    #[test]
    fn test_modulate_clamps_input() {
        let mut mgr = default_manager();
        mgr.modulate(5.0, -1.0); // out of range

        // NE clamped to 2.0: threshold = 0.5 * 2.0 = 1.0
        assert!(
            (mgr.effective_surprise_threshold() - 1.0).abs() < 1e-4,
            "NE should clamp to 2.0"
        );
        // DA clamped to 0.0: budget = max(round(0), 1) = 1
        assert_eq!(mgr.effective_max_concurrent(), 1, "DA should clamp to 0.0");
    }

    #[test]
    fn test_modulate_affects_saliency_filtering() {
        let mut mgr = default_manager();
        mgr.on_frame(make_frame(64, 64, 128));

        // With high NE, raise threshold to 1.0 → no patches qualify
        mgr.modulate(2.0, 1.0); // threshold = 0.5 * 2.0 = 1.0
        mgr.on_saliency(&[(0, 0, 0.9, [0.0, 0.0])]); // 0.9 < 1.0 threshold
        assert_eq!(
            mgr.pending_count(),
            0,
            "High NE should filter out 0.9 surprise"
        );

        // With low NE, lower threshold to 0.1 → all patches qualify
        mgr.modulate(0.2, 1.0); // threshold = 0.5 * 0.2 = 0.1
        mgr.on_saliency(&[(0, 0, 0.3, [0.0, 0.0])]);
        assert_eq!(mgr.pending_count(), 1, "Low NE should accept 0.3 surprise");
    }
}
