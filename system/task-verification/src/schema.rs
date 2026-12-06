// SPDX-License-Identifier: MulanPSL-2.0
//! Wire schema for the task-level (goal) verification handoff files.
//!
//! Three UTF-8 JSON record kinds share the `schema_version`, `boot_id` and
//! `session_id` fields and the handoff directory described in [`crate::handoff`].
//! Liaison writes `requests`, the Executor writes `plans`, and the standalone
//! verification process writes `results`.

use serde::{Deserialize, Serialize};

/// Version of every handoff record. Bump only together with the readers and
/// writers on both sides of the handoff; readers reject unknown versions.
pub const SCHEMA_VERSION: u32 = 1;

/// Goal verdict a task-level verification can reach.
///
/// * [`GoalStatus::Achieved`] — every required deliverable has sufficient
///   evidence; opens the memory write gate when the plan set is complete.
/// * [`GoalStatus::Failed`] — a required deliverable is known unmet; carries a
///   non-empty `failure_summary` in the same response.
/// * [`GoalStatus::Unknown`] — evidence is insufficient, or the verification
///   link itself errored (missing frame, timeout, parse failure); the write
///   gate stays closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    Achieved,
    Failed,
    Unknown,
}

/// Evidence Liaison submits at task close, keyed by one `execution_id`.
///
/// Written by Liaison to `requests/<execution_id>.json`. It carries the three
/// inputs the verification process needs to reach a verdict — the user
/// question, the actual final answer, and where/when to look for a last frame —
/// plus the identity and dispatch order that tie the execution to its plans.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRecord {
    /// Shared schema version, always [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// `RBNX_BOOT_ID` of the deployment run that produced this execution.
    pub boot_id: String,
    /// Conversation thread this execution belongs to (Pilot `session_id`).
    pub session_id: String,
    /// Unique key for one task execution; equal to the record's file name.
    pub execution_id: String,
    /// Logical task this execution closes (`TaskSummary.task_id`, e.g. `T1`).
    pub task_id: String,
    /// Ordered plan ids dispatched for this task (`TaskSummary.plan_ids`).
    pub plan_ids: Vec<String>,
    /// The user's original question, frozen from the entry `Task.text`.
    pub question: String,
    /// The actual final answer, from the reply stream's `FinalText`.
    pub final_text: String,
    /// RGB camera `provider_id` to take the last frame from; filled by the
    /// verification stage, empty in the first handoff stage.
    pub camera_provider_id: String,
    /// Verifiable clock domain for the last frame; filled by the verification
    /// stage, empty in the first handoff stage.
    pub clock_domain: String,
    /// Task close time in Unix epoch milliseconds.
    pub finished_at_ms: u64,
    /// Absolute deadline (epoch ms) after which the last-frame capture gives
    /// up; computed by the verification stage, `0` in the first stage.
    pub frame_deadline_ms: u64,
}

/// Terminal state the Executor reports for one completed plan.
///
/// Written by the Executor to `plans/<plan_key>.json` at the plan's
/// `PlanComplete` branch. `plan_key` is derived from the deployment, session
/// and plan id (see [`crate::handoff::plan_key`]), so the verification process
/// can recover each ordered plan's terminal state without another RPC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRecord {
    /// Shared schema version, always [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// `RBNX_BOOT_ID` of the deployment run that produced this plan.
    pub boot_id: String,
    /// Conversation thread this plan belongs to (`Plan.session_id`).
    pub session_id: String,
    /// The plan's id (`Plan.plan_id`); matches an entry in the request's
    /// `plan_ids`.
    pub plan_id: String,
    /// Whether the plan reached a terminal state (finished, failed, canceled,
    /// or errored), so it needs no further execution.
    pub plan_complete: bool,
    /// Execution-failure marker: the plan failed or was canceled.
    pub any_failed: bool,
    /// Whether the plan's physical motion has finished.
    ///
    /// `None` — the current state: the Executor does not observe physical stop,
    /// so the verification stage falls back to the plan-tree-complete /
    /// final-answer boundary. `Some(true)` is reserved for a future
    /// control-side stop confirmation.
    pub motion_finished: Option<bool>,
    /// Plan completion time in Unix epoch milliseconds.
    pub completed_at_ms: u64,
}

/// Verdict the standalone verification process records for one execution.
///
/// Written by the verification process to `results/<execution_id>.json`. It is
/// the parsed output of the single VLM call plus the provenance needed to apply
/// it to the right execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultRecord {
    /// Shared schema version, always [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// `RBNX_BOOT_ID` of the deployment run that produced this execution.
    pub boot_id: String,
    /// Conversation thread this execution belongs to.
    pub session_id: String,
    /// Unique key for one task execution; matches the request file name.
    pub execution_id: String,
    /// Logical task this verdict applies to.
    pub task_id: String,
    /// Ordered plan ids the verdict covers.
    pub plan_ids: Vec<String>,
    /// The parsed goal verdict.
    pub goal_status: GoalStatus,
    /// Whether the last frame influenced the verdict (diagnostic; false for
    /// pure-history questions the frame cannot answer).
    pub used_image: bool,
    /// Short evidence the verdict is based on.
    pub detail: String,
    /// Failure summary; non-empty iff `goal_status` is `Failed`.
    pub failure_summary: String,
    /// Whether the model was called (false when an input was missing and the
    /// verdict was recorded `unknown` without inference).
    pub model_called: bool,
    /// Provenance of the frame used (e.g. camera id + capture timestamp), or
    /// empty when no frame was used.
    pub frame_source: String,
}
