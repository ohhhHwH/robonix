// SPDX-License-Identifier: MulanPSL-2.0
//! Task-level (goal) verification bypass on the Liaison side.
//!
//! Copies the minimal evidence out of the existing reply stream — the original
//! question, the actual final answer and the task's ordered plan ids — and,
//! once the task has closed with every dispatched plan finished, writes a
//! `requests` record to the shared handoff directory. The verification itself
//! runs in a separate process; Liaison only observes and records.

use crate::pb::pilot::{PilotEvent, TaskStateEvent, TaskSummary};
use robonix_scribe::warn;
use robonix_task_verification::handoff;
use robonix_task_verification::schema::{RequestRecord, SCHEMA_VERSION};
use std::collections::HashSet;

// `lib/system/pilot/msg/PilotEvent.msg` event_kind.
const EVT_BATCH_RESULT: u32 = 2;
const EVT_FINAL_TEXT: u32 = 4;
const EVT_TASK_STATE: u32 = 6;

/// Observes one Liaison→Pilot reply stream and records the evidence for a
/// single task execution.
///
/// `execution_id` uniquely keys one execution (one accepted submit); `session_id`
/// and `question` are the entry task's conversation thread and original text.
pub struct TaskObserver {
    execution_id: String,
    session_id: String,
    question: String,
    final_text: Option<String>,
    completed_plans: HashSet<String>,
    /// Tasks observed with status `in_progress` in this stream, so a record is
    /// emitted only for a task that actually opened and then closed here — not
    /// for a task already `done` in an earlier turn.
    opened: HashSet<String>,
    tasks: Option<TaskStateEvent>,
    emitted: bool,
}

impl TaskObserver {
    /// Begin observing one execution.
    pub fn new(execution_id: String, session_id: String, question: String) -> Self {
        Self {
            execution_id,
            session_id,
            question,
            final_text: None,
            completed_plans: HashSet::new(),
            opened: HashSet::new(),
            tasks: None,
            emitted: false,
        }
    }

    /// Observe one reply event.
    ///
    /// Returns the request record to write once the task has closed with every
    /// dispatched plan finished, and never a second record after the first.
    pub fn accept(&mut self, event: &PilotEvent) -> Option<RequestRecord> {
        if self.emitted {
            return None;
        }
        match event.event_kind {
            EVT_BATCH_RESULT => {
                if let Some(batch) = &event.batch_result {
                    self.completed_plans.insert(batch.plan_id.clone());
                }
            }
            EVT_TASK_STATE => {
                if let Some(state) = &event.task_state {
                    for task in &state.tasks {
                        if task.status == "in_progress" {
                            self.opened.insert(task.task_id.clone());
                        }
                    }
                    self.tasks = Some(state.clone());
                }
            }
            EVT_FINAL_TEXT if !event.final_text.trim().is_empty() => {
                self.final_text = Some(event.final_text.clone());
            }
            _ => {}
        }
        self.record_if_finished()
    }

    /// Re-check for a pending close at stream end, in case the final answer and
    /// the closing task state arrived in an order the per-event check missed.
    pub fn finish(&mut self) -> Option<RequestRecord> {
        self.record_if_finished()
    }

    fn record_if_finished(&mut self) -> Option<RequestRecord> {
        let final_text = self.final_text.clone()?;
        let tasks = self.tasks.as_ref()?;
        let target = self.target_task(tasks)?;
        self.emitted = true;
        Some(RequestRecord {
            schema_version: SCHEMA_VERSION,
            boot_id: handoff::boot_id().unwrap_or_default(),
            session_id: self.session_id.clone(),
            execution_id: self.execution_id.clone(),
            task_id: target.task_id.clone(),
            plan_ids: target.plan_ids.clone(),
            question: self.question.clone(),
            final_text,
            camera_provider_id: String::new(),
            clock_domain: String::new(),
            finished_at_ms: handoff::now_epoch_ms(),
            frame_deadline_ms: 0,
        })
    }

    /// The single task this execution closes, or `None` when attribution is
    /// ambiguous.
    ///
    /// A candidate must have opened (`in_progress`) in this stream, now be
    /// `done`/`failed`, and have every dispatched plan reach a terminal state.
    /// Exactly one candidate is required so the final answer's owner is
    /// unambiguous; zero or several means "skip and record nothing".
    fn target_task<'a>(&self, state: &'a TaskStateEvent) -> Option<&'a TaskSummary> {
        let mut candidates = state.tasks.iter().filter(|task| {
            self.opened.contains(&task.task_id)
                && matches!(task.status.as_str(), "done" | "failed")
                && !task.plan_ids.is_empty()
                && task
                    .plan_ids
                    .iter()
                    .all(|id| self.completed_plans.contains(id))
        });
        let first = candidates.next()?;
        // A second candidate makes the final answer's attribution ambiguous.
        candidates.next().is_none().then_some(first)
    }
}

/// Observe one event and write the request record once the task closes.
pub fn submit(observer: &mut TaskObserver, event: &PilotEvent) {
    if let Some(record) = observer.accept(event) {
        write_record(&record);
    }
}

/// Flush a pending close at stream end.
pub fn flush(observer: &mut TaskObserver) {
    if let Some(record) = observer.finish() {
        write_record(&record);
    }
}

/// Best-effort write; a missing or unwritable handoff root skips silently.
fn write_record(record: &RequestRecord) {
    let Some(root) = handoff::handoff_root() else {
        return;
    };
    if let Err(error) = handoff::write_request(&root, record) {
        warn!(
            "[liaison/verification] execution_id={} handoff write failed: {error:#}",
            record.execution_id
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::pilot::{BatchResult, TaskSummary};

    fn event(kind: u32) -> PilotEvent {
        PilotEvent {
            event_kind: kind,
            session_id: "sess-1".into(),
            text_chunk: String::new(),
            plan: None,
            batch_result: None,
            status: None,
            final_text: String::new(),
            node_state: None,
            task_state: None,
        }
    }

    fn summary(task_id: &str, status: &str, plan_ids: &[&str]) -> TaskSummary {
        TaskSummary {
            task_id: task_id.into(),
            goal: "g".into(),
            success_criterion: String::new(),
            status: status.into(),
            status_reason: String::new(),
            message_ids: vec![],
            plan_ids: plan_ids.iter().map(|id| id.to_string()).collect(),
        }
    }

    fn snapshot(tasks: Vec<TaskSummary>) -> PilotEvent {
        let last = tasks
            .last()
            .cloned()
            .unwrap_or_else(|| summary("T1", "in_progress", &[]));
        PilotEvent {
            event_kind: EVT_TASK_STATE,
            task_state: Some(crate::pb::pilot::TaskStateEvent {
                goal: "g".into(),
                success_criterion: String::new(),
                status: last.status.clone(),
                task_id: last.task_id.clone(),
                tasks,
            }),
            ..event(EVT_TASK_STATE)
        }
    }

    fn task_state(status: &str, plan_ids: Vec<&str>) -> PilotEvent {
        snapshot(vec![summary("T1", status, &plan_ids)])
    }

    fn batch(plan_id: &str) -> PilotEvent {
        PilotEvent {
            event_kind: EVT_BATCH_RESULT,
            batch_result: Some(BatchResult {
                plan_id: plan_id.into(),
                session_id: "sess-1".into(),
                round: 0,
                results: vec![],
                any_failed: false,
            }),
            ..event(EVT_BATCH_RESULT)
        }
    }

    fn final_text(text: &str) -> PilotEvent {
        PilotEvent {
            event_kind: EVT_FINAL_TEXT,
            final_text: text.into(),
            ..event(EVT_FINAL_TEXT)
        }
    }

    fn observer() -> TaskObserver {
        TaskObserver::new("exec-1".into(), "sess-1".into(), "bring the red cup".into())
    }

    #[test]
    fn records_after_open_then_close_and_all_plans() {
        let mut obs = observer();
        obs.accept(&task_state("in_progress", vec!["p1"]));
        obs.accept(&batch("p1"));
        obs.accept(&task_state("done", vec!["p1"]));
        let record = obs
            .accept(&final_text("the red cup is on the tray"))
            .unwrap();
        assert_eq!(record.execution_id, "exec-1");
        assert_eq!(record.task_id, "T1");
        assert_eq!(record.plan_ids, vec!["p1"]);
        assert_eq!(record.question, "bring the red cup");
        assert_eq!(record.final_text, "the red cup is on the tray");
        // Idempotent after the first emission.
        assert!(obs.accept(&final_text("again")).is_none());
    }

    #[test]
    fn still_open_task_does_not_emit() {
        let mut obs = observer();
        obs.accept(&task_state("in_progress", vec!["p1"]));
        obs.accept(&batch("p1"));
        obs.accept(&final_text("done"));
        assert!(obs.finish().is_none());
    }

    #[test]
    fn closed_task_with_missing_plan_does_not_emit() {
        let mut obs = observer();
        obs.accept(&task_state("in_progress", vec!["p1"]));
        obs.accept(&task_state("done", vec!["p1"]));
        obs.accept(&final_text("done"));
        assert!(obs.finish().is_none());
    }

    #[test]
    fn requires_open_to_close_transition() {
        // A task already `done` in the terminal snapshot, without ever having
        // opened in this stream, is not this execution's task.
        let mut obs = observer();
        obs.accept(&batch("p1"));
        obs.accept(&task_state("done", vec!["p1"]));
        obs.accept(&final_text("the red cup is on the tray"));
        assert!(obs.finish().is_none());
    }

    #[test]
    fn skips_empty_plan_tasks() {
        let mut obs = observer();
        obs.accept(&task_state("in_progress", vec![]));
        obs.accept(&task_state("done", vec![]));
        obs.accept(&final_text("answered"));
        assert!(obs.finish().is_none());
    }

    #[test]
    fn ambiguous_attribution_is_skipped() {
        // Two tasks both open→done with completed plans: the final answer's
        // owner is ambiguous, so nothing is recorded.
        let mut obs = observer();
        obs.accept(&batch("p-old"));
        obs.accept(&batch("p-new"));
        obs.accept(&snapshot(vec![
            summary("T1", "in_progress", &["p-old"]),
            summary("T2", "in_progress", &["p-new"]),
        ]));
        obs.accept(&snapshot(vec![
            summary("T1", "done", &["p-old"]),
            summary("T2", "done", &["p-new"]),
        ]));
        obs.accept(&final_text("the new answer"));
        assert!(obs.finish().is_none());
    }

    #[test]
    fn emits_only_the_single_transitioning_task() {
        // T1 was already done in an earlier turn (not opened here); only T2
        // opened and closed in this stream, so it is the unambiguous target.
        let mut obs = observer();
        obs.accept(&batch("p-old"));
        obs.accept(&batch("p-new"));
        obs.accept(&snapshot(vec![
            summary("T1", "done", &["p-old"]),
            summary("T2", "in_progress", &["p-new"]),
        ]));
        obs.accept(&snapshot(vec![
            summary("T1", "done", &["p-old"]),
            summary("T2", "done", &["p-new"]),
        ]));
        let record = obs.accept(&final_text("the new answer")).unwrap();
        assert_eq!(record.task_id, "T2");
        assert_eq!(record.plan_ids, vec!["p-new"]);
    }
}
