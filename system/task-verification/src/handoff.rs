// SPDX-License-Identifier: MulanPSL-2.0
//! Shared handoff directory layout and atomic JSON writers.
//!
//! All three record kinds live under
//! `<manifest-dir>/rbnx-boot/task-verification/<RBNX_BOOT_ID>/`, split into
//! `requests/`, `plans/` and `results/`. Writers stage a unique temporary file
//! in the target directory, `fsync` it and `rename` it into place so a reader
//! only ever sees a complete record.

use crate::schema::{PlanRecord, RequestRecord, ResultRecord};
use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Directory name holding per-boot handoff state, under `<manifest-dir>/rbnx-boot`.
const HANDOFF_DIR: &str = "task-verification";

/// Monotonic suffix that keeps same-directory temp file names unique within a
/// process; the process id (in [`unique_tmp_name`]) separates concurrent writers.
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// The deployment run id shared by every process under one `rbnx boot`.
///
/// Returns `None` when the process is not running under `rbnx boot` (the
/// `RBNX_BOOT_ID` environment variable is unset or empty).
pub fn boot_id() -> Option<String> {
    std::env::var("RBNX_BOOT_ID")
        .ok()
        .filter(|value| !value.trim().is_empty())
}

/// Whether the task-level verification handoff is enabled by the deployment.
///
/// Defaults to **off**. `rbnx boot` sets `ROBONIX_TASK_VERIFICATION_ENABLED`
/// when the deployment enables task verification — the same switch that gates
/// the Phase-2 verification service. Without it, no handoff directory is
/// created and no question / final answer / plan record is written.
pub fn enabled() -> bool {
    std::env::var("ROBONIX_TASK_VERIFICATION_ENABLED")
        .map(|value| matches!(value.as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Resolve the per-boot handoff root from the environment.
///
/// Returns `None` unless task verification is [`enabled`], `RBNX_INVOCATION_CWD`
/// (the deployment manifest directory) and [`boot_id`] all resolve — that is,
/// the process is running under `rbnx boot` with the feature switched on.
/// Callers treat `None` as "verification handoff disabled" and skip writing
/// without error.
pub fn handoff_root() -> Option<PathBuf> {
    if !enabled() {
        return None;
    }
    let manifest = std::env::var_os("RBNX_INVOCATION_CWD")?;
    let boot = std::env::var_os("RBNX_BOOT_ID")?;
    if boot.is_empty() {
        return None;
    }
    Some(handoff_root_at(Path::new(&manifest), &boot))
}

/// Build the handoff root for an explicit manifest directory and boot id.
///
/// `<manifest-dir>/rbnx-boot/task-verification/<RBNX_BOOT_ID>` — the on-disk
/// contract every writer and reader shares.
fn handoff_root_at(manifest: &Path, boot: impl AsRef<Path>) -> PathBuf {
    manifest.join("rbnx-boot").join(HANDOFF_DIR).join(boot)
}

/// Derive the stable, filesystem-safe key for one plan record.
///
/// The key binds a plan to the deployment run, session and plan id it belongs
/// to, so the verification process can recover each ordered plan's terminal
/// state from the request's `plan_ids` without another RPC.
pub fn plan_key(boot_id: &str, session_id: &str, plan_id: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(boot_id.as_bytes());
    hash.update([0u8]);
    hash.update(session_id.as_bytes());
    hash.update([0u8]);
    hash.update(plan_id.as_bytes());
    to_hex(&hash.finalize())
}

/// Write a request record to `requests/<execution_id>.json` under `root`.
pub fn write_request(root: &Path, record: &RequestRecord) -> io::Result<PathBuf> {
    let path = root
        .join("requests")
        .join(format!("{}.json", record.execution_id));
    write_json(&path, record)?;
    Ok(path)
}

/// Write a plan record to `plans/<plan_key>.json` under `root`.
///
/// The file name is [`plan_key`] over the record's own `boot_id`, `session_id`
/// and `plan_id`, so the same function produces the same name regardless of
/// which process calls it.
pub fn write_plan(root: &Path, record: &PlanRecord) -> io::Result<PathBuf> {
    let key = plan_key(&record.boot_id, &record.session_id, &record.plan_id);
    let path = root.join("plans").join(format!("{key}.json"));
    write_json(&path, record)?;
    Ok(path)
}

/// Write a result record to `results/<execution_id>.json` under `root`.
pub fn write_result(root: &Path, record: &ResultRecord) -> io::Result<PathBuf> {
    let path = root
        .join("results")
        .join(format!("{}.json", record.execution_id));
    write_json(&path, record)?;
    Ok(path)
}

/// Serialize `value` and atomically replace `path` with it.
///
/// Creates the parent directory, stages a unique temporary file beside `path`,
/// flushes and `fsync`s it, then renames it into place. On failure the staged
/// file is removed and `path` is left untouched.
fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    atomic_write(path, &bytes)
}

/// Atomically replace `path` with `bytes`, never exposing a partial file.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other(format!("no parent directory for {}", path.display())))?;
    std::fs::create_dir_all(parent)?;
    let base = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("record");
    let tmp = parent.join(unique_tmp_name(base));
    let staged = (|| -> io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    match staged {
        Ok(()) => std::fs::rename(&tmp, path),
        Err(error) => {
            let _ = std::fs::remove_file(&tmp);
            Err(error)
        }
    }
}

/// A unique same-directory temp name for `base`.
fn unique_tmp_name(base: &str) -> String {
    let serial = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".{base}.{}.{serial}.tmp", std::process::id())
}

/// Current Unix epoch time in milliseconds (best-effort; `0` on clock error).
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Lowercase hex of `bytes`.
fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{GoalStatus, SCHEMA_VERSION};

    fn request(execution_id: &str) -> RequestRecord {
        RequestRecord {
            schema_version: SCHEMA_VERSION,
            boot_id: "boot-1".into(),
            session_id: "sess-1".into(),
            execution_id: execution_id.into(),
            task_id: "T1".into(),
            plan_ids: vec!["p1".into(), "p2".into()],
            question: "bring the red cup".into(),
            final_text: "the red cup is on the tray".into(),
            camera_provider_id: String::new(),
            clock_domain: String::new(),
            finished_at_ms: 123,
            frame_deadline_ms: 0,
        }
    }

    fn plan(plan_id: &str) -> PlanRecord {
        PlanRecord {
            schema_version: SCHEMA_VERSION,
            boot_id: "boot-1".into(),
            session_id: "sess-1".into(),
            plan_id: plan_id.into(),
            plan_complete: true,
            any_failed: false,
            motion_finished: None,
            completed_at_ms: 456,
        }
    }

    #[test]
    fn plan_key_is_deterministic_and_order_sensitive() {
        let a = plan_key("boot", "sess", "plan-1");
        let b = plan_key("boot", "sess", "plan-1");
        assert_eq!(a, b);
        assert_ne!(a, plan_key("boot", "sess", "plan-2"));
        assert_ne!(a, plan_key("boot", "other", "plan-1"));
        assert_ne!(a, plan_key("other", "sess", "plan-1"));
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn request_and_plan_round_trip_and_land_at_expected_paths() {
        let root = std::env::temp_dir().join(format!("tv-{}", std::process::id()));
        let record = request("exec-1");
        let request_path = write_request(&root, &record).unwrap();
        assert_eq!(request_path, root.join("requests").join("exec-1.json"));
        let plan_record = plan("p1");
        let plan_path = write_plan(&root, &plan_record).unwrap();
        assert_eq!(
            plan_path,
            root.join("plans")
                .join(format!("{}.json", plan_key("boot-1", "sess-1", "p1")))
        );
        let read: RequestRecord =
            serde_json::from_slice(&std::fs::read(&request_path).unwrap()).unwrap();
        assert_eq!(read.execution_id, "exec-1");
        assert_eq!(read.plan_ids, vec!["p1", "p2"]);
        let read_plan: PlanRecord =
            serde_json::from_slice(&std::fs::read(&plan_path).unwrap()).unwrap();
        assert_eq!(read_plan.plan_id, "p1");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn goal_status_serializes_to_snake_case() {
        assert_eq!(
            serde_json::to_value(GoalStatus::Failed).unwrap(),
            serde_json::json!("failed")
        );
        assert_eq!(
            serde_json::to_value(GoalStatus::Achieved).unwrap(),
            serde_json::json!("achieved")
        );
        assert_eq!(
            serde_json::to_value(GoalStatus::Unknown).unwrap(),
            serde_json::json!("unknown")
        );
    }

    #[test]
    fn handoff_root_at_builds_the_shared_layout() {
        let root = handoff_root_at(Path::new("/srv/robot"), "boot-9");
        assert_eq!(
            root,
            Path::new("/srv/robot")
                .join("rbnx-boot")
                .join(HANDOFF_DIR)
                .join("boot-9")
        );
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp() {
        let dir = std::env::temp_dir().join(format!("tv-atomic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("record.json");
        atomic_write(&path, b"first").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        atomic_write(&path, b"second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let leftovers = std::fs::read_dir(&dir)
            .unwrap()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains(".tmp")
            })
            .count();
        assert_eq!(leftovers, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
