// SPDX-License-Identifier: MulanPSL-2.0
// Pilot passes task records to Memory and uses its verified plans and object notes.

use crate::pb::contracts::robonix_system_executor_execute_client::RobonixSystemExecutorExecuteClient;
use crate::pb::executor::rtdl_event::RtdlEventEnum;
use crate::pb::pilot::rtdl_node_state::RtdlNodeStateEnum;
use crate::pb::pilot::{CapabilityCall, CapabilityCallResult, Plan, RtdlNode};
use crate::planner::{ExecutorConn, RTDL_IF, RTDL_REPEAT, RTDL_WHILE};
use robonix_atlas::client::AtlasClient;
use robonix_scribe::{debug, warn};
use tonic::Request;
use uuid::Uuid;

const RTDL_SEQUENCE: u32 = 0;
const RTDL_PARALLEL: u32 = 1;
const RTDL_DO: u32 = 2;

fn single_call_plan(
    plan_id: String,
    session_id: String,
    round: u32,
    call: CapabilityCall,
    label: &str,
) -> Plan {
    Plan {
        plan_id,
        session_id,
        round,
        nodes: vec![
            RtdlNode {
                node_kind: RTDL_SEQUENCE,
                children: vec![1],
                call: None,
                op_id: format!("{label}_sequence"),
                description: format!("{label} dispatch wrapper"),
                condition_json: "".to_string(),
                bind: "".to_string(),
                repeat_count: 0,
                max_iterations: 0,
            },
            RtdlNode {
                node_kind: RTDL_DO,
                children: Vec::new(),
                call: Some(call),
                op_id: format!("{label}_call"),
                description: format!("{label} dispatch"),
                condition_json: "".to_string(),
                bind: "".to_string(),
                repeat_count: 0,
                max_iterations: 0,
            },
        ],
        root_index: 0,
    }
}

/// Reconstruct a `Plan` proto from the JSON produced by
/// `planner::plan_to_json` (the saved `rtdl_plan`), assigning a fresh
/// `plan_id` / `session_id` for the replay dispatch. Best-effort: any parse or
/// shape mismatch returns `None` so replay falls back to normal planning.
fn json_to_plan(json: &str, plan_id: String, session_id: String) -> Option<Plan> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    let root_index = u32::try_from(v.get("root_index")?.as_u64()?).ok()?;
    let mut nodes = Vec::new();
    for node in v.get("nodes")?.as_array()? {
        let node_kind = match node.get("node_kind")?.as_str()? {
            "sequence" => RTDL_SEQUENCE,
            "parallel" => RTDL_PARALLEL,
            "do" => RTDL_DO,
            "if" => RTDL_IF,
            "repeat" => RTDL_REPEAT,
            "while" => RTDL_WHILE,
            _ => return None,
        };
        let children = match node.get("children") {
            Some(value) => value
                .as_array()?
                .iter()
                .map(|index| u32::try_from(index.as_u64()?).ok())
                .collect::<Option<Vec<_>>>()?,
            None => Vec::new(),
        };
        let call = match node.get("call") {
            Some(serde_json::Value::Object(c)) => {
                let args_json = c
                    .get("args")
                    .map(|args| serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string()))
                    .unwrap_or_else(|| "{}".to_string());
                Some(CapabilityCall {
                    call_id: c
                        .get("call_id")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    provider_id: c
                        .get("provider_id")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    contract_id: c
                        .get("contract_id")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string(),
                    args_json,
                })
            }
            _ => None,
        };
        nodes.push(RtdlNode {
            node_kind,
            children,
            call,
            op_id: node
                .get("op_id")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            description: node
                .get("description")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            condition_json: node["condition_json"].as_str().unwrap_or_default().into(),
            bind: node["bind"].as_str().unwrap_or_default().into(),
            repeat_count: node["repeat_count"]
                .as_u64()
                .unwrap_or_default()
                .try_into()
                .ok()?,
            max_iterations: node["max_iterations"]
                .as_u64()
                .unwrap_or_default()
                .try_into()
                .ok()?,
        });
    }
    if nodes.get(root_index as usize).is_none()
        || nodes.iter().any(|node| {
            node.children
                .iter()
                .any(|&child| child as usize >= nodes.len())
        })
    {
        return None;
    }
    Some(Plan {
        plan_id,
        session_id,
        round: v["round"].as_u64().unwrap_or_default().try_into().ok()?,
        nodes,
        root_index,
    })
}

/// Memory-service MCP tools (`ptdl_retrieve`, `ptdl_remember`, …) return their
/// JSON payload inside a `{"data": "…"}` envelope — the wire form of the
/// `std_msgs_mcp.String` they hand back to the executor. Unwrap that envelope
/// (recursively, in case a response is double-wrapped) so callers can read the
/// real keys (`plans`, `ok`, …) directly. A payload with no `data` key is
/// returned as-is, so this also works for the older direct-JSON responses.
fn unwrap_mcp_data(output: &str) -> Option<serde_json::Value> {
    let mut v: serde_json::Value = serde_json::from_str(output).ok()?;
    while let Some(data) = v.get("data").and_then(|d| d.as_str()) {
        match serde_json::from_str::<serde_json::Value>(data) {
            Ok(inner) => v = inner,
            Err(_) => break,
        }
    }
    Some(v)
}

// ── PTDL prefetch ──────────────────────────────────────────────────────────

/// Search `ptdl_store.json` for plans similar to *query*.  Returns formatted
/// text suitable for injection into the system prompt, or `None` when the
/// store is empty, the provider is absent, or an error occurs.
///
pub async fn prefetch(
    query: &str,
    executor: &mut ExecutorConn,
    target: Option<(String, String)>,
) -> Option<String> {
    let parsed = call_memory(
        executor.graph.clone(),
        target?,
        serde_json::json!({
            "query": query, "top_k": 5, "replay_only": true
        }),
    )
    .await
    .ok()?;
    let plans = parsed.get("plans")?.as_array()?;
    let plans: Vec<_> = plans
        .iter()
        .filter(|plan| plan["execution_id"].is_string() && plan["goal_status"] == "achieved")
        .collect();
    if plans.is_empty() {
        return None;
    }
    // Format plans for VLM consumption
    let mut out = String::from("## Similar successful plans\n\n");
    for (i, p) in plans.iter().enumerate() {
        let q = p.get("query").and_then(|v| v.as_str()).unwrap_or("?");
        let d = p.get("description").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str(&format!("**Plan {}:** {}\n", i + 1, q));
        if !d.is_empty() {
            out.push_str(&format!("  description: {}\n", d));
        }
        // Tree shape: one root record → several sub-plans, each
        // carrying its own steps. Fall back to a flat `steps` array
        // for legacy records.
        if let Some(subs) = p.get("plans").and_then(|v| v.as_array()) {
            for sub in subs {
                let sd = sub
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !sd.is_empty() {
                    out.push_str(&format!("  - {}\n", sd));
                }
                if let Some(steps) = sub.get("steps").and_then(|v| v.as_array()) {
                    for s in steps.iter().filter_map(|s| s.as_str()) {
                        out.push_str(&format!("      {}\n", s));
                    }
                }
            }
        } else if let Some(steps) = p.get("steps").and_then(|v| v.as_array()) {
            for s in steps.iter().filter_map(|s| s.as_str()) {
                out.push_str(&format!("    {}\n", s));
            }
        }
        out.push('\n');
    }
    debug!("[pilot] memory prefetch: {} plans", plans.len());
    Some(out)
}

#[derive(Debug)]
pub(crate) struct ReplayPlan {
    pub(crate) plan: Plan,
    pub(crate) saved_plan_id: String,
    pub(crate) expected_success: bool,
}

#[derive(Debug)]
struct SavedPlanAst {
    json: String,
    saved_plan_id: String,
    expected_success: bool,
    stored_index: usize,
}

/// Collect every stored RTDL tree and restore dispatch order from its original
/// numeric plan id. Trees are written when they finish, so JSON insertion order
/// is completion order and is incorrect whenever several trees overlapped.
fn collect_saved_plans(top: &serde_json::Value) -> Vec<SavedPlanAst> {
    let mut plans: Vec<SavedPlanAst> = top
        .get("plans")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(stored_index, sub)| {
            let json = sub.get("rtdl_plan")?.as_str()?.trim();
            if json.is_empty() {
                return None;
            }
            Some(SavedPlanAst {
                json: json.to_string(),
                saved_plan_id: sub
                    .get("plan_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("legacy")
                    .to_string(),
                // Unknown/legacy statuses fail closed: only an explicitly
                // failed or canceled historical tree may fail again without
                // stopping later dependent work.
                expected_success: !matches!(
                    sub.get("status").and_then(|v| v.as_str()),
                    Some("failed" | "canceled")
                ),
                stored_index,
            })
        })
        .collect();
    if top.get("execution_id").is_some() {
        return plans;
    }
    plans.sort_by(|left, right| {
        match (
            left.saved_plan_id.parse::<u64>(),
            right.saved_plan_id.parse::<u64>(),
        ) {
            (Ok(left_id), Ok(right_id)) => left_id.cmp(&right_id),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => left.stored_index.cmp(&right.stored_index),
        }
    });
    plans
}

/// Attempt a direct replay of previously-saved plans for an *identical*
/// question. Every child carrying an RTDL tree is reconstructed in original
/// dispatch order, including failed/canceled children whose side effects or
/// outputs were prerequisites for later recovery rounds. The caller compares
/// each new outcome with the historical status so an expected historical
/// failure can replay through, while a newly-failed successful tree still
/// stops dependent work.
///
/// Returns an empty vec when the store is empty, the question is new, no child
/// carries an RTDL tree, or replay is disabled; normal planning then resumes.
///
/// Gated by `ROBONIX_MEMORY_REPLAY_ENABLED` (default **on**); set to `0` to
/// force re-planning even when an exact match exists.
pub async fn try_replay(
    query: &str,
    executor: &mut ExecutorConn,
    target: Option<(String, String)>,
) -> Vec<ReplayPlan> {
    if std::env::var("ROBONIX_MEMORY_REPLAY_ENABLED")
        .map(|v| v == "0")
        .unwrap_or(false)
    {
        return Vec::new();
    }
    let Some(target) = target else {
        return Vec::new();
    };
    let Ok(response) = call_memory(
        executor.graph.clone(),
        target,
        serde_json::json!({
            "query": query, "top_k": 1, "replay_only": true
        }),
    )
    .await
    else {
        return Vec::new();
    };
    let top = &response["plans"][0];
    if !top["execution_id"].is_string()
        || top["goal_status"] != "achieved"
        || top["query"].as_str().map(str::trim) != Some(query.trim())
    {
        return Vec::new();
    }

    let saved = collect_saved_plans(top);
    // Omitting even one child changes the sequence that produced the verified result.
    if saved.is_empty()
        || top["plans"]
            .as_array()
            .is_none_or(|plans| plans.len() != saved.len())
    {
        return Vec::new();
    }
    saved
        .into_iter()
        .map(|tree| {
            Some(ReplayPlan {
                plan: json_to_plan(
                    &tree.json,
                    Uuid::new_v4().to_string(),
                    "memory-replay".into(),
                )?,
                saved_plan_id: tree.saved_plan_id,
                expected_success: tree.expected_success,
            })
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

async fn call_memory(
    mut graph: RobonixSystemExecutorExecuteClient<tonic::transport::Channel>,
    (provider_id, contract_id): (String, String),
    payload: serde_json::Value,
) -> anyhow::Result<serde_json::Value> {
    let id = Uuid::new_v4().to_string();
    let plan = single_call_plan(
        id.clone(),
        payload
            .get("session_id")
            .and_then(|s| s.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("memory-{id}")),
        0,
        CapabilityCall {
            call_id: id,
            provider_id,
            contract_id,
            args_json: serde_json::json!({ "data": payload.to_string() }).to_string(),
        },
        "memory",
    );
    let mut stream = graph
        .execute(Request::new(plan.clone()))
        .await?
        .into_inner();
    while let Some(event) = stream.message().await? {
        if event.event_kind == RtdlEventEnum::NodeState as u32
            && let Some(ns) = event.node_state
            && ns.node_index == 1
            && is_terminal_executor_state(ns.state)
        {
            let result = executor_node_state_to_result(&plan, ns);
            anyhow::ensure!(result.success, "{}", result.error);
            let data = unwrap_mcp_data(&result.output)
                .ok_or_else(|| anyhow::anyhow!("invalid Memory response"))?;
            anyhow::ensure!(data.get("error").is_none(), "{}", data["error"]);
            return Ok(data);
        }
    }
    anyhow::bail!("Memory call ended without a leaf result")
}

/// Object notes must reach the planner before it dispatches any matching action.
pub(crate) async fn object_safety_notes(
    message: &crate::tasks::UserMessage,
    session: &str,
    executor: &ExecutorConn,
    target: Option<(String, String)>,
) -> anyhow::Result<String> {
    let Some(target) = target else {
        return Ok(String::new());
    };
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        call_memory(
            executor.graph.clone(),
            target,
            serde_json::json!({
                "query": message.text, "session_id": session, "task_id": message.task, "message_id": message.id,
                "domain": "scene", "vlm_qa": false, "safety_notes_only": true
            }),
        ),
    )
    .await??;
    let objects = response["objects"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing safety-note results"))?;
    if objects.is_empty() {
        return Ok(String::new());
    }
    Ok(format!(
        "Apply these recorded handling precautions when planning actions for the matching object. Use the object IDs to distinguish similar objects.\n{}",
        response["objects"]
    ))
}

pub fn save_plan(
    graph: RobonixSystemExecutorExecuteClient<tonic::transport::Channel>,
    target: (String, String),
    payload: serde_json::Value,
) {
    tokio::spawn(async move {
        for _ in 0..2 {
            match tokio::time::timeout(
                std::time::Duration::from_secs(30),
                call_memory(graph.clone(), target.clone(), payload.clone()),
            )
            .await
            {
                Ok(Ok(_)) => return,
                Ok(Err(err)) => warn!("[pilot] plan memory write failed: {err}"),
                Err(_) => warn!("[pilot] plan memory write timed out"),
            }
        }
    });
}

// ── Compact (unchanged) ────────────────────────────────────────────────────

/// Best-effort `compact_memory` on session teardown. Logs failures, never
/// propagates errors (the provider may be absent entirely).
pub async fn try_compact(executor: &mut ExecutorConn, atlas: &mut AtlasClient, _consumer_id: &str) {
    let providers = match crate::discovery::discover(atlas).await {
        Ok(c) => c,
        Err(e) => {
            debug!("[pilot] compact_memory: discovery failed: {e}");
            return;
        }
    };
    let Some((provider_id, cap)) = providers
        .iter()
        .find(|(_, cap)| cap.contract_id == "robonix/service/memory/compact")
    else {
        return;
    };

    let plan = single_call_plan(
        Uuid::new_v4().to_string(),
        "memory-compact".to_string(),
        0,
        CapabilityCall {
            call_id: Uuid::new_v4().to_string(),
            provider_id: provider_id.clone(),
            contract_id: cap.contract_id.clone(),
            args_json: "{}".to_string(),
        },
        "memory_compact",
    );

    let submitted_plan = plan.clone();
    let Ok(mut stream) = executor
        .graph
        .execute(Request::new(plan))
        .await
        .map(|r| r.into_inner())
    else {
        return;
    };
    while let Ok(Some(event)) = stream.message().await {
        if event.event_kind == RtdlEventEnum::NodeState as u32
            && let Some(ns) = event.node_state
            && is_terminal_executor_state(ns.state)
        {
            let r = executor_node_state_to_result(&submitted_plan, ns);
            if r.success {
                debug!("[pilot] compact_memory: {}", r.output);
            } else {
                debug!("[pilot] compact_memory failed: {}", r.output);
            }
            return;
        }
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

fn is_terminal_executor_state(state: u32) -> bool {
    matches!(
        RtdlNodeStateEnum::try_from(state as i32),
        Ok(RtdlNodeStateEnum::Succeeded
            | RtdlNodeStateEnum::Failed
            | RtdlNodeStateEnum::Canceled
            | RtdlNodeStateEnum::Timeout)
    )
}

fn executor_node_state_to_result(
    plan: &Plan,
    ns: crate::pb::pilot::RtdlNodeState,
) -> CapabilityCallResult {
    if let Some(result) = ns.leaf_result {
        return result;
    }
    let call = plan
        .nodes
        .get(ns.node_index as usize)
        .and_then(|node| node.call.as_ref());
    let success = ns.state == RtdlNodeStateEnum::Succeeded as u32;
    CapabilityCallResult {
        call_id: call.map(|c| c.call_id.clone()).unwrap_or_default(),
        provider_id: call.map(|c| c.provider_id.clone()).unwrap_or_default(),
        contract_id: call.map(|c| c.contract_id.clone()).unwrap_or_default(),
        success,
        output: ns.operator_detail.clone(),
        error: if success {
            String::new()
        } else {
            ns.operator_detail
        },
    }
}

#[cfg(test)]
mod tests {
    use super::collect_saved_plans;
    use serde_json::json;

    #[test]
    fn execution_replays_in_dispatch_order_with_its_control_flow() {
        let ast = json!({"round": 4, "root_index": 0, "nodes": [
            {"node_kind":"while", "children":[1], "condition_json":"true", "max_iterations":3},
            {"node_kind":"repeat", "children":[2], "repeat_count":2},
            {"node_kind":"if", "children":[3], "condition_json":"true"},
            {"node_kind":"do", "bind":"pose", "call":{"contract_id":"get_pose","args":{}}}
        ]})
        .to_string();
        let root = json!({"execution_id":"example", "plans":[
            {"plan_id":"10","rtdl_plan":ast}, {"plan_id":"2","rtdl_plan":ast}
        ]});
        let saved = collect_saved_plans(&root);
        assert_eq!(saved[0].saved_plan_id, "10");
        let plan = super::json_to_plan(&saved[0].json, "new".into(), "s".into()).unwrap();
        assert_eq!(plan.round, 4);
        assert_eq!(plan.nodes[0].max_iterations, 3);
        assert_eq!(plan.nodes[1].repeat_count, 2);
        assert_eq!(plan.nodes[2].condition_json, "true");
        assert_eq!(plan.nodes[3].bind, "pose");
    }

    /// Replay includes failed trees and orders numeric historical ids correctly.
    #[test]
    fn replay_collection_includes_failures_and_restores_plan_id_order() {
        let root = json!({
            "plans": [
                {"plan_id":"3", "status":"success", "rtdl_plan":"three"},
                {"plan_id":"2", "status":"failed", "rtdl_plan":"two"},
                {"plan_id":"21", "status":"success", "rtdl_plan":"twenty-one"},
                {"plan_id":"legacy", "status":"canceled", "rtdl_plan":"legacy"},
                {"plan_id":"unknown", "rtdl_plan":"unknown"}
            ]
        });

        let plans = collect_saved_plans(&root);

        assert_eq!(
            plans
                .iter()
                .map(|plan| plan.saved_plan_id.as_str())
                .collect::<Vec<_>>(),
            vec!["2", "3", "21", "legacy", "unknown"]
        );
        assert!(!plans[0].expected_success);
        assert!(plans[1].expected_success);
        assert!(!plans[3].expected_success);
        assert!(plans[4].expected_success);
    }
}
