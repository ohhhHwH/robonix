// SPDX-License-Identifier: MulanPSL-2.0
//! Task-level (goal) verification handoff contract.
//!
//! Liaison, the Executor and the standalone verification process exchange
//! task evidence through three UTF-8 JSON record kinds under one per-boot
//! handoff directory (see [`handoff`]). This crate is the Rust side of that
//! contract: the record [`schema`] and the atomic file writers both Liaison
//! and the Executor use. The Python verification process re-implements the
//! same schema on the reading side.

pub mod handoff;
pub mod schema;
