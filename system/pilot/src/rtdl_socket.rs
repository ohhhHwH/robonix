// SPDX-License-Identifier: MulanPSL-2.0
//! Optional, read-only stream of Pilot events for a local recording.

use crate::pb::pilot::{PilotEvent, SessionStatusEvent};
use crate::service::{EVT_TEXT_CHUNK, PilotStreamBody, SessionState, pack};
use prost::Message;
use robonix_scribe::warn;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use std::{fs, io};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::broadcast;
use tonic::Status;

pub type Events = broadcast::Sender<Arc<PilotEvent>>;

pub async fn start() -> Option<Events> {
    let path = std::env::var_os("ROBONIX_RTDL_SOCKET").filter(|p| !p.is_empty())?;
    match listen(Path::new(&path)).await {
        Ok(events) => Some(events),
        Err(error) => {
            warn!("[pilot] RTDL recording disabled for {path:?}: {error}");
            None
        }
    }
}

/// Remove the socket at shutdown only if the listener still owns the path.
struct SocketPath {
    /// Filesystem address used by the recorder.
    path: PathBuf,
    /// The socket inode recorded at bind time.
    inode: u64,
}

impl Drop for SocketPath {
    fn drop(&mut self) {
        if let Ok(meta) = self.path.symlink_metadata()
            && meta.ino() == self.inode
            && meta.file_type().is_socket()
            && let Err(error) = fs::remove_file(&self.path)
        {
            warn!("[pilot] cannot remove RTDL socket: {error}");
        }
    }
}

async fn listen(path: &Path) -> io::Result<Events> {
    let path = std::path::absolute(path)?;
    let uid = unsafe { libc::geteuid() };
    let dir = path
        .parent()
        .ok_or(io::ErrorKind::InvalidInput)?
        .metadata()?;
    if dir.uid() != uid || dir.mode() & 0o022 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "RTDL socket requires a directory owned by Pilot's user with no group or other write access",
        ));
    }
    // An unclean shutdown can leave a socket behind. Never replace a live listener.
    if let Ok(meta) = path.symlink_metadata()
        && meta.file_type().is_socket()
        && meta.uid() == uid
        && let Err(error) = UnixStream::connect(&path).await
        && error.kind() == io::ErrorKind::ConnectionRefused
        && path.symlink_metadata()?.ino() == meta.ino()
    {
        fs::remove_file(&path)?;
    }

    let listener = UnixListener::bind(&path)?;
    let socket = SocketPath {
        inode: path.symlink_metadata()?.ino(),
        path,
    };
    fs::set_permissions(&socket.path, fs::Permissions::from_mode(0o600))?;
    let events = Events::new(128);
    let sender = events.clone();
    tokio::spawn(async move {
        let _socket = socket;
        loop {
            let (stream, _) = match listener.accept().await {
                Ok(client) => client,
                Err(error) => {
                    warn!("[pilot] RTDL socket accept failed: {error}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                }
            };
            if sender.receiver_count() < 8 && stream.peer_cred().is_ok_and(|c| c.uid() == uid) {
                tokio::spawn(write_events(stream, sender.subscribe()));
            }
        }
    });
    Ok(events)
}

pub fn publish(events: &Events, session_id: &str, item: &Result<PilotEvent, Status>) {
    if events.receiver_count() == 0 {
        return;
    }
    let mut event = match item {
        Ok(event) if event.event_kind == EVT_TEXT_CHUNK => return,
        Ok(event) => event.clone(),
        Err(error) => pack(
            session_id,
            PilotStreamBody::Status(SessionStatusEvent {
                session_id: session_id.to_owned(),
                state: SessionState::Failed as u32,
                message: format!("{:?}", error.code()),
            }),
        ),
    };
    if let Some(plan) = &mut event.plan {
        plan.auth_session_token.clear();
    }
    let _ = events.send(Arc::new(event));
}

async fn write_events(
    mut stream: UnixStream,
    mut events: broadcast::Receiver<Arc<PilotEvent>>,
) -> io::Result<()> {
    // A recorder can start a task as soon as it receives this marker.
    stream.write_u32(0).await?;
    loop {
        let mut byte = [0];
        let event = tokio::select! {
            _ = stream.read(&mut byte) => return Ok(()),
            event = events.recv() => match event {
                Ok(event) => event,
                Err(broadcast::error::RecvError::Closed) => return Ok(()),
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!("[pilot] disconnecting RTDL recorder after {n} missed events");
                    return Ok(());
                }
            }
        };
        if event.encoded_len() > 64 * 1024 * 1024 {
            warn!("[pilot] RTDL event exceeds 64 MiB, disconnecting recorder");
            return Ok(());
        }
        let payload = event.encode_to_vec();
        tokio::time::timeout(Duration::from_secs(5), async {
            stream.write_u32(payload.len() as u32).await?;
            stream.write_all(&payload).await
        })
        .await??;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::pilot::{CapabilityCall, Plan, RtdlNode};
    use crate::planner::{RTDL_DO, RTDL_REPEAT};

    fn private_directory() -> tempfile::TempDir {
        tempfile::Builder::new()
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir()
            .unwrap()
    }

    async fn receive(stream: &mut UnixStream) -> PilotEvent {
        let size = stream.read_u32().await.unwrap();
        let mut bytes = vec![0; size as usize];
        stream.read_exact(&mut bytes).await.unwrap();
        PilotEvent::decode(bytes.as_slice()).unwrap()
    }

    #[tokio::test]
    async fn records_each_tree_after_ready_without_chunks_or_credentials() {
        let dir = private_directory();
        let path = dir.path().join("pilot.sock");
        let events = listen(&path).await.unwrap();
        assert_eq!(path.metadata().unwrap().mode() & 0o777, 0o600);
        let mut stream = UnixStream::connect(path).await.unwrap();
        assert_eq!(stream.read_u32().await.unwrap(), 0);
        let chunk = pack("s", PilotStreamBody::TextChunk("partial".into()));
        publish(&events, "s", &Ok(chunk));
        for round in 1..=2 {
            let mut plan = Plan {
                plan_id: format!("p{round}"),
                session_id: "s".into(),
                round,
                nodes: vec![
                    RtdlNode {
                        node_kind: RTDL_REPEAT,
                        children: vec![1],
                        repeat_count: 3,
                        ..Default::default()
                    },
                    RtdlNode {
                        node_kind: RTDL_DO,
                        op_id: format!("op{round}"),
                        call: Some(CapabilityCall {
                            args_json: r#"{"value":42}"#.into(),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                ],
                auth_session_token: "private".into(),
                ..Default::default()
            };
            publish(
                &events,
                "s",
                &Ok(pack("s", PilotStreamBody::Plan(plan.clone()))),
            );
            plan.auth_session_token.clear();
            assert_eq!(
                receive(&mut stream).await,
                pack("s", PilotStreamBody::Plan(plan))
            );
        }
        publish(&events, "s", &Err(Status::unavailable("private detail")));
        let failure = receive(&mut stream).await.status.unwrap();
        assert_eq!(failure.session_id, "s");
        assert_eq!(failure.state, SessionState::Failed as u32);
        assert_eq!(failure.message, "Unavailable");
    }

    #[tokio::test]
    async fn replaces_only_stale_sockets() {
        let dir = private_directory();
        let path = dir.path().join("pilot.sock");
        fs::write(&path, "keep").unwrap();
        assert!(listen(&path).await.is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "keep");
        fs::remove_file(&path).unwrap();
        let active = UnixListener::bind(&path).unwrap();
        assert!(listen(&path).await.is_err());
        drop(active);
        listen(&path).await.unwrap();
    }

    #[tokio::test]
    async fn lag_closes_the_connection_instead_of_skipping_an_event() {
        let (server, mut client) = UnixStream::pair().unwrap();
        let (events, receiver) = broadcast::channel(1);
        let event = Arc::new(pack("s", PilotStreamBody::FinalText("done".into())));
        events.send(event.clone()).unwrap();
        events.send(event).unwrap();
        write_events(server, receiver).await.unwrap();
        assert_eq!(client.read_u32().await.unwrap(), 0);
        assert_eq!(client.read(&mut [0]).await.unwrap(), 0);
    }
}
