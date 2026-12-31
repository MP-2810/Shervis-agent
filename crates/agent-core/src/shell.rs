//! Cross-platform command execution with process-group isolation, timeout and
//! cooperative cancellation. No permission decisions here — that is the policy's job.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Child;
use tokio_util::sync::CancellationToken;

/// Default per-stream in-memory capture limit (256 KiB).
pub const DEFAULT_MAX_CAPTURE_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct ShellRequest {
    pub command: String,
    pub cwd: PathBuf,
    pub timeout: Duration,
    /// Maximum bytes kept in memory per stream (stdout / stderr); the rest is drained and dropped.
    pub max_capture_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub cancelled: bool,
    pub capture_truncated: bool,
}

#[derive(Debug, Error)]
pub enum ShellError {
    #[error("failed to spawn shell command: {0}")]
    Spawn(String),
    #[error("io error while reading command output: {0}")]
    Io(#[from] std::io::Error),
}

#[async_trait]
pub trait ShellAdapter: Send + Sync {
    async fn run(
        &self,
        req: ShellRequest,
        cancel: CancellationToken,
    ) -> Result<ShellOutput, ShellError>;
}

pub struct NativeShellAdapter;

enum WaitOutcome {
    Exited(Option<i32>),
    TimedOut,
    Cancelled,
}

#[async_trait]
impl ShellAdapter for NativeShellAdapter {
    async fn run(
        &self,
        req: ShellRequest,
        cancel: CancellationToken,
    ) -> Result<ShellOutput, ShellError> {
        let mut command = build_command(&req);
        command
            .current_dir(&req.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = command
            .spawn()
            .map_err(|e| ShellError::Spawn(e.to_string()))?;

        let pid = child.id();
        let cap = req.max_capture_bytes;
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let stdout_task = tokio::spawn(async move {
            match stdout_pipe {
                Some(pipe) => read_capped(pipe, cap).await,
                None => Ok((Vec::new(), false)),
            }
        });
        let stderr_task = tokio::spawn(async move {
            match stderr_pipe {
                Some(pipe) => read_capped(pipe, cap).await,
                None => Ok((Vec::new(), false)),
            }
        });

        let outcome = {
            let wait = child.wait();
            tokio::pin!(wait);
            tokio::select! {
                biased;
                _ = cancel.cancelled() => WaitOutcome::Cancelled,
                _ = tokio::time::sleep(req.timeout) => WaitOutcome::TimedOut,
                res = &mut wait => match res {
                    Ok(status) => WaitOutcome::Exited(status.code()),
                    Err(err) => return Err(ShellError::Io(err)),
                },
            }
        };

        let (exit_code, timed_out, cancelled) = match outcome {
            WaitOutcome::Exited(code) => (code, false, false),
            WaitOutcome::TimedOut => {
                kill_tree(&mut child, pid);
                let _ = child.wait().await;
                (None, true, false)
            }
            WaitOutcome::Cancelled => {
                kill_tree(&mut child, pid);
                let _ = child.wait().await;
                (None, false, true)
            }
        };

        let (stdout_bytes, stdout_truncated) = join_reader(stdout_task).await?;
        let (stderr_bytes, stderr_truncated) = join_reader(stderr_task).await?;

        Ok(ShellOutput {
            exit_code,
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            timed_out,
            cancelled,
            capture_truncated: stdout_truncated || stderr_truncated,
        })
    }
}

async fn join_reader(
    handle: tokio::task::JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
) -> Result<(Vec<u8>, bool), ShellError> {
    match handle.await {
        Ok(Ok(result)) => Ok(result),
        Ok(Err(err)) => Err(ShellError::Io(err)),
        Err(err) => Err(ShellError::Spawn(format!(
            "output reader task failed: {err}"
        ))),
    }
}

/// Read up to `cap` bytes, then keep draining (and discarding) so the child never blocks on a
/// full pipe. Returns `(captured_bytes, truncated)`.
async fn read_capped<R>(mut reader: R, cap: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut captured: Vec<u8> = Vec::with_capacity(cap.min(64 * 1024));
    let mut truncated = false;
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        if captured.len() < cap {
            let room = cap - captured.len();
            let take = room.min(n);
            captured.extend_from_slice(&buf[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }
    Ok((captured, truncated))
}

#[cfg(unix)]
fn build_command(req: &ShellRequest) -> tokio::process::Command {
    use std::os::unix::process::CommandExt;

    let mut command = tokio::process::Command::new("/bin/sh");
    command.arg("-c").arg(&req.command);
    // Put the child in its own process group so the whole tree can be signalled at once.
    command.as_std_mut().process_group(0);
    command
}

#[cfg(unix)]
fn kill_tree(_child: &mut Child, pid: Option<u32>) {
    use nix::sys::signal::{Signal, killpg};
    use nix::unistd::Pid;

    if let Some(pid) = pid {
        let _ = killpg(Pid::from_raw(pid as i32), Signal::SIGKILL);
    }
}

#[cfg(windows)]
fn build_command(req: &ShellRequest) -> tokio::process::Command {
    let mut command = tokio::process::Command::new("powershell.exe");
    command.args(["-NoProfile", "-NonInteractive", "-Command", &req.command]);
    command
}

#[cfg(windows)]
fn kill_tree(child: &mut Child, _pid: Option<u32>) {
    // TODO(windows): attach Win32 Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) for a full
    // process-tree kill; `start_kill` only stops the immediate child.
    let _ = child.start_kill();
}

#[cfg(not(any(unix, windows)))]
fn build_command(req: &ShellRequest) -> tokio::process::Command {
    let mut command = tokio::process::Command::new("sh");
    command.arg("-c").arg(&req.command);
    command
}

#[cfg(not(any(unix, windows)))]
fn kill_tree(child: &mut Child, _pid: Option<u32>) {
    let _ = child.start_kill();
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::Instant;

    fn request(command: &str, timeout: Duration) -> ShellRequest {
        ShellRequest {
            command: command.to_string(),
            cwd: std::env::temp_dir(),
            timeout,
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
        }
    }

    #[tokio::test]
    async fn test_shell_runs_command_and_captures_output() {
        let adapter = NativeShellAdapter;
        let out = adapter
            .run(
                request("echo hello && echo oops 1>&2", Duration::from_secs(10)),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert_eq!(out.stdout.trim(), "hello");
        assert_eq!(out.stderr.trim(), "oops");
        assert!(!out.timed_out);
        assert!(!out.cancelled);
        assert!(!out.capture_truncated);
    }

    #[tokio::test]
    async fn test_shell_timeout_kills_process_group() {
        let adapter = NativeShellAdapter;
        let started = Instant::now();
        let out = adapter
            .run(
                request("sh -c 'sleep 30 & wait'", Duration::from_millis(200)),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert!(out.timed_out, "expected timed_out, got {out:?}");
        assert!(out.exit_code.is_none());
        assert!(
            elapsed < Duration::from_secs(5),
            "process group was not killed promptly: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn test_shell_cancellation_token() {
        let adapter = NativeShellAdapter;
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            token.cancel();
        });
        let started = Instant::now();
        let out = adapter
            .run(request("sleep 30", Duration::from_secs(30)), cancel)
            .await
            .unwrap();
        assert!(out.cancelled, "expected cancelled, got {out:?}");
        assert!(!out.timed_out);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn test_shell_capture_limit_drains_without_deadlock() {
        let adapter = NativeShellAdapter;
        let mut req = request("yes | head -c 400000", Duration::from_secs(10));
        req.max_capture_bytes = 1024;
        let out = adapter.run(req, CancellationToken::new()).await.unwrap();
        assert_eq!(out.exit_code, Some(0));
        assert!(out.capture_truncated);
        assert_eq!(out.stdout.len(), 1024);
    }
}
