//! Static safety gate evaluated before any tool runs.
//!
//! `PolicyEngine` never touches the filesystem beyond path resolution and never
//! interacts with the user: it only answers `Allow`, `Ask` or `Deny`. The caller
//! (Engine / TUI) is responsible for turning `Ask` into a prompt.

use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use thiserror::Error;

use crate::schema::ToolCall;

pub const DEFAULT_SHELL_ALLOW_PREFIXES: [&str; 6] = [
    "git status",
    "git diff",
    "git log",
    "cargo check",
    "pwd",
    "ls",
];

/// Characters that let a command chain, redirect, substitute or background another command.
/// Any of them downgrades even a whitelisted prefix to `Ask`.
const SHELL_METACHARACTERS: [&str; 9] = [";", "&", "|", "`", "$(", ">", "<", "\n", "\r"];

/// Fragments that turn an otherwise read-only allowlisted command into a write or
/// arbitrary-file-access vector (e.g. `git log --output=<path>`, `git diff --ext-diff`).
/// Any of them downgrades even a whitelisted prefix to `Ask`.
const SHELL_DANGEROUS_FRAGMENTS: [&str; 3] = ["--output", "--ext-diff", "--no-index"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Ask { reason: String },
    Deny { reason: String },
}

#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("path escapes workspace root: {0}")]
    PathEscape(String),
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    /// Canonicalized workspace root.
    pub workspace_root: PathBuf,
    /// Read-only command prefixes that may be auto-approved.
    pub shell_allow_prefixes: Vec<String>,
}

pub struct PolicyEngine {
    config: PolicyConfig,
}

impl PolicyEngine {
    pub fn new(workspace_root: impl AsRef<Path>) -> Result<Self, PolicyError> {
        let root = canonicalize_dir(workspace_root.as_ref())?;
        Ok(Self {
            config: PolicyConfig {
                workspace_root: root,
                shell_allow_prefixes: DEFAULT_SHELL_ALLOW_PREFIXES
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            },
        })
    }

    pub fn with_config(config: PolicyConfig) -> Result<Self, PolicyError> {
        let workspace_root = canonicalize_dir(&config.workspace_root)?;
        Ok(Self {
            config: PolicyConfig {
                workspace_root,
                ..config
            },
        })
    }

    pub fn workspace_root(&self) -> &Path {
        &self.config.workspace_root
    }

    pub fn shell_allow_prefixes(&self) -> &[String] {
        &self.config.shell_allow_prefixes
    }

    /// Resolve `raw` against the workspace root and guarantee the result stays inside it.
    ///
    /// - `must_exist = true`: the path must already exist; it is canonicalized (following
    ///   symlinks) and checked with `starts_with(workspace_root)`.
    /// - `must_exist = false`: the nearest existing ancestor is canonicalized and checked,
    ///   and the still-missing tail may only contain plain path segments (`..`, root and
    ///   prefix components are rejected outright).
    pub fn resolve_workspace_path(
        &self,
        raw: &str,
        must_exist: bool,
    ) -> Result<PathBuf, PolicyError> {
        if raw.is_empty() || raw.contains('\0') {
            return Err(PolicyError::InvalidPath(raw.to_string()));
        }
        let root = &self.config.workspace_root;
        let raw_path = Path::new(raw);

        // Only the user-supplied path is checked for traversal: the canonical root itself
        // carries a Prefix component on Windows (`\\?\C:\...`) and must not be rejected.
        for component in raw_path.components() {
            match component {
                Component::ParentDir => return Err(PolicyError::PathEscape(raw.to_string())),
                // Drive-relative Windows paths such as `C:foo.txt` are neither absolute nor safe.
                Component::Prefix(_) if !raw_path.is_absolute() => {
                    return Err(PolicyError::PathEscape(raw.to_string()));
                }
                _ => {}
            }
        }

        let joined = if raw_path.is_absolute() {
            raw_path.to_path_buf()
        } else {
            root.join(raw_path)
        };

        if must_exist {
            let canonical = std::fs::canonicalize(&joined)?;
            if !canonical.starts_with(root) {
                return Err(PolicyError::PathEscape(raw.to_string()));
            }
            return Ok(canonical);
        }

        // Walk up until we find something that exists (or hit the root).
        let mut ancestor = joined.as_path();
        let mut suffix: Vec<Component<'_>> = Vec::new();
        loop {
            if std::fs::symlink_metadata(ancestor).is_ok() {
                break;
            }
            match ancestor.parent() {
                Some(parent) => {
                    let name = ancestor
                        .file_name()
                        .ok_or_else(|| PolicyError::InvalidPath(raw.to_string()))?;
                    suffix.push(Component::Normal(name));
                    ancestor = parent;
                }
                None => return Err(PolicyError::InvalidPath(raw.to_string())),
            }
        }

        let base = std::fs::canonicalize(ancestor)?;
        if !base.starts_with(root) {
            return Err(PolicyError::PathEscape(raw.to_string()));
        }
        // Reject a symlink ancestor that resolves outside the workspace even when the final
        // path does not exist yet (handled by `base.starts_with(root)` above).
        let mut resolved = base;
        for component in suffix.into_iter().rev() {
            match component {
                Component::Normal(name) => resolved.push(name),
                _ => return Err(PolicyError::PathEscape(raw.to_string())),
            }
        }
        Ok(resolved)
    }

    /// Static verdict for a model-issued tool call.
    pub fn evaluate(&self, call: &ToolCall) -> PolicyDecision {
        let args: Value = match serde_json::from_str(&call.function.arguments) {
            Ok(value @ Value::Object(_)) => value,
            Ok(_) | Err(_) => {
                return PolicyDecision::Deny {
                    reason: "invalid tool arguments json".to_string(),
                };
            }
        };

        match call.function.name.as_str() {
            "read_file" | "write_file" | "edit_file" => {
                let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
                    return PolicyDecision::Deny {
                        reason: format!("{} requires a string `path` argument", call.function.name),
                    };
                };
                let must_exist = call.function.name != "write_file";
                if let Err(deny) = self.check_path(raw_path, must_exist) {
                    return deny;
                }
                match call.function.name.as_str() {
                    "read_file" => PolicyDecision::Allow,
                    _ => PolicyDecision::Ask {
                        reason: format!(
                            "{} modifies workspace path: {raw_path}",
                            call.function.name
                        ),
                    },
                }
            }
            "glob_grep" => PolicyDecision::Allow,
            "shell_exec" => {
                let Some(command) = args.get("command").and_then(|v| v.as_str()) else {
                    return PolicyDecision::Deny {
                        reason: "shell_exec requires a string `command` argument".to_string(),
                    };
                };
                self.evaluate_shell(command)
            }
            other => PolicyDecision::Deny {
                reason: format!("unknown tool: {other}"),
            },
        }
    }

    fn check_path(&self, raw: &str, must_exist: bool) -> Result<(), PolicyDecision> {
        match self.resolve_workspace_path(raw, must_exist) {
            Ok(_) => Ok(()),
            Err(PolicyError::PathEscape(_)) | Err(PolicyError::InvalidPath(_)) => {
                Err(PolicyDecision::Deny {
                    reason: format!("path escapes workspace root: {raw}"),
                })
            }
            // Missing file for must_exist is not an escape; re-check lexically so a
            // non-existing path under a symlinked directory outside the root is still caught.
            Err(PolicyError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                match self.resolve_workspace_path(raw, false) {
                    Ok(_) => Ok(()),
                    Err(_) => Err(PolicyDecision::Deny {
                        reason: format!("path escapes workspace root: {raw}"),
                    }),
                }
            }
            Err(PolicyError::Io(err)) => Err(PolicyDecision::Deny {
                reason: format!("cannot resolve path {raw}: {err}"),
            }),
        }
    }

    fn evaluate_shell(&self, command: &str) -> PolicyDecision {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return PolicyDecision::Deny {
                reason: "empty shell command".to_string(),
            };
        }
        if SHELL_METACHARACTERS.iter().any(|m| trimmed.contains(m)) {
            return PolicyDecision::Ask {
                reason: "command contains shell metacharacters".to_string(),
            };
        }
        if let Some(fragment) = SHELL_DANGEROUS_FRAGMENTS
            .iter()
            .find(|f| trimmed.contains(*f))
        {
            return PolicyDecision::Ask {
                reason: format!("command contains dangerous fragment `{fragment}`"),
            };
        }
        let allowlisted = self
            .config
            .shell_allow_prefixes
            .iter()
            .any(|prefix| command_matches_prefix(trimmed, prefix));
        if allowlisted {
            PolicyDecision::Allow
        } else {
            PolicyDecision::Ask {
                reason: "command is not in the read-only allowlist".to_string(),
            }
        }
    }
}

fn command_matches_prefix(command: &str, prefix: &str) -> bool {
    let prefix = prefix.trim();
    if prefix.is_empty() {
        return false;
    }
    match command.strip_prefix(prefix) {
        Some(rest) => rest.is_empty() || rest.starts_with(char::is_whitespace),
        None => false,
    }
}

fn canonicalize_dir(path: &Path) -> Result<PathBuf, PolicyError> {
    let canonical = std::fs::canonicalize(path)?;
    if !canonical.is_dir() {
        return Err(PolicyError::InvalidPath(format!(
            "workspace root is not a directory: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            id: "call_1".to_string(),
            kind: "function".to_string(),
            function: crate::schema::FunctionCall {
                name: name.to_string(),
                arguments: args.to_string(),
                extra: serde_json::Map::new(),
            },
            extra: serde_json::Map::new(),
        }
    }

    #[test]
    fn test_policy_denies_path_traversal_and_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("ws");
        std::fs::create_dir_all(&root).unwrap();
        let engine = PolicyEngine::new(&root).unwrap();

        // relative traversal
        assert!(matches!(
            engine.evaluate(&call("read_file", json!({"path": "../etc/passwd"}))),
            PolicyDecision::Deny { .. }
        ));
        // absolute path outside root
        assert!(matches!(
            engine.evaluate(&call(
                "write_file",
                json!({"path": "/etc/passwd", "content": "x"})
            )),
            PolicyDecision::Deny { .. }
        ));
        // traversal hidden behind an existing segment for write_file
        assert!(matches!(
            engine.evaluate(&call(
                "write_file",
                json!({"path": "inner/../../escape.txt", "content": "x"})
            )),
            PolicyDecision::Deny { .. }
        ));
        // write_file into a missing directory that is fine
        assert!(matches!(
            engine.evaluate(&call(
                "write_file",
                json!({"path": "new_dir/a.txt", "content": "x"})
            )),
            PolicyDecision::Ask { .. }
        ));

        #[cfg(unix)]
        {
            let outside = tmp.path().join("outside");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("secret.txt"), "top secret").unwrap();
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();

            assert!(matches!(
                engine.evaluate(&call("read_file", json!({"path": "link/secret.txt"}))),
                PolicyDecision::Deny { .. }
            ));
            assert!(matches!(
                engine.evaluate(&call(
                    "edit_file",
                    json!({"path": "link/secret.txt", "old_text": "a", "new_text": "b"})
                )),
                PolicyDecision::Deny { .. }
            ));
            assert!(matches!(
                engine.evaluate(&call(
                    "write_file",
                    json!({"path": "link/secret.txt", "content": "x"})
                )),
                PolicyDecision::Deny { .. }
            ));
            // a new file below a symlink pointing outside must be denied as well
            assert!(matches!(
                engine.evaluate(&call(
                    "write_file",
                    json!({"path": "link/new.txt", "content": "x"})
                )),
                PolicyDecision::Deny { .. }
            ));
        }
    }

    #[test]
    fn test_policy_allows_readonly_and_asks_writes() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("file.txt"), "hello").unwrap();
        let engine = PolicyEngine::new(tmp.path()).unwrap();

        assert_eq!(
            engine.evaluate(&call("read_file", json!({"path": "file.txt"}))),
            PolicyDecision::Allow
        );
        assert_eq!(
            engine.evaluate(&call("glob_grep", json!({"pattern": "hello"}))),
            PolicyDecision::Allow
        );
        assert!(matches!(
            engine.evaluate(&call(
                "write_file",
                json!({"path": "new.txt", "content": "x"})
            )),
            PolicyDecision::Ask { .. }
        ));
        assert!(matches!(
            engine.evaluate(&call(
                "edit_file",
                json!({"path": "file.txt", "old_text": "hello", "new_text": "hi"})
            )),
            PolicyDecision::Ask { .. }
        ));
        // unknown tool and malformed arguments
        assert!(matches!(
            engine.evaluate(&call("rm_everything", json!({}))),
            PolicyDecision::Deny { .. }
        ));
        let mut bad = call("read_file", json!({"path": "file.txt"}));
        bad.function.arguments = "{not json".to_string();
        assert!(matches!(engine.evaluate(&bad), PolicyDecision::Deny { .. }));
        // absolute path that lands inside the canonicalized workspace root is fine
        let inside_abs = engine.workspace_root().join("file.txt");
        assert_eq!(
            engine.evaluate(&call(
                "read_file",
                json!({"path": inside_abs.to_string_lossy()})
            )),
            PolicyDecision::Allow
        );
        // missing file: allowed through the gate, the tool itself reports the error
        assert_eq!(
            engine.evaluate(&call("read_file", json!({"path": "missing.txt"}))),
            PolicyDecision::Allow
        );
    }

    #[test]
    fn test_policy_shell_blocks_allowlisted_write_or_exec_flags() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = PolicyEngine::new(tmp.path()).unwrap();

        for evil in [
            "git log --output=/tmp/x -1",
            "git diff --output=out.txt",
            "git diff --ext-diff",
            "git diff --no-index a b",
        ] {
            let decision = engine.evaluate(&call("shell_exec", json!({"command": evil})));
            assert!(
                matches!(decision, PolicyDecision::Ask { .. }),
                "{evil} should be downgraded to Ask, got {decision:?}"
            );
        }
        // plain allowlisted forms stay accepted
        assert_eq!(
            engine.evaluate(&call(
                "shell_exec",
                json!({"command": "git log --oneline -5"})
            )),
            PolicyDecision::Allow
        );
    }

    #[test]
    fn test_policy_shell_whitelist_blocks_metacharacters() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = PolicyEngine::new(tmp.path()).unwrap();

        assert_eq!(
            engine.evaluate(&call("shell_exec", json!({"command": "git status"}))),
            PolicyDecision::Allow
        );
        assert_eq!(
            engine.evaluate(&call("shell_exec", json!({"command": "git diff --stat"}))),
            PolicyDecision::Allow
        );
        for evil in [
            "git status && rm -rf /",
            "git status; id",
            "git status | cat",
            "git status > out.txt",
            "git status $(id)",
            "git status `id`",
            "git status & id",
            "git status\nid",
        ] {
            let decision = engine.evaluate(&call("shell_exec", json!({"command": evil})));
            assert!(
                matches!(decision, PolicyDecision::Ask { .. }),
                "{evil} should be downgraded to Ask, got {decision:?}"
            );
        }
        // non-allowlisted command without metacharacters
        assert!(matches!(
            engine.evaluate(&call("shell_exec", json!({"command": "cargo test"}))),
            PolicyDecision::Ask { .. }
        ));
        // prefix must end on a word boundary
        assert!(matches!(
            engine.evaluate(&call("shell_exec", json!({"command": "lsfoo"}))),
            PolicyDecision::Ask { .. }
        ));
    }
}
