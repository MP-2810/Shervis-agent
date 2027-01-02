//! Static safety gate evaluated before any tool runs.
//!
//! `PolicyEngine` never touches the filesystem beyond path resolution and never
//! interacts with the user: it only answers `Allow`, `Ask` or `Deny`. The caller
//! (Engine / TUI) is responsible for turning `Ask` into a prompt.

use std::collections::HashSet;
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

/// What a single "allow for this session" approval covers. `Tool` is limited to
/// `write_file` / `edit_file`; `ShellPrefix` is a metacharacter-free command prefix.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SessionAllowScope {
    Tool(String),
    ShellPrefix(String),
}

impl SessionAllowScope {
    pub fn display_label(&self) -> String {
        match self {
            Self::Tool(name) => format!("tool: {name}"),
            Self::ShellPrefix(prefix) => format!("shell prefix: {prefix}"),
        }
    }
}

/// Per-session approvals granted from the TUI with `[a]`. Cleared on `/clear` or when a
/// new engine session starts; the static policy always runs first regardless.
#[derive(Debug, Clone, Default)]
pub struct SessionAllowlist {
    tools: HashSet<String>,
    shell_prefixes: HashSet<String>,
}

impl SessionAllowlist {
    pub fn insert(&mut self, scope: SessionAllowScope) {
        match scope {
            SessionAllowScope::Tool(name) => {
                self.tools.insert(name);
            }
            SessionAllowScope::ShellPrefix(prefix) => {
                self.shell_prefixes.insert(prefix);
            }
        }
    }

    pub fn clear(&mut self) {
        self.tools.clear();
        self.shell_prefixes.clear();
    }

    pub fn allows_tool(&self, name: &str) -> bool {
        self.tools.contains(name)
    }

    pub fn allows_shell_command(&self, trimmed_cmd: &str) -> bool {
        self.shell_prefixes
            .iter()
            .any(|prefix| command_matches_prefix(trimmed_cmd, prefix))
    }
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

    /// Static verdict for a model-issued tool call (same as `evaluate_with_session` with an
    /// empty session allowlist).
    pub fn evaluate(&self, call: &ToolCall) -> PolicyDecision {
        self.evaluate_with_session(call, &SessionAllowlist::default())
    }

    /// Verdict that also honors per-session approvals. Static checks (path escape, shell
    /// metacharacters, dangerous fragments, empty command) always run first and can never
    /// be overridden by `session`.
    pub fn evaluate_with_session(
        &self,
        call: &ToolCall,
        session: &SessionAllowlist,
    ) -> PolicyDecision {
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
                    other if session.allows_tool(other) => PolicyDecision::Allow,
                    other => PolicyDecision::Ask {
                        reason: format!("{other} modifies workspace path: {raw_path}"),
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
                let trimmed = command.trim();
                if trimmed.is_empty() {
                    return PolicyDecision::Deny {
                        reason: "empty shell command".to_string(),
                    };
                }
                if let Some(metachar) = SHELL_METACHARACTERS.iter().find(|m| trimmed.contains(**m))
                {
                    return PolicyDecision::Ask {
                        reason: format!("command contains shell metacharacter `{metachar}`"),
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
                    .any(|prefix| command_matches_prefix(trimmed, prefix))
                    || session.allows_shell_command(trimmed);
                if allowlisted {
                    PolicyDecision::Allow
                } else {
                    PolicyDecision::Ask {
                        reason: "command is not in the read-only allowlist".to_string(),
                    }
                }
            }
            other => PolicyDecision::Deny {
                reason: format!("unknown tool: {other}"),
            },
        }
    }

    /// Extract the scope a "allow for this session" approval would cover, or `None` when
    /// this call must never be rememberable (dangerous fragments, metacharacters, other tools).
    pub fn session_allow_scope_for(&self, call: &ToolCall) -> Option<SessionAllowScope> {
        let args: Value = serde_json::from_str(&call.function.arguments).ok()?;
        if !args.is_object() {
            return None;
        }
        match call.function.name.as_str() {
            "write_file" | "edit_file" => Some(SessionAllowScope::Tool(call.function.name.clone())),
            "shell_exec" => {
                let trimmed = args.get("command")?.as_str()?.trim();
                if trimmed.is_empty() {
                    return None;
                }
                if SHELL_METACHARACTERS.iter().any(|m| trimmed.contains(m)) {
                    return None;
                }
                if SHELL_DANGEROUS_FRAGMENTS
                    .iter()
                    .any(|f| trimmed.contains(f))
                {
                    return None;
                }
                let tokens: Vec<&str> = trimmed.split_whitespace().collect();
                let prefix = match tokens.as_slice() {
                    [] => return None,
                    [single] => (*single).to_string(),
                    [first, second, ..] if is_subcommand_token(second) => {
                        format!("{first} {second}")
                    }
                    _ => trimmed.to_string(),
                };
                Some(SessionAllowScope::ShellPrefix(prefix))
            }
            _ => None,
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
}

/// A shell sub-command token: starts with an ASCII letter and otherwise only letters, digits,
/// `_` or `-` (so paths, flags and fragments like `../x` or `--output=x` never qualify).
fn is_subcommand_token(token: &str) -> bool {
    let mut chars = token.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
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

    #[test]
    fn test_session_allow_write_and_edit_still_blocks_path_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("ws");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("inside.txt"), "hello").unwrap();
        let engine = PolicyEngine::new(&root).unwrap();

        let mut allows = SessionAllowlist::default();
        allows.insert(SessionAllowScope::Tool("write_file".to_string()));
        allows.insert(SessionAllowScope::Tool("edit_file".to_string()));

        // inside the workspace: allowed once the tool is in the session allowlist
        assert_eq!(
            engine.evaluate_with_session(
                &call("write_file", json!({"path": "new.txt", "content": "x"})),
                &allows
            ),
            PolicyDecision::Allow
        );
        assert_eq!(
            engine.evaluate_with_session(
                &call(
                    "edit_file",
                    json!({"path": "inside.txt", "old_text": "hello", "new_text": "hi"})
                ),
                &allows
            ),
            PolicyDecision::Allow
        );

        // escaping paths are denied even with a session allow
        assert!(matches!(
            engine.evaluate_with_session(
                &call(
                    "write_file",
                    json!({"path": "../escape.txt", "content": "x"})
                ),
                &allows
            ),
            PolicyDecision::Deny { .. }
        ));
        assert!(matches!(
            engine.evaluate_with_session(
                &call(
                    "edit_file",
                    json!({"path": "../escape.txt", "old_text": "a", "new_text": "b"})
                ),
                &allows
            ),
            PolicyDecision::Deny { .. }
        ));

        #[cfg(unix)]
        {
            let outside = tmp.path().join("outside");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("secret.txt"), "s").unwrap();
            std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
            assert!(matches!(
                engine.evaluate_with_session(
                    &call(
                        "write_file",
                        json!({"path": "link/secret.txt", "content": "x"})
                    ),
                    &allows
                ),
                PolicyDecision::Deny { .. }
            ));
            assert!(matches!(
                engine.evaluate_with_session(
                    &call(
                        "edit_file",
                        json!({"path": "link/secret.txt", "old_text": "s", "new_text": "x"})
                    ),
                    &allows
                ),
                PolicyDecision::Deny { .. }
            ));
        }

        // only write_file / edit_file can be remembered as a tool scope
        assert_eq!(
            engine.session_allow_scope_for(&call("write_file", json!({"path": "x"}))),
            Some(SessionAllowScope::Tool("write_file".to_string()))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("edit_file", json!({"path": "x"}))),
            Some(SessionAllowScope::Tool("edit_file".to_string()))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("read_file", json!({"path": "x"}))),
            None
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("glob_grep", json!({"pattern": "x"}))),
            None
        );

        // without a session allow the write still asks
        assert!(matches!(
            engine.evaluate_with_session(
                &call("write_file", json!({"path": "other.txt", "content": "x"})),
                &SessionAllowlist::default()
            ),
            PolicyDecision::Ask { .. }
        ));
        assert_eq!(
            SessionAllowScope::Tool("write_file".to_string()).display_label(),
            "tool: write_file"
        );
    }

    #[test]
    fn test_session_allow_shell_prefix_still_blocks_metachars_and_dangerous_flags() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = PolicyEngine::new(tmp.path()).unwrap();

        // prefix extraction rules
        assert_eq!(
            engine.session_allow_scope_for(&call(
                "shell_exec",
                json!({"command": "cargo test --workspace"})
            )),
            Some(SessionAllowScope::ShellPrefix("cargo test".to_string()))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("shell_exec", json!({"command": "pwd"}))),
            Some(SessionAllowScope::ShellPrefix("pwd".to_string()))
        );
        // second token is not a plain subcommand -> keep the exact trimmed command
        assert_eq!(
            engine.session_allow_scope_for(&call("shell_exec", json!({"command": "rm -rf build"}))),
            Some(SessionAllowScope::ShellPrefix("rm -rf build".to_string()))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("shell_exec", json!({"command": "rm -f build"}))),
            Some(SessionAllowScope::ShellPrefix("rm -f build".to_string()))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call(
                "shell_exec",
                json!({"command": "./run.sh --fast"})
            )),
            Some(SessionAllowScope::ShellPrefix(
                "./run.sh --fast".to_string()
            ))
        );
        assert_eq!(
            engine.session_allow_scope_for(&call("shell_exec", json!({"command": "   "}))),
            None
        );
        assert_eq!(
            SessionAllowScope::ShellPrefix("cargo test".to_string()).display_label(),
            "shell prefix: cargo test"
        );

        for evil in [
            "cargo test && rm -rf /",
            "cargo test; id",
            "cargo test | cat",
            "cargo test > out.txt",
            "cargo test $(id)",
            "cargo test `id`",
            "cargo test\nid",
        ] {
            assert_eq!(
                engine.session_allow_scope_for(&call("shell_exec", json!({"command": evil}))),
                None,
                "{evil} must not be rememberable"
            );
        }
        for dangerous in [
            "cargo test --output=out.txt",
            "git diff --ext-diff",
            "git diff --no-index a b",
        ] {
            assert_eq!(
                engine.session_allow_scope_for(&call("shell_exec", json!({"command": dangerous}))),
                None,
                "{dangerous} must not be rememberable"
            );
        }

        let mut allows = SessionAllowlist::default();
        allows.insert(SessionAllowScope::ShellPrefix("cargo test".to_string()));
        assert!(allows.allows_shell_command("cargo test -p agent-core"));
        assert!(!allows.allows_shell_command("cargo testx"));
        assert_eq!(
            engine.evaluate_with_session(
                &call("shell_exec", json!({"command": "cargo test -p agent-core"})),
                &allows
            ),
            PolicyDecision::Allow
        );
        for evil in [
            "cargo test && rm -rf /",
            "cargo test; id",
            "cargo test | cat",
            "cargo test > out.txt",
            "cargo test $(id)",
            "cargo test `id`",
            "cargo test --output=out.txt",
            "cargo test --ext-diff",
            "cargo test --no-index a b",
        ] {
            assert!(
                matches!(
                    engine.evaluate_with_session(
                        &call("shell_exec", json!({"command": evil})),
                        &allows
                    ),
                    PolicyDecision::Ask { .. }
                ),
                "{evil} must stay Ask even with a session allow"
            );
        }

        // "rm -rf build" never widens to "rm"
        let mut rm_allows = SessionAllowlist::default();
        rm_allows.insert(SessionAllowScope::ShellPrefix("rm -rf build".to_string()));
        assert_eq!(
            engine.evaluate_with_session(
                &call("shell_exec", json!({"command": "rm -rf build"})),
                &rm_allows
            ),
            PolicyDecision::Allow
        );
        assert!(matches!(
            engine.evaluate_with_session(
                &call("shell_exec", json!({"command": "rm -rf other"})),
                &rm_allows
            ),
            PolicyDecision::Ask { .. }
        ));
        assert!(matches!(
            engine.evaluate_with_session(
                &call("shell_exec", json!({"command": "rm -rf"})),
                &rm_allows
            ),
            PolicyDecision::Ask { .. }
        ));
    }
}
