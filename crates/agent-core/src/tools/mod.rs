//! Built-in deterministic tools plus the registry that exports them to the model.

pub mod edit_file;
pub mod glob_grep;
pub mod limiter;
pub mod read_file;
pub mod shell_exec;
pub mod write_file;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::policy::{PolicyEngine, PolicyError};
use crate::shell::ShellAdapter;

pub use limiter::{LimitConfig, LimitedOutput, OutputLimiter};

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("unknown tool: {0}")]
    UnknownTool(String),
    #[error("invalid arguments: {0}")]
    InvalidArgs(String),
    #[error("policy denied: {0}")]
    Policy(#[from] PolicyError),
    #[error("execution failed: {0}")]
    Execution(String),
    #[error("shell error: {0}")]
    Shell(#[from] crate::shell::ShellError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub struct ToolContext {
    pub tool_call_id: String,
    pub policy: Arc<PolicyEngine>,
    pub shell: Arc<dyn ShellAdapter>,
    pub limiter: Arc<OutputLimiter>,
    pub cancel: CancellationToken,
}

impl ToolContext {
    /// Apply the shared `OutputLimiter` and wrap the result as a successful tool output.
    pub fn finish_output(&self, raw: &str) -> Result<ToolOutput, ToolError> {
        let limited = self.limiter.limit(&self.tool_call_id, raw)?;
        Ok(ToolOutput {
            content: limited.content,
            spilled_path: limited.spilled_path,
            is_error: false,
        })
    }

    /// Same as `finish_output` but marks the output as an error for the model.
    pub fn finish_error(&self, raw: &str) -> Result<ToolOutput, ToolError> {
        let limited = self.limiter.limit(&self.tool_call_id, raw)?;
        Ok(ToolOutput {
            content: limited.content,
            spilled_path: limited.spilled_path,
            is_error: true,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub content: String,
    pub spilled_path: Option<PathBuf>,
    pub is_error: bool,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn parameters_schema(&self) -> Value;
    fn is_read_only(&self) -> bool;
    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError>;
}

pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn with_builtins() -> Self {
        let mut registry = Self {
            tools: BTreeMap::new(),
        };
        registry.register(Arc::new(read_file::ReadFileTool));
        registry.register(Arc::new(write_file::WriteFileTool));
        registry.register(Arc::new(edit_file::EditFileTool));
        registry.register(Arc::new(glob_grep::GlobGrepTool));
        registry.register(Arc::new(shell_exec::ShellExecTool));
        registry
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.keys().map(String::as_str).collect()
    }

    /// OpenAI Chat Completions `tools` array.
    pub fn openai_tool_definitions(&self) -> Vec<Value> {
        self.tools
            .values()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name(),
                        "description": tool.description(),
                        "parameters": tool.parameters_schema(),
                    }
                })
            })
            .collect()
    }

    pub async fn execute(
        &self,
        name: &str,
        ctx: &ToolContext,
        args: Value,
    ) -> Result<ToolOutput, ToolError> {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::UnknownTool(name.to_string()))?;
        tool.execute(ctx, args).await
    }
}

// --- helpers shared by tool implementations ---

pub(crate) fn require_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| ToolError::InvalidArgs(format!("missing or non-string `{key}` argument")))
}

pub(crate) fn optional_u64(args: &Value, key: &str) -> Result<Option<u64>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            ToolError::InvalidArgs(format!("`{key}` must be a non-negative integer"))
        }),
    }
}

pub(crate) fn require_object(args: &Value) -> Result<(), ToolError> {
    if args.is_object() {
        Ok(())
    } else {
        Err(ToolError::InvalidArgs(
            "arguments must be a JSON object".to_string(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shell::NativeShellAdapter;
    use crate::tools::limiter::LimitConfig;
    use std::path::Path;

    fn ctx(root: &Path, id: &str) -> ToolContext {
        ToolContext {
            tool_call_id: id.to_string(),
            policy: Arc::new(PolicyEngine::new(root).unwrap()),
            shell: Arc::new(NativeShellAdapter),
            limiter: Arc::new(OutputLimiter::new(
                root.to_path_buf(),
                LimitConfig::default(),
            )),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn test_read_write_edit_file_roundtrip_and_uniqueness() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let registry = ToolRegistry::with_builtins();
        let c = ctx(root, "roundtrip");

        // write creates missing parent directories
        let out = registry
            .execute(
                "write_file",
                &c,
                json!({"path": "notes/demo.txt", "content": "line one\nline two\nline two\nline three\n"}),
            )
            .await
            .unwrap();
        assert!(!out.is_error);
        assert!(out.content.contains("bytes"));
        let file = root.join("notes/demo.txt");
        assert!(file.exists());

        // read with line range
        let out = registry
            .execute(
                "read_file",
                &c,
                json!({"path": "notes/demo.txt", "start_line": 2, "end_line": 3}),
            )
            .await
            .unwrap();
        assert_eq!(out.content, "2: line two\n3: line two\n");

        // ambiguous old_text -> error and file untouched
        let before = std::fs::read_to_string(&file).unwrap();
        let out = registry
            .execute(
                "edit_file",
                &c,
                json!({"path": "notes/demo.txt", "old_text": "line two", "new_text": "line 2"}),
            )
            .await
            .unwrap();
        assert!(out.is_error);
        assert!(out.content.contains("2 times"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), before);

        // missing old_text -> error and file untouched
        let out = registry
            .execute(
                "edit_file",
                &c,
                json!({"path": "notes/demo.txt", "old_text": "not there", "new_text": "x"}),
            )
            .await
            .unwrap();
        assert!(out.is_error);
        assert!(out.content.contains("not found"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), before);

        // unique match -> replaced exactly once
        let out = registry
            .execute(
                "edit_file",
                &c,
                json!({"path": "notes/demo.txt", "old_text": "line one", "new_text": "line 1"}),
            )
            .await
            .unwrap();
        assert!(!out.is_error);
        let after = std::fs::read_to_string(&file).unwrap();
        assert_eq!(after, "line 1\nline two\nline two\nline three\n");

        // binary file (contains NUL) is refused with a readable error
        std::fs::write(root.join("blob.bin"), [b'a', 0, b'b']).unwrap();
        let out = registry
            .execute("read_file", &c, json!({"path": "blob.bin"}))
            .await
            .unwrap();
        assert!(out.is_error);
        assert!(out.content.contains("binary"));

        // unknown tool surfaces ToolError::UnknownTool
        let err = registry
            .execute("no_such_tool", &c, json!({}))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::UnknownTool(_)));

        // OpenAI tool definitions export all five builtins
        let defs = registry.openai_tool_definitions();
        assert_eq!(defs.len(), 5);
        assert!(defs.iter().all(|d| d["type"] == "function" && d["function"]["parameters"]["type"] == "object"));
        assert_eq!(registry.names().len(), 5);
    }
}
