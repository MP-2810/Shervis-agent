use async_trait::async_trait;
use serde_json::{Value, json};

use crate::tools::{
    Tool, ToolContext, ToolError, ToolOutput, optional_u64, require_object, require_string,
};

const BINARY_SNIFF_BYTES: usize = 8 * 1024;

pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a UTF-8 text file inside the workspace, with 1-based line numbers. Optional start_line/end_line select an inclusive line range."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace root (or absolute inside it)"},
                "start_line": {"type": "integer", "minimum": 1, "description": "First line to read (1-based, inclusive)"},
                "end_line": {"type": "integer", "minimum": 1, "description": "Last line to read (inclusive)"}
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError> {
        require_object(&args)?;
        let raw_path = require_string(&args, "path")?;
        let start_line = optional_u64(&args, "start_line")?.unwrap_or(1);
        if start_line == 0 {
            return Err(ToolError::InvalidArgs(
                "start_line is 1-based and must be >= 1".to_string(),
            ));
        }
        let end_line = optional_u64(&args, "end_line")?;
        if let Some(end) = end_line
            && end < start_line
        {
            return Err(ToolError::InvalidArgs(format!(
                "end_line ({end}) must be >= start_line ({start_line})"
            )));
        }

        let path = ctx.policy.resolve_workspace_path(&raw_path, true)?;
        let bytes = tokio::fs::read(&path).await?;

        let sniff_len = bytes.len().min(BINARY_SNIFF_BYTES);
        if bytes[..sniff_len].contains(&0) {
            return ctx.finish_error(&format!(
                "refused to read `{raw_path}`: binary file (contains NUL bytes)"
            ));
        }
        let text = String::from_utf8(bytes)
            .map_err(|_| ToolError::Execution(format!("`{raw_path}` is not valid UTF-8 text")))?;

        let mut out = String::new();
        for (index, line) in text.lines().enumerate() {
            let number = index as u64 + 1;
            if number < start_line {
                continue;
            }
            if let Some(end) = end_line
                && number > end
            {
                break;
            }
            out.push_str(&format!("{number}: {line}\n"));
        }

        ctx.finish_output(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::PolicyEngine;
    use crate::shell::NativeShellAdapter;
    use crate::tools::{LimitConfig, OutputLimiter};
    use std::sync::Arc;
    use tokio_util::sync::CancellationToken;

    fn ctx(root: &std::path::Path) -> ToolContext {
        ToolContext {
            tool_call_id: "read_1".to_string(),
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
    async fn test_read_file_range_and_binary_rejection() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "one\ntwo\nthree\n").unwrap();
        std::fs::write(tmp.path().join("bin.dat"), [b'a', 0, b'b']).unwrap();
        let ctx = ctx(tmp.path());

        let out = ReadFileTool
            .execute(
                &ctx,
                json!({"path": "a.txt", "start_line": 2, "end_line": 3}),
            )
            .await
            .unwrap();
        assert!(!out.is_error);
        assert_eq!(out.content, "2: two\n3: three\n");

        let out = ReadFileTool
            .execute(&ctx, json!({"path": "bin.dat"}))
            .await
            .unwrap();
        assert!(out.is_error);
        assert!(out.content.contains("binary"));
    }
}
