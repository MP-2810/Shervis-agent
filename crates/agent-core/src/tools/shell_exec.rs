use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::shell::{DEFAULT_MAX_CAPTURE_BYTES, ShellRequest};
use crate::tools::{
    Tool, ToolContext, ToolError, ToolOutput, optional_u64, require_object, require_string,
};

const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_TIMEOUT_SECS: u64 = 300;

pub struct ShellExecTool;

#[async_trait]
impl Tool for ShellExecTool {
    fn name(&self) -> &'static str {
        "shell_exec"
    }

    fn description(&self) -> &'static str {
        "Run a shell command in the workspace root (Linux: /bin/sh -c, Windows: powershell.exe). Returns exit_code, stdout and stderr. Only read-only allowlisted commands run without approval."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command line to execute"},
                "timeout_secs": {"type": "integer", "minimum": 1, "maximum": 300, "description": "Timeout in seconds (default 30, max 300)"}
            },
            "required": ["command"],
            "additionalProperties": false
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError> {
        require_object(&args)?;
        let command = require_string(&args, "command")?;
        if command.trim().is_empty() {
            return Err(ToolError::InvalidArgs(
                "command must not be empty".to_string(),
            ));
        }
        let timeout_secs = optional_u64(&args, "timeout_secs")?
            .unwrap_or(DEFAULT_TIMEOUT_SECS)
            .clamp(1, MAX_TIMEOUT_SECS);

        let request = ShellRequest {
            command,
            cwd: ctx.policy.workspace_root().to_path_buf(),
            timeout: Duration::from_secs(timeout_secs),
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
        };

        let result = ctx.shell.run(request, ctx.cancel.clone()).await?;

        let mut out = String::new();
        match result.exit_code {
            Some(code) => out.push_str(&format!("exit_code: {code}\n")),
            None => out.push_str("exit_code: none\n"),
        }
        if result.timed_out {
            out.push_str("timed_out: true\n");
        }
        if result.cancelled {
            out.push_str("cancelled: true\n");
        }
        if result.capture_truncated {
            out.push_str("capture_truncated: true\n");
        }
        out.push_str("stdout:\n");
        out.push_str(&result.stdout);
        if !result.stdout.ends_with('\n') && !result.stdout.is_empty() {
            out.push('\n');
        }
        out.push_str("stderr:\n");
        out.push_str(&result.stderr);

        let is_error = result.timed_out || result.cancelled || result.exit_code != Some(0);
        if is_error {
            ctx.finish_error(&out)
        } else {
            ctx.finish_output(&out)
        }
    }
}
