use async_trait::async_trait;
use serde_json::{Value, json};

use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, require_object, require_string};

pub struct WriteFileTool;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create or overwrite a UTF-8 text file inside the workspace. Missing parent directories are created."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace root (or absolute inside it)"},
                "content": {"type": "string", "description": "Full file content to write"}
            },
            "required": ["path", "content"],
            "additionalProperties": false
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError> {
        require_object(&args)?;
        let raw_path = require_string(&args, "path")?;
        let content = require_string(&args, "content")?;

        let path = ctx.policy.resolve_workspace_path(&raw_path, false)?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&path, content.as_bytes()).await?;

        ctx.finish_output(&format!("wrote {} bytes to {}", content.len(), raw_path))
    }
}
