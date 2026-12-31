use async_trait::async_trait;
use serde_json::{Value, json};

use crate::tools::{Tool, ToolContext, ToolError, ToolOutput, require_object, require_string};

pub struct EditFileTool;

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &'static str {
        "edit_file"
    }

    fn description(&self) -> &'static str {
        "Replace exactly one occurrence of old_text with new_text in a workspace file. Fails if old_text matches zero or multiple times."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the workspace root (or absolute inside it)"},
                "old_text": {"type": "string", "description": "Exact text to replace; must occur exactly once in the file"},
                "new_text": {"type": "string", "description": "Replacement text"}
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": false
        })
    }

    fn is_read_only(&self) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError> {
        require_object(&args)?;
        let raw_path = require_string(&args, "path")?;
        let old_text = require_string(&args, "old_text")?;
        let new_text = require_string(&args, "new_text")?;

        if old_text.is_empty() {
            return Err(ToolError::InvalidArgs(
                "old_text must not be empty".to_string(),
            ));
        }

        let path = ctx.policy.resolve_workspace_path(&raw_path, true)?;
        let content = tokio::fs::read_to_string(&path).await?;

        let matches = content.matches(&old_text).count();
        if matches == 0 {
            return ctx.finish_error(&format!(
                "old_text not found in `{raw_path}`; nothing was changed. Re-read the file and copy the exact text."
            ));
        }
        if matches > 1 {
            return ctx.finish_error(&format!(
                "old_text occurs {matches} times in `{raw_path}`; nothing was changed. Include more surrounding context so it matches exactly once."
            ));
        }

        let updated = content.replacen(&old_text, &new_text, 1);
        tokio::fs::write(&path, updated.as_bytes()).await?;

        ctx.finish_output(&format!("replaced 1 occurrence in {raw_path}"))
    }
}
