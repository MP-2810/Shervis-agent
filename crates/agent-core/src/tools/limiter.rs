//! Output size guard: keeps head and tail of an oversized tool result on UTF-8 char
//! boundaries and spills the full text to `<workspace>/.agent_tmp/tool_<id>.log`.

use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct LimitConfig {
    pub max_bytes: usize,
    pub max_lines: usize,
}

impl Default for LimitConfig {
    fn default() -> Self {
        Self {
            max_bytes: 8192,
            max_lines: 200,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LimitedOutput {
    pub content: String,
    pub was_truncated: bool,
    pub spilled_path: Option<PathBuf>,
}

pub struct OutputLimiter {
    workspace_root: PathBuf,
    config: LimitConfig,
}

impl OutputLimiter {
    pub fn new(workspace_root: PathBuf, config: LimitConfig) -> Self {
        Self {
            workspace_root,
            config,
        }
    }

    pub fn with_defaults(workspace_root: PathBuf) -> Self {
        Self::new(workspace_root, LimitConfig::default())
    }

    pub fn config(&self) -> &LimitConfig {
        &self.config
    }

    /// Truncate `raw` when it exceeds `max_bytes` or `max_lines`, spilling the full text to disk.
    pub fn limit(&self, tool_call_id: &str, raw: &str) -> Result<LimitedOutput, std::io::Error> {
        let line_count = raw.split('\n').count();
        let over_bytes = raw.len() > self.config.max_bytes;
        let over_lines = line_count > self.config.max_lines;

        if !over_bytes && !over_lines {
            return Ok(LimitedOutput {
                content: raw.to_string(),
                was_truncated: false,
                spilled_path: None,
            });
        }

        let safe_id = sanitize_id(tool_call_id);
        let file_name = format!("tool_{safe_id}.log");
        let tmp_dir = self.workspace_root.join(".agent_tmp");
        std::fs::create_dir_all(&tmp_dir)?;
        let spill_path = tmp_dir.join(&file_name);
        std::fs::write(&spill_path, raw)?;

        // Half the byte budget for the head, the rest for the tail (minus room for the marker).
        let marker_budget = 160.min(self.config.max_bytes / 4);
        let body_budget = self.config.max_bytes.saturating_sub(marker_budget);
        let head_budget = body_budget / 2;
        let tail_budget = body_budget - head_budget;

        let head_end = floor_char_boundary(raw, head_budget.min(raw.len()));
        let mut tail_start = ceil_char_boundary(raw, raw.len().saturating_sub(tail_budget));
        if tail_start < head_end {
            tail_start = head_end;
        }

        let omitted = tail_start - head_end;
        let marker = format!(
            "\n[... truncated {omitted} bytes; full output saved to .agent_tmp/{file_name} ...]\n"
        );

        let mut content = String::with_capacity(head_end + marker.len() + (raw.len() - tail_start));
        content.push_str(&raw[..head_end]);
        content.push_str(&marker);
        if tail_start < raw.len() {
            content.push_str(&raw[tail_start..]);
        }

        Ok(LimitedOutput {
            content,
            was_truncated: true,
            spilled_path: Some(spill_path),
        })
    }
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .take(64)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unknown".to_string()
    } else {
        cleaned
    }
}

/// Largest index <= `max` that sits on a UTF-8 char boundary.
fn floor_char_boundary(s: &str, mut max: usize) -> usize {
    max = max.min(s.len());
    while max > 0 && !s.is_char_boundary(max) {
        max -= 1;
    }
    max
}

/// Smallest index >= `min` that sits on a UTF-8 char boundary (capped at `s.len()`).
fn ceil_char_boundary(s: &str, mut min: usize) -> usize {
    min = min.min(s.len());
    while min < s.len() && !s.is_char_boundary(min) {
        min += 1;
    }
    min
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_limiter_truncates_utf8_safely_and_spills_to_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let limiter = OutputLimiter::new(
            tmp.path().to_path_buf(),
            LimitConfig {
                max_bytes: 1024,
                max_lines: 10_000,
            },
        );

        // Chinese characters are 3 bytes each; a 1024-byte budget falls mid-character.
        let raw: String = "前辈的测试文本，".repeat(400);
        let out = limiter.limit("call/with:odd id", &raw).unwrap();

        assert!(out.was_truncated);
        assert!(out.content.len() < raw.len());
        assert!(out.content.contains("truncated"));
        assert!(out.content.starts_with(&raw[..30]));
        // valid UTF-8 by construction of String, and the tail survived
        assert!(out.content.ends_with("前辈的测试文本，"));

        let spilled = out.spilled_path.unwrap();
        assert_eq!(
            spilled,
            tmp.path()
                .join(".agent_tmp")
                .join("tool_call_with_odd_id.log")
        );
        assert_eq!(std::fs::read_to_string(&spilled).unwrap(), raw);

        // small input passes through untouched, no spill file
        let small = limiter.limit("call_2", "hello world").unwrap();
        assert!(!small.was_truncated);
        assert_eq!(small.content, "hello world");
        assert!(small.spilled_path.is_none());

        // line-count trigger with a tiny input: head and tail must not overlap or panic
        let limiter = OutputLimiter::new(
            tmp.path().to_path_buf(),
            LimitConfig {
                max_bytes: 10_000,
                max_lines: 5,
            },
        );
        let many_lines = "\n".repeat(12) + "尾巴";
        let out = limiter.limit("call_3", &many_lines).unwrap();
        assert!(out.was_truncated);
        assert!(out.content.contains("truncated"));
    }
}
