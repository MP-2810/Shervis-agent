use std::path::Path;

use async_trait::async_trait;
use ignore::WalkBuilder;
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};

use crate::tools::{
    Tool, ToolContext, ToolError, ToolOutput, optional_u64, require_object, require_string,
};

const DEFAULT_MAX_RESULTS: u64 = 50;
const HARD_MAX_RESULTS: u64 = 100;
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_LINE_CHARS: usize = 300;

pub struct GlobGrepTool;

#[async_trait]
impl Tool for GlobGrepTool {
    fn name(&self) -> &'static str {
        "glob_grep"
    }

    fn description(&self) -> &'static str {
        "Search workspace text files for a Rust regex, honoring .gitignore and skipping .git. Returns rel_path:line:text, capped by max_results (default 50, hard max 100)."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Rust regex matched against each line"},
                "glob": {"type": "string", "description": "Optional glob filter, e.g. *.rs or src/**/*.ts"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Maximum matches to return (default 50, max 100)"}
            },
            "required": ["pattern"],
            "additionalProperties": false
        })
    }

    fn is_read_only(&self) -> bool {
        true
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> Result<ToolOutput, ToolError> {
        require_object(&args)?;
        let pattern = require_string(&args, "pattern")?;
        if pattern.is_empty() {
            return Err(ToolError::InvalidArgs(
                "pattern must not be empty".to_string(),
            ));
        }
        let glob = match args.get("glob") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| ToolError::InvalidArgs("`glob` must be a string".to_string()))?
                    .to_string(),
            ),
        };
        let requested = optional_u64(&args, "max_results")?.unwrap_or(DEFAULT_MAX_RESULTS);
        let max_results = requested.clamp(1, HARD_MAX_RESULTS) as usize;

        let regex = RegexBuilder::new(&pattern)
            .size_limit(1 << 20)
            .build()
            .map_err(|e| ToolError::InvalidArgs(format!("invalid regex `{pattern}`: {e}")))?;
        let glob_filter = match glob.as_deref() {
            Some(g) if !g.is_empty() => Some(GlobPattern::new(g)?),
            _ => None,
        };

        let root = ctx.policy.workspace_root().to_path_buf();
        let walk_root = root.clone();
        let matches = tokio::task::spawn_blocking(move || {
            collect_matches(&walk_root, &regex, glob_filter.as_ref(), max_results)
        })
        .await
        .map_err(|e| ToolError::Execution(format!("search task failed: {e}")))?;

        let mut out = String::from("no matches");
        if !matches.lines.is_empty() {
            out = matches.lines.join("\n");
            if matches.hit_cap {
                out.push_str(&format!(
                    "\n(note: stopped at max_results={max_results}; more matches may exist)"
                ));
            }
        }
        ctx.finish_output(&out)
    }
}

struct MatchCollect {
    lines: Vec<String>,
    hit_cap: bool,
}

fn collect_matches(
    root: &Path,
    regex: &Regex,
    glob_filter: Option<&GlobPattern>,
    max_results: usize,
) -> MatchCollect {
    let mut lines = Vec::new();
    let mut hit_cap = false;

    let mut builder = WalkBuilder::new(root);
    builder
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            !(name == ".git" || name == ".agent_tmp")
        });

    'walk: for result in builder.build() {
        let Ok(entry) = result else { continue };
        if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
            continue;
        }
        let path = entry.path();
        let rel = relative_path(root, path);
        if let Some(filter) = glob_filter
            && !filter.matches(&rel, path)
        {
            continue;
        }
        if entry
            .metadata()
            .map(|m| m.len() > MAX_FILE_BYTES)
            .unwrap_or(true)
        {
            continue;
        }
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let sniff = bytes.len().min(8 * 1024);
        if bytes[..sniff].contains(&0) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        for (index, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                if lines.len() >= max_results {
                    hit_cap = true;
                    break 'walk;
                }
                lines.push(format!(
                    "{rel}:{}:{}",
                    index + 1,
                    truncate_line(line, MAX_LINE_CHARS)
                ));
                if lines.len() >= max_results {
                    hit_cap = true;
                    break 'walk;
                }
            }
        }
    }

    MatchCollect { lines, hit_cap }
}

fn relative_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn truncate_line(line: &str, max_chars: usize) -> String {
    if line.chars().count() <= max_chars {
        return line.to_string();
    }
    let mut out: String = line.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Minimal glob matcher: `**` spans directories, `*` and `?` stay within one path segment.
struct GlobPattern {
    regex: Regex,
    match_relative_path: bool,
}

impl GlobPattern {
    fn new(glob: &str) -> Result<Self, ToolError> {
        let normalized = glob.replace('\\', "/");
        let match_relative_path = normalized.contains('/');
        let body = normalized.strip_prefix("**/").unwrap_or(&normalized);
        let mut regex = String::from("^");
        if match_relative_path && normalized.starts_with("**/") {
            regex.push_str("(?:.*/)?");
        }
        let mut chars = body.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '*' => {
                    if chars.peek() == Some(&'*') {
                        chars.next();
                        // swallow a following slash so `**/*.rs` can match anything below any dir
                        if chars.peek() == Some(&'/') {
                            chars.next();
                            regex.push_str("(?:.*/)?");
                            continue;
                        }
                        regex.push_str(".*");
                    } else {
                        regex.push_str("[^/]*");
                    }
                }
                '?' => regex.push_str("[^/]"),
                other => regex.push_str(&regex::escape(&other.to_string())),
            }
        }
        regex.push('$');
        let compiled = Regex::new(&regex)
            .map_err(|e| ToolError::InvalidArgs(format!("invalid glob `{glob}`: {e}")))?;
        Ok(Self {
            regex: compiled,
            match_relative_path,
        })
    }

    fn matches(&self, rel_path: &str, full_path: &Path) -> bool {
        if self.match_relative_path {
            self.regex.is_match(rel_path)
        } else {
            let file_name = full_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            self.regex.is_match(&file_name)
        }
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

    fn ctx(root: &Path) -> ToolContext {
        ToolContext {
            tool_call_id: "grep_1".to_string(),
            policy: Arc::new(PolicyEngine::new(root).unwrap()),
            shell: Arc::new(NativeShellAdapter),
            limiter: Arc::new(OutputLimiter::new(
                root.to_path_buf(),
                LimitConfig {
                    max_bytes: 1 << 20,
                    max_lines: 100_000,
                },
            )),
            cancel: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn test_glob_grep_respects_gitignore_and_caps_results() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("ignored_dir")).unwrap();
        std::fs::write(root.join(".gitignore"), "ignored_dir/\n").unwrap();
        std::fs::write(root.join("src/main.rs"), "fn main() { let target = 1; }\n").unwrap();
        std::fs::write(root.join("ignored_dir/secret.rs"), "let target = 2;\n").unwrap();
        let ctx = ctx(root);

        let out = GlobGrepTool
            .execute(&ctx, json!({"pattern": "target"}))
            .await
            .unwrap();
        assert!(!out.is_error);
        assert!(
            out.content.contains("src/main.rs:1:"),
            "got: {}",
            out.content
        );
        assert!(!out.content.contains("ignored_dir"), "got: {}", out.content);

        // glob filter
        let out = GlobGrepTool
            .execute(&ctx, json!({"pattern": "target", "glob": "*.rs"}))
            .await
            .unwrap();
        assert!(out.content.contains("src/main.rs:1:"));

        // max_results caps the number of returned match lines
        for i in 0..10 {
            std::fs::write(root.join(format!("src/f{i}.txt")), "target\n").unwrap();
        }
        let out = GlobGrepTool
            .execute(
                &ctx,
                json!({"pattern": "target", "glob": "*.txt", "max_results": 3}),
            )
            .await
            .unwrap();
        let match_lines = out
            .content
            .lines()
            .filter(|l| l.contains(".txt:1:"))
            .count();
        assert_eq!(match_lines, 3, "got: {}", out.content);
        assert!(out.content.contains("max_results=3"));

        // hard cap at 100 regardless of what the model asks for
        let out = GlobGrepTool
            .execute(&ctx, json!({"pattern": "target", "max_results": 9999}))
            .await
            .unwrap();
        let match_lines = out.content.lines().filter(|l| l.contains(":1:")).count();
        assert!(match_lines <= 100);
    }

    #[test]
    fn test_glob_pattern_matches() {
        let p = GlobPattern::new("src/**/*.rs").unwrap();
        assert!(p.matches("src/a/b.rs", Path::new("/x/src/a/b.rs")));
        assert!(!p.matches("src/a/b.ts", Path::new("/x/src/a/b.ts")));
        let p = GlobPattern::new("*.rs").unwrap();
        assert!(p.matches("deep/main.rs", Path::new("/x/deep/main.rs")));
        assert!(!p.matches("deep/main.ts", Path::new("/x/deep/main.ts")));
    }
}
