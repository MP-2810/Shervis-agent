//! Append-only JSONL session log and deterministic context window trimming.
//!
//! Two rules the trimming code never breaks:
//! - an `assistant(tool_calls)` message stays paired with every matching `tool(tool_call_id)`
//!   message; whole logical groups are dropped together;
//! - provider metadata in `extra` maps is cloned through untouched.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::schema::{Message, Role};

/// Tool results longer than this are folded once they fall outside the recent window.
const FOLD_THRESHOLD_BYTES: usize = 512;

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("session io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("corrupted session record at line {line}: {source}")]
    Parse {
        line: usize,
        source: serde_json::Error,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMeta {
    pub session_id: String,
    pub created_at_unix: u64,
    pub workspace_root: String,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SessionRecord {
    Meta(SessionMeta),
    Message { msg: Message },
}

#[derive(Debug)]
pub struct SessionStore {
    path: Option<PathBuf>,
    meta: Option<SessionMeta>,
    messages: Vec<Message>,
}

impl SessionStore {
    /// Create a fresh session file (creating parent directories as needed) and write the meta line.
    pub fn create(path: impl Into<PathBuf>, meta: SessionMeta) -> Result<Self, SessionError> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&path)?;
        let meta_line = serde_json::to_string(&SessionRecord::Meta(meta.clone()))
            .map_err(|source| SessionError::Parse { line: 1, source })?;
        writeln!(file, "{meta_line}")?;
        file.flush()?;
        Ok(Self {
            path: Some(path),
            meta: Some(meta),
            messages: Vec::new(),
        })
    }

    /// Load all records from an existing JSONL file. Blank lines are skipped; any other
    /// unparsable line aborts with `SessionError::Parse`.
    pub fn load(path: impl Into<PathBuf>) -> Result<Self, SessionError> {
        let path = path.into();
        let text = std::fs::read_to_string(&path)?;
        let mut meta = None;
        let mut messages = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record: SessionRecord =
                serde_json::from_str(trimmed).map_err(|source| SessionError::Parse {
                    line: index + 1,
                    source,
                })?;
            match record {
                SessionRecord::Meta(m) => meta = Some(m),
                SessionRecord::Message { msg } => messages.push(msg),
            }
        }
        Ok(Self {
            path: Some(path),
            meta,
            messages,
        })
    }

    /// Memory-only session that never touches disk.
    pub fn in_memory(meta: Option<SessionMeta>) -> Self {
        Self {
            path: None,
            meta,
            messages: Vec::new(),
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn meta(&self) -> Option<&SessionMeta> {
        self.meta.as_ref()
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Append one message in memory and, when backed by a file, append one JSONL line and flush.
    pub fn append(&mut self, msg: Message) -> Result<(), SessionError> {
        if let Some(path) = &self.path {
            let line = serde_json::to_string(&SessionRecord::Message { msg: msg.clone() })
                .map_err(|source| SessionError::Parse {
                    line: self.messages.len() + 2,
                    source,
                })?;
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            writeln!(file, "{line}")?;
            file.flush()?;
        }
        self.messages.push(msg);
        Ok(())
    }

    /// Produce the model-facing context slice without mutating the recorded history.
    ///
    /// 1. Leading `System` messages are always kept at the top.
    /// 2. The rest is split into atomic groups: an `Assistant` carrying tool calls together
    ///    with all immediately following `Tool` messages is one indivisible group.
    /// 3. Tool results in groups older than the last `keep_recent_turns` groups are folded to
    ///    a deterministic summary when longer than 512 bytes (ids and metadata untouched).
    /// 4. If the estimate still exceeds `max_context_chars`, oldest groups are dropped whole
    ///    until it fits, always keeping at least the newest group.
    pub fn build_context_messages(
        &self,
        max_context_chars: usize,
        keep_recent_turns: usize,
    ) -> Vec<Message> {
        let mut system_msgs: Vec<Message> = Vec::new();
        let mut rest: &[Message] = &self.messages;
        while let Some((first, tail)) = rest.split_first() {
            if first.role == Role::System {
                system_msgs.push(first.clone());
                rest = tail;
            } else {
                break;
            }
        }

        let mut groups = group_messages(rest);

        // Level 1: fold long tool results in older groups.
        let recent_start = groups.len().saturating_sub(keep_recent_turns);
        for group in &mut groups[..recent_start] {
            for msg in group.iter_mut() {
                if msg.role != Role::Tool {
                    continue;
                }
                if let Some(content) = &mut msg.content
                    && content.len() > FOLD_THRESHOLD_BYTES
                {
                    *content = fold_tool_result(content);
                }
            }
        }

        // Level 2: drop oldest whole groups until the estimate fits.
        let mut total: usize = system_msgs.iter().map(estimate_chars).sum();
        let group_sizes: Vec<usize> = groups
            .iter()
            .map(|g| g.iter().map(estimate_chars).sum::<usize>())
            .collect();
        total += group_sizes.iter().sum::<usize>();

        let mut drop_count = 0usize;
        while total > max_context_chars && groups.len() - drop_count > 1 {
            total = total.saturating_sub(group_sizes[drop_count]);
            drop_count += 1;
        }

        let mut out = system_msgs;
        for group in groups.drain(drop_count..) {
            out.extend(group);
        }
        out
    }
}

/// Conservative size estimate for one message: full JSON serialization covers content,
/// tool calls and all provider `extra` fields.
fn estimate_chars(msg: &Message) -> usize {
    serde_json::to_string(msg)
        .map(|s| s.len())
        .unwrap_or(usize::MAX / 4)
}

fn group_messages(messages: &[Message]) -> Vec<Vec<Message>> {
    let mut groups: Vec<Vec<Message>> = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        let msg = &messages[index];
        if msg.role == Role::Assistant && !msg.tool_calls.is_empty() {
            let mut group = vec![msg.clone()];
            index += 1;
            while index < messages.len() && messages[index].role == Role::Tool {
                group.push(messages[index].clone());
                index += 1;
            }
            groups.push(group);
        } else {
            groups.push(vec![msg.clone()]);
            index += 1;
        }
    }
    groups
}

fn fold_tool_result(content: &str) -> String {
    let bytes = content.len();
    match extract_spill_hint(content) {
        Some(path) => format!("[omitted old tool result: {bytes} bytes; full output: {path}]"),
        None => format!("[omitted old tool result: {bytes} bytes]"),
    }
}

/// If the result mentions a `.agent_tmp/tool_...` spill file, keep just that path.
fn extract_spill_hint(content: &str) -> Option<String> {
    const NEEDLE: &str = ".agent_tmp/tool_";
    let start = content.find(NEEDLE)?;
    let tail = &content[start..];
    let end = tail
        .char_indices()
        .find(|(_, c)| c.is_whitespace() || matches!(c, ']' | ')' | '\'' | '"' | ','))
        .map(|(i, _)| i)
        .unwrap_or(tail.len());
    Some(tail[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ToolCall;
    use serde_json::{Map, Value, json};

    fn meta() -> SessionMeta {
        SessionMeta {
            session_id: "sess-1".to_string(),
            created_at_unix: 1_767_000_000,
            workspace_root: "/tmp/ws".to_string(),
            model: "test-model".to_string(),
        }
    }

    fn tool_call_with_sig(id: &str, sig: &str) -> ToolCall {
        let mut extra = Map::new();
        extra.insert(
            "extra_content".to_string(),
            json!({"google": {"thought_signature": sig}}),
        );
        ToolCall {
            id: id.to_string(),
            kind: "function".to_string(),
            function: crate::schema::FunctionCall {
                name: "read_file".to_string(),
                arguments: json!({"path": "a.txt"}).to_string(),
                extra: Map::new(),
            },
            extra,
        }
    }

    #[test]
    fn test_session_jsonl_roundtrip_preserves_extra_content() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("nested/dir/session.jsonl");

        let mut assistant =
            Message::assistant(None, vec![tool_call_with_sig("call_1", "sig_jsonl")]);
        assistant.extra.insert(
            "reasoning_content".to_string(),
            Value::String("想了一下".into()),
        );

        {
            let mut store = SessionStore::create(&path, meta()).unwrap();
            assert_eq!(store.path(), Some(path.as_path()));
            assert_eq!(store.meta(), Some(&meta()));
            store.append(Message::user("read a.txt")).unwrap();
            store.append(assistant.clone()).unwrap();
            store
                .append(Message::tool_result("call_1", "hello"))
                .unwrap();
            assert_eq!(store.messages().len(), 3);
        }

        let loaded = SessionStore::load(&path).unwrap();
        assert_eq!(loaded.meta(), Some(&meta()));
        assert_eq!(loaded.messages().len(), 3);
        let got = &loaded.messages()[1];
        assert_eq!(got, &assistant);
        assert_eq!(
            got.tool_calls[0]
                .extra
                .get("extra_content")
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(|v| v.as_str()),
            Some("sig_jsonl")
        );
        // the file is plain JSONL: one record per line
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 4);
        assert!(text.lines().next().unwrap().contains("\"kind\":\"meta\""));
        assert!(
            text.lines()
                .nth(1)
                .unwrap()
                .contains("\"kind\":\"message\"")
        );
    }

    #[test]
    fn test_session_load_rejects_corrupted_line() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("bad.jsonl");
        std::fs::write(
            &path,
            "{\"kind\":\"meta\",\"session_id\":\"s\",\"created_at_unix\":1,\"workspace_root\":\"/\",\"model\":\"m\"}\n\n{not json}\n",
        )
        .unwrap();
        let err = SessionStore::load(&path).unwrap_err();
        match err {
            SessionError::Parse { line, .. } => assert_eq!(line, 3),
            other => panic!("expected Parse error, got {other:?}"),
        }
    }

    fn long_result(turn: usize) -> String {
        let mut text = format!("turn {turn} output ");
        while text.len() < 900 {
            text.push_str("abcdefghij");
        }
        text.push_str(" .agent_tmp/tool_call_1.log tail");
        text
    }

    fn assert_pairs_valid(messages: &[Message]) {
        let mut index = 0;
        while index < messages.len() {
            let msg = &messages[index];
            if msg.role == Role::Assistant && !msg.tool_calls.is_empty() {
                let ids: Vec<&str> = msg.tool_calls.iter().map(|c| c.id.as_str()).collect();
                let mut seen = Vec::new();
                let mut cursor = index + 1;
                while cursor < messages.len() && messages[cursor].role == Role::Tool {
                    seen.push(messages[cursor].tool_call_id.clone().unwrap_or_default());
                    cursor += 1;
                }
                assert_eq!(
                    ids,
                    seen.iter().map(String::as_str).collect::<Vec<_>>(),
                    "assistant(tool_calls) at {index} lost its tool replies"
                );
                index = cursor;
            } else {
                assert_ne!(msg.role, Role::Tool, "orphan Tool message at {index}");
                index += 1;
            }
        }
    }

    #[test]
    fn test_session_context_folds_old_tool_results_and_keeps_pairs_intact() {
        let mut store = SessionStore::in_memory(None);
        store
            .append(Message::system("you are a careful agent"))
            .unwrap();

        let turns = 5;
        for turn in 1..=turns {
            store
                .append(Message::user(format!("question {turn}")))
                .unwrap();
            let id = format!("call_{turn}");
            let mut tc = tool_call_with_sig(&id, &format!("sig_{turn}"));
            tc.function.name = "read_file".to_string();
            store.append(Message::assistant(None, vec![tc])).unwrap();
            store
                .append(Message::tool_result(&id, long_result(turn)))
                .unwrap();
            store
                .append(Message::assistant(Some(format!("answer {turn}")), vec![]))
                .unwrap();
        }
        let original_len = store.messages().len();

        // keep last 2 groups: [user q5], [assistant+tool call_5], [answer 5] -> recent are
        // "assistant(tool call_5)+tool" and "answer 5" (plus user q5 right before them).
        let ctx = store.build_context_messages(1_000_000, 2);
        // original history untouched
        assert_eq!(store.messages().len(), original_len);
        assert_eq!(
            store.messages()[3].content.as_deref(),
            Some(long_result(1).as_str())
        );

        // leading system kept on top
        assert_eq!(ctx[0].role, Role::System);
        assert_eq!(ctx[0].content.as_deref(), Some("you are a careful agent"));
        assert_eq!(ctx.len(), original_len);

        // old tool results folded; their ids preserved
        let folded_tools: Vec<_> = ctx.iter().filter(|m| m.role == Role::Tool).collect();
        assert_eq!(folded_tools.len(), turns);
        for (index, tool_msg) in folded_tools.iter().enumerate() {
            let id = format!("call_{}", index + 1);
            assert_eq!(tool_msg.tool_call_id.as_deref(), Some(id.as_str()));
            if index + 1 < turns - 1 {
                let content = tool_msg.content.as_deref().unwrap_or_default();
                assert!(
                    content.starts_with("[omitted old tool result: "),
                    "{content}"
                );
                assert!(content.contains(".agent_tmp/tool_call_1.log"), "{content}");
            }
        }
        // recent tool result (call_5) untouched, and call_4 too (last 2 groups cover it? no:
        // last groups are answer 5 and assistant(call_5)+tool_5)
        let last_tool = ctx.iter().rev().find(|m| m.role == Role::Tool).unwrap();
        assert_eq!(
            last_tool.content.as_deref(),
            Some(long_result(turns).as_str())
        );
        // extra metadata survived folding
        let kept_assistant = ctx
            .iter()
            .find(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
            .unwrap();
        assert_eq!(
            kept_assistant.tool_calls[0]
                .extra
                .get("extra_content")
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(|v| v.as_str()),
            Some("sig_1")
        );

        // tight budget: groups dropped whole, system kept, at least newest group retained
        let tight = store.build_context_messages(600, 2);
        assert_eq!(tight[0].role, Role::System);
        assert!(tight.len() < ctx.len());
        assert!(tight.len() >= 2);
        assert_eq!(tight.last().unwrap().content.as_deref(), Some("answer 5"));
        assert_pairs_valid(&tight);
        assert_pairs_valid(&ctx);
        let estimate: usize = tight.iter().map(estimate_chars).sum();
        assert!(
            estimate <= 600,
            "tight context should fit budget, got {estimate}"
        );
    }
}
