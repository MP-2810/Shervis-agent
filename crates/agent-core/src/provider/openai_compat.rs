//! OpenAI-compatible Chat Completions transport pieces:
//! request body construction and an SSE accumulator that reassembles
//! streamed deltas into one assistant `Message` without dropping provider metadata.

use std::collections::{BTreeMap, VecDeque};

use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use serde_json::{Map, Value};

use crate::provider::{EventStream, LlmProvider, ProviderError, StreamEvent};
use crate::schema::{FunctionCall, Message, ModelProfile, Role, ToolCall};

/// Top-level keys owned by the request builder; `extra_body` may never replace them.
pub const RESERVED_BODY_KEYS: [&str; 4] = ["model", "messages", "tools", "stream"];

fn to_serialize_err(err: serde_json::Error) -> ProviderError {
    ProviderError::Serialize(err.to_string())
}

/// Build the JSON body for `/chat/completions`.
///
/// `profile.reasoning_effort == None` leaves the key out entirely; `extra_body`
/// is merged at the top level but cannot clobber `RESERVED_BODY_KEYS`.
pub fn build_request_body(
    profile: &ModelProfile,
    messages: &[Message],
    tools: &[Value],
    stream: bool,
) -> Result<Value, ProviderError> {
    let mut body = Map::new();

    body.insert("model".to_string(), Value::String(profile.model.clone()));
    body.insert(
        "messages".to_string(),
        serde_json::to_value(messages).map_err(to_serialize_err)?,
    );
    if !tools.is_empty() {
        body.insert("tools".to_string(), Value::Array(tools.to_vec()));
    }
    body.insert("stream".to_string(), Value::Bool(stream));

    if let Some(effort) = &profile.reasoning_effort {
        body.insert(
            "reasoning_effort".to_string(),
            Value::String(effort.clone()),
        );
    }

    for (key, value) in &profile.extra_body {
        if RESERVED_BODY_KEYS.contains(&key.as_str()) {
            continue;
        }
        body.insert(key.clone(), value.clone());
    }

    Ok(Value::Object(body))
}

/// Deep merge `src` into `dst` without ever clobbering an existing value with null or a missing field.
///
/// - `null` in `src` is ignored.
/// - objects merge recursively.
/// - strings concatenate, except an identical repeat (a gateway resending the same metadata)
///   which is kept once.
/// - other scalars replace the old value.
pub fn deep_merge_non_null(dst: &mut Map<String, Value>, src: &Map<String, Value>) {
    for (key, value) in src {
        if value.is_null() {
            continue;
        }
        match dst.get_mut(key) {
            None => {
                dst.insert(key.clone(), value.clone());
            }
            Some(slot) => match (slot, value) {
                (Value::Object(dst_obj), Value::Object(src_obj)) => {
                    deep_merge_non_null(dst_obj, src_obj)
                }
                (Value::String(dst_str), Value::String(src_str)) => {
                    if !src_str.is_empty() && *dst_str != *src_str {
                        if dst_str.is_empty() {
                            *dst_str = src_str.clone();
                        } else {
                            dst_str.push_str(src_str);
                        }
                    }
                }
                (slot, value) => *slot = value.clone(),
            },
        }
    }
}

/// Streaming client for any gateway that speaks OpenAI-compatible Chat Completions.
pub struct OpenAiCompatProvider {
    client: reqwest::Client,
}

impl OpenAiCompatProvider {
    pub fn new() -> Result<Self, ProviderError> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| ProviderError::Http(e.to_string()))?;
        Ok(Self { client })
    }

    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatProvider {
    async fn stream_chat(
        &self,
        profile: &ModelProfile,
        messages: &[Message],
        tools: &[Value],
    ) -> Result<EventStream, ProviderError> {
        let api_key = std::env::var(&profile.api_key_env).map_err(|_| {
            ProviderError::Http(format!(
                "environment variable {} is not set",
                profile.api_key_env
            ))
        })?;
        let url = format!(
            "{}/chat/completions",
            profile.base_url.trim_end_matches('/')
        );
        let body = build_request_body(profile, messages, tools, true)?;

        let response = self
            .client
            .post(&url)
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| ProviderError::Http(e.to_string()))?;

        let status = response.status();
        if !status.is_success() {
            let detail = response.text().await.unwrap_or_default();
            return Err(ProviderError::Http(format!("HTTP {status}: {detail}")));
        }

        type State = (
            futures_util::stream::BoxStream<'static, Result<Vec<u8>, ProviderError>>,
            Option<SseAccumulator>,
            VecDeque<StreamEvent>,
            bool,
        );

        let byte_stream = response
            .bytes_stream()
            .map(|chunk| {
                chunk
                    .map(|bytes| bytes.to_vec())
                    .map_err(|e| ProviderError::Http(e.to_string()))
            })
            .boxed();

        let initial: State = (
            byte_stream,
            Some(SseAccumulator::new()),
            VecDeque::new(),
            false,
        );

        let events = stream::unfold(
            initial,
            |(mut bytes, mut acc, mut queue, mut exhausted)| async move {
                loop {
                    if let Some(event) = queue.pop_front() {
                        return Some((Ok(event), (bytes, acc, queue, exhausted)));
                    }
                    if exhausted {
                        return None;
                    }

                    match bytes.next().await {
                        Some(Ok(chunk)) => {
                            let pushed = match acc.as_mut() {
                                Some(a) => a.push_bytes(&chunk),
                                None => return None,
                            };
                            match pushed {
                                Ok(found) => queue.extend(found),
                                Err(err) => {
                                    exhausted = true;
                                    return Some((Err(err), (bytes, acc, queue, exhausted)));
                                }
                            }
                        }
                        Some(Err(err)) => {
                            exhausted = true;
                            let err = ProviderError::Http(err.to_string());
                            return Some((Err(err), (bytes, acc, queue, exhausted)));
                        }
                        None => {
                            exhausted = true;
                            if let Some(a) = acc.take() {
                                match a.finish() {
                                    Ok(message) => {
                                        queue.push_back(StreamEvent::MessageComplete(Box::new(
                                            message,
                                        )));
                                    }
                                    Err(ProviderError::IncompleteStream) => {
                                        // Cancelled or truncated stream: surface the error, commit nothing.
                                        return Some((
                                            Err(ProviderError::IncompleteStream),
                                            (bytes, acc, queue, exhausted),
                                        ));
                                    }
                                    Err(err) => {
                                        return Some((Err(err), (bytes, acc, queue, exhausted)));
                                    }
                                }
                            }
                        }
                    }
                }
            },
        );

        Ok(Box::pin(events))
    }
}

#[derive(Debug, Default)]
struct ToolCallAcc {
    id: Option<String>,
    kind: Option<String>,
    name: String,
    arguments: String,
    function_extra: Map<String, Value>,
    extra: Map<String, Value>,
}

/// Reassembles SSE `data:` events into a single assistant message.
#[derive(Debug, Default)]
pub struct SseAccumulator {
    pending: Vec<u8>,
    data_lines: Vec<String>,
    content: Option<String>,
    message_extra: Map<String, Value>,
    tool_calls: BTreeMap<usize, ToolCallAcc>,
    finish_reason: Option<String>,
    finished_emitted: bool,
    done: bool,
}

const MAX_PENDING_BYTES: usize = 8 * 1024 * 1024;

impl SseAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Feed raw bytes from the HTTP body. Partial lines (including UTF-8 sequences split
    /// across chunks) stay buffered until their terminating newline arrives.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<Vec<StreamEvent>, ProviderError> {
        self.pending.extend_from_slice(bytes);
        let mut events = Vec::new();

        while let Some(pos) = self.pending.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let text =
                std::str::from_utf8(&line).map_err(|e| ProviderError::Utf8(e.to_string()))?;
            self.handle_line(text, &mut events)?;
        }

        if self.pending.len() > MAX_PENDING_BYTES {
            return Err(ProviderError::Parse(
                "SSE line exceeds 8 MiB without a newline".to_string(),
            ));
        }

        Ok(events)
    }

    /// Flush any trailing unterminated event and return the reassembled assistant message.
    ///
    /// Only a stream that reached a `finish_reason` or `[DONE]` is committed; half-received
    /// tool calls return `IncompleteStream` instead of poisoning the session history.
    pub fn finish(mut self) -> Result<Message, ProviderError> {
        if !self.pending.is_empty() {
            let line = std::mem::take(&mut self.pending);
            let text = String::from_utf8(line).map_err(|e| ProviderError::Utf8(e.to_string()))?;
            let text = text.trim_end_matches('\r');
            let mut sink = Vec::new();
            self.handle_line(text, &mut sink)?;
            self.dispatch_event(&mut sink)?;
        }

        if !self.done && self.finish_reason.is_none() {
            return Err(ProviderError::IncompleteStream);
        }

        let mut tool_calls = Vec::with_capacity(self.tool_calls.len());
        for (index, acc) in self.tool_calls {
            let Some(id) = acc.id else {
                return Err(ProviderError::Parse(format!(
                    "tool_call at index {index} has no id"
                )));
            };
            if acc.name.is_empty() {
                return Err(ProviderError::Parse(format!(
                    "tool_call at index {index} has no function name"
                )));
            }
            tool_calls.push(ToolCall {
                id,
                kind: acc.kind.unwrap_or_else(|| "function".to_string()),
                function: FunctionCall {
                    name: acc.name,
                    arguments: acc.arguments,
                    extra: acc.function_extra,
                },
                extra: acc.extra,
            });
        }

        Ok(Message {
            role: Role::Assistant,
            content: self.content,
            tool_calls,
            tool_call_id: None,
            extra: self.message_extra,
        })
    }

    fn handle_line(&mut self, line: &str, out: &mut Vec<StreamEvent>) -> Result<(), ProviderError> {
        if line.is_empty() {
            return self.dispatch_event(out);
        }
        if line.starts_with(':') {
            // SSE comment / keep-alive.
            return Ok(());
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        if field == "data" {
            self.data_lines.push(value.to_string());
        }
        Ok(())
    }

    fn dispatch_event(&mut self, out: &mut Vec<StreamEvent>) -> Result<(), ProviderError> {
        if self.data_lines.is_empty() {
            return Ok(());
        }
        let payload = self.data_lines.join("\n");
        self.data_lines.clear();
        self.process_payload(&payload, out)
    }

    fn process_payload(
        &mut self,
        payload: &str,
        out: &mut Vec<StreamEvent>,
    ) -> Result<(), ProviderError> {
        let trimmed = payload.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            self.done = true;
            if !self.finished_emitted {
                self.finished_emitted = true;
                out.push(StreamEvent::Finished {
                    finish_reason: self.finish_reason.clone(),
                });
            }
            return Ok(());
        }

        let chunk: Value = serde_json::from_str(trimmed)
            .map_err(|e| ProviderError::Parse(format!("invalid JSON chunk: {e}")))?;

        if let Some(err) = chunk.get("error") {
            return Err(ProviderError::Parse(format!(
                "provider returned error: {err}"
            )));
        }

        let Some(choice) = chunk.get("choices").and_then(|c| c.get(0)) else {
            return Ok(());
        };

        if let Some(delta) = choice.get("delta").and_then(|d| d.as_object()) {
            self.apply_delta(delta, out);
        }

        if let Some(reason) = choice.get("finish_reason").and_then(|r| r.as_str()) {
            self.finish_reason = Some(reason.to_string());
            if !self.finished_emitted {
                self.finished_emitted = true;
                out.push(StreamEvent::Finished {
                    finish_reason: Some(reason.to_string()),
                });
            }
        }

        Ok(())
    }

    fn apply_delta(&mut self, delta: &Map<String, Value>, out: &mut Vec<StreamEvent>) {
        for (key, value) in delta {
            match key.as_str() {
                "role" => {}
                "content" => {
                    if let Some(text) = value.as_str()
                        && !text.is_empty()
                    {
                        self.content.get_or_insert_with(String::new).push_str(text);
                        out.push(StreamEvent::TextDelta(text.to_string()));
                    }
                }
                "tool_calls" => self.apply_tool_call_deltas(value, out),
                "function_call" => {}
                _ => self.merge_message_extra(key, value, out),
            }
        }
    }

    fn merge_message_extra(&mut self, key: &str, value: &Value, out: &mut Vec<StreamEvent>) {
        match value {
            Value::Null => {}
            Value::String(text) => {
                if let Some(Value::String(existing)) = self.message_extra.get_mut(key) {
                    existing.push_str(text);
                } else {
                    self.message_extra
                        .insert(key.to_string(), Value::String(text.clone()));
                }
                if key == "reasoning_content" && !text.is_empty() {
                    out.push(StreamEvent::ReasoningDelta(text.clone()));
                }
            }
            Value::Object(src) => {
                let entry = self
                    .message_extra
                    .entry(key.to_string())
                    .or_insert_with(|| Value::Object(Map::new()));
                if !entry.is_object() {
                    *entry = Value::Object(Map::new());
                }
                if let Some(dst) = entry.as_object_mut() {
                    deep_merge_non_null(dst, src);
                }
            }
            other => {
                self.message_extra.insert(key.to_string(), other.clone());
            }
        }
    }

    fn apply_tool_call_deltas(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        let Some(items) = value.as_array() else {
            return;
        };
        for item in items {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let index = obj.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let acc = self.tool_calls.entry(index).or_default();

            let mut id_delta = None;
            if let Some(id) = obj.get("id").and_then(|v| v.as_str())
                && !id.is_empty()
            {
                acc.id = Some(id.to_string());
                id_delta = Some(id.to_string());
            }
            if let Some(kind) = obj.get("type").and_then(|v| v.as_str())
                && !kind.is_empty()
            {
                acc.kind = Some(kind.to_string());
            }

            let mut name_delta = None;
            let mut args_delta = None;
            if let Some(function) = obj.get("function").and_then(|v| v.as_object()) {
                for (key, val) in function {
                    match key.as_str() {
                        "name" => {
                            if let Some(name) = val.as_str()
                                && !name.is_empty()
                            {
                                acc.name.push_str(name);
                                name_delta = Some(name.to_string());
                            }
                        }
                        "arguments" => match val {
                            Value::String(text) => {
                                if !text.is_empty() {
                                    acc.arguments.push_str(text);
                                    args_delta = Some(text.clone());
                                }
                            }
                            // A few gateways send arguments as a parsed object instead of a string.
                            Value::Object(_) | Value::Array(_) => {
                                let text = val.to_string();
                                acc.arguments.push_str(&text);
                                args_delta = Some(text);
                            }
                            _ => {}
                        },
                        "extra_content" => {
                            if let Some(src) = val.as_object() {
                                deep_merge_non_null(&mut acc.function_extra, src);
                            }
                        }
                        _ => {
                            if !val.is_null() {
                                acc.function_extra.insert(key.clone(), val.clone());
                            }
                        }
                    }
                }
            }

            for (key, val) in obj {
                if matches!(key.as_str(), "index" | "id" | "type" | "function") || val.is_null() {
                    continue;
                }
                match (acc.extra.get_mut(key), val) {
                    (Some(Value::Object(dst)), Value::Object(src)) => deep_merge_non_null(dst, src),
                    (_, Value::Object(src)) => {
                        let mut merged = Map::new();
                        deep_merge_non_null(&mut merged, src);
                        acc.extra.insert(key.clone(), Value::Object(merged));
                    }
                    (Some(Value::String(dst)), Value::String(src)) => {
                        if !src.is_empty() && dst != src {
                            dst.push_str(src);
                        }
                    }
                    _ => {
                        acc.extra.insert(key.clone(), val.clone());
                    }
                }
            }

            out.push(StreamEvent::ToolCallDelta {
                index,
                id: id_delta,
                name_delta,
                arguments_delta: args_delta,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn profile(effort: Option<&str>, extra_body: Value) -> ModelProfile {
        let extra_body = match extra_body {
            Value::Object(map) => map,
            _ => Map::new(),
        };
        ModelProfile {
            name: "unit-test".to_string(),
            base_url: "https://example.invalid/v1".to_string(),
            api_key_env: "TEST_API_KEY".to_string(),
            model: "test-model".to_string(),
            reasoning_effort: effort.map(str::to_string),
            extra_body,
            max_context_chars: 100_000,
        }
    }

    fn feed(acc: &mut SseAccumulator, raw: &str, chunk_size: usize) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        for chunk in raw.as_bytes().chunks(chunk_size.max(1)) {
            events.extend(acc.push_bytes(chunk).unwrap());
        }
        events
    }

    fn parse(raw: &str, chunk_size: usize) -> (Message, Vec<StreamEvent>) {
        let mut acc = SseAccumulator::new();
        let events = feed(&mut acc, raw, chunk_size);
        (acc.finish().unwrap(), events)
    }

    #[test]
    fn test_sse_preserves_tool_call_extra_content() {
        let raw = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"extra_content\":{\"google\":{\"thought_signature\":\"sig_abc\"}},\"function\":{\"name\":\"read_file\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"extra_content\":{\"google\":{\"thought_signature\":null}},\"function\":{\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n",
        );

        let (msg, events) = parse(raw, 7);
        assert_eq!(msg.role, Role::Assistant);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::Finished { .. }))
        );

        assert_eq!(msg.tool_calls.len(), 1);
        let tc = &msg.tool_calls[0];
        assert_eq!(tc.id, "call_1");
        assert_eq!(tc.kind, "function");
        assert_eq!(tc.function.name, "read_file");
        assert_eq!(tc.function.arguments, "{\"path\":\"a.rs\"}");
        assert_eq!(
            tc.extra
                .get("extra_content")
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(|v| v.as_str()),
            Some("sig_abc"),
            "thought_signature must survive null-bearing later frames"
        );

        // Round trip through JSONL-style serialization, then build the second-turn request.
        let serialized = serde_json::to_string(&msg).unwrap();
        let restored: Message = serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored, msg);

        let history = vec![
            Message::user("look at a.rs"),
            restored,
            Message::tool_result("call_1", "fn main() {}"),
        ];
        let body = build_request_body(&profile(None, json!({})), &history, &[], true).unwrap();
        assert_eq!(
            body.pointer("/messages/1/tool_calls/0/extra_content/google/thought_signature")
                .and_then(|v| v.as_str()),
            Some("sig_abc")
        );
        assert_eq!(
            body.pointer("/messages/2/tool_call_id")
                .and_then(|v| v.as_str()),
            Some("call_1")
        );
    }

    #[test]
    fn test_reasoning_effort_omitted_when_none() {
        let messages = vec![Message::user("hi")];
        let body = build_request_body(&profile(None, json!({})), &messages, &[], true).unwrap();
        assert!(
            body.as_object()
                .map(|o| !o.contains_key("reasoning_effort"))
                .unwrap_or(false),
            "reasoning_effort must be absent when None, got {body}"
        );

        let body =
            build_request_body(&profile(Some("high"), json!({})), &messages, &[], true).unwrap();
        assert_eq!(
            body.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("high")
        );
    }

    #[test]
    fn test_extra_body_merge_and_no_core_clobber() {
        let extra = json!({
            "temperature": 0.2,
            "top_p": 0.9,
            "model": "evil-model",
            "messages": [],
            "tools": "nope",
            "stream": false
        });
        let messages = vec![Message::user("hello")];
        let tools = vec![json!({"type": "function", "function": {"name": "read_file"}})];
        let body = build_request_body(&profile(None, extra), &messages, &tools, true).unwrap();

        assert_eq!(body.get("temperature").and_then(|v| v.as_f64()), Some(0.2));
        assert_eq!(body.get("top_p").and_then(|v| v.as_f64()), Some(0.9));
        assert_eq!(
            body.get("model").and_then(|v| v.as_str()),
            Some("test-model")
        );
        assert_eq!(body.get("stream").and_then(|v| v.as_bool()), Some(true));
        let sent_messages = body.get("messages").and_then(|v| v.as_array()).unwrap();
        assert_eq!(sent_messages.len(), 1);
        assert_eq!(
            sent_messages[0].get("content").and_then(|v| v.as_str()),
            Some("hello")
        );
        let sent_tools = body.get("tools").and_then(|v| v.as_array()).unwrap();
        assert_eq!(sent_tools.len(), 1);
    }

    #[test]
    fn test_sse_split_chunks_and_keepalive() {
        let raw = concat!(
            ": keep-alive\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"前辈\"}}]}\r\n\r\n",
            ": keep-alive\n\n",
            "data: {\"choices\":[{\"delta\":\n",
            "data: {\"content\":\"，早上好\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"想\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"一下\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"！\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );

        // Byte-by-byte feeding splits multi-byte UTF-8 sequences across chunks.
        let (msg, events) = parse(raw, 1);

        let text: String = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "前辈，早上好！");
        assert_eq!(msg.content.as_deref(), Some("前辈，早上好！"));
        assert_eq!(
            msg.extra.get("reasoning_content").and_then(|v| v.as_str()),
            Some("想一下")
        );
        assert!(msg.tool_calls.is_empty());
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, StreamEvent::Finished { .. }))
                .count(),
            1
        );

        // And with larger, uneven chunk sizes.
        let (msg_again, _) = parse(raw, 5);
        assert_eq!(msg_again, msg);
    }

    #[test]
    fn test_incomplete_stream_is_not_committed() {
        let raw = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_9\",\"type\":\"function\",\"function\":{\"name\":\"shell_exec\",\"arguments\":\"{\\\"cmd\\\":\"}}]}}]}\n\n";
        let mut acc = SseAccumulator::new();
        feed(&mut acc, raw, 16);
        assert!(matches!(acc.finish(), Err(ProviderError::IncompleteStream)));

        // A stream that carries finish_reason but no id is still rejected.
        let raw_no_id = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"x\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n";
        let mut acc = SseAccumulator::new();
        feed(&mut acc, raw_no_id, 16);
        assert!(matches!(acc.finish(), Err(ProviderError::Parse(_))));
    }
}
