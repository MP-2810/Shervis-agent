//! ReAct loop: streams one model response per step, gates every tool call through the
//! policy, asks the front end for approval when needed, and keeps the session log valid
//! (no dangling `assistant(tool_calls)` entries) on denial or cancellation.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use futures_util::StreamExt;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::policy::{PolicyDecision, PolicyEngine, SessionAllowlist};
use crate::provider::{LlmProvider, ProviderError, StreamEvent};
use crate::schema::{Message, ModelProfile, ToolCall};
use crate::session::{SessionError, SessionStore};
use crate::shell::ShellAdapter;
use crate::tools::{OutputLimiter, ToolContext, ToolRegistry};

const OUTPUT_PREVIEW_CHARS: usize = 200;
const CANCELLED_RESULT: &str = "[cancelled by user]";

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_steps: usize,
    pub keep_recent_turns: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_steps: 20,
            keep_recent_turns: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    Deny { reason: Option<String> },
    AllowForSession,
}

#[derive(Debug)]
pub struct ApprovalRequest {
    pub tool_call_id: String,
    pub tool_name: String,
    pub arguments: String,
    pub reason: String,
    /// Human-readable scope that `AllowForSession` would record; `None` means the call
    /// can never be remembered for the session (TUI must not offer `[a]`).
    pub session_allow_hint: Option<String>,
    pub respond_to: oneshot::Sender<ApprovalDecision>,
}

#[derive(Debug)]
pub enum CoreEvent {
    TurnStarted {
        step: usize,
    },
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallProposed {
        id: String,
        name: String,
        arguments: String,
    },
    ApprovalRequired(ApprovalRequest),
    ToolExecuted {
        id: String,
        name: String,
        output_preview: String,
        spilled_path: Option<PathBuf>,
        is_error: bool,
    },
    TurnCompleted {
        step: usize,
    },
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnSummary {
    pub steps_used: usize,
    pub final_text: Option<String>,
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("provider error: {0}")]
    Provider(#[from] ProviderError),
    #[error("session error: {0}")]
    Session(#[from] SessionError),
    #[error("agent turn cancelled")]
    Cancelled,
    #[error("max steps exceeded ({0})")]
    MaxStepsExceeded(usize),
}

pub struct AgentEngine {
    provider: Arc<dyn LlmProvider>,
    profile: RwLock<ModelProfile>,
    policy: Arc<PolicyEngine>,
    shell: Arc<dyn ShellAdapter>,
    limiter: Arc<OutputLimiter>,
    registry: Arc<ToolRegistry>,
    config: EngineConfig,
    session_allows: RwLock<SessionAllowlist>,
}

impl AgentEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        profile: ModelProfile,
        policy: Arc<PolicyEngine>,
        shell: Arc<dyn ShellAdapter>,
        limiter: Arc<OutputLimiter>,
        registry: Arc<ToolRegistry>,
        config: EngineConfig,
    ) -> Self {
        Self {
            provider,
            profile: RwLock::new(profile),
            policy,
            shell,
            limiter,
            registry,
            config,
            session_allows: RwLock::new(SessionAllowlist::default()),
        }
    }

    /// Snapshot of the active profile (the lock is never held across an `.await`).
    pub fn current_profile(&self) -> ModelProfile {
        match self.profile.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Switch the model used by subsequent steps/turns at runtime.
    pub fn set_profile(&self, profile: ModelProfile) {
        match self.profile.write() {
            Ok(mut guard) => *guard = profile,
            Err(poisoned) => *poisoned.into_inner() = profile,
        }
    }

    /// Forget every "allow for this session" approval (used by `/clear`).
    pub fn clear_session_allows(&self) {
        match self.session_allows.write() {
            Ok(mut guard) => guard.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
    }

    /// Run one full user request (1..=max_steps model calls).
    pub async fn run_user_turn(
        &self,
        session: &mut SessionStore,
        user_input: String,
        event_tx: mpsc::Sender<CoreEvent>,
        cancel: CancellationToken,
    ) -> Result<TurnSummary, EngineError> {
        session.append(Message::user(user_input))?;

        for step in 1..=self.config.max_steps {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let _ = event_tx.send(CoreEvent::TurnStarted { step }).await;

            // Clone a profile snapshot per step; the RwLock guard is released immediately.
            let profile = self.current_profile();
            let context = session
                .build_context_messages(profile.max_context_chars, self.config.keep_recent_turns);
            let tool_defs = self.registry.openai_tool_definitions();

            let stream_result = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(EngineError::Cancelled),
                result = self.provider.stream_chat(&profile, &context, &tool_defs) => result,
            };
            let mut stream = match stream_result {
                Ok(stream) => stream,
                Err(err) => {
                    let _ = event_tx.send(CoreEvent::Error(err.to_string())).await;
                    return Err(err.into());
                }
            };

            let mut completed: Option<Message> = None;
            let mut stream_error: Option<ProviderError> = None;
            let mut cancelled_mid_stream = false;
            loop {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        cancelled_mid_stream = true;
                        break;
                    }
                    item = stream.next() => {
                        match item {
                            None => break,
                            Some(Ok(StreamEvent::TextDelta(text))) => {
                                let _ = event_tx.send(CoreEvent::TextDelta(text)).await;
                            }
                            Some(Ok(StreamEvent::ReasoningDelta(text))) => {
                                let _ = event_tx.send(CoreEvent::ReasoningDelta(text)).await;
                            }
                            Some(Ok(StreamEvent::ToolCallDelta { .. })) => {}
                            Some(Ok(StreamEvent::Finished { .. })) => {}
                            Some(Ok(StreamEvent::MessageComplete(msg))) => {
                                completed = Some(*msg);
                            }
                            Some(Err(err)) => {
                                stream_error = Some(err);
                                break;
                            }
                        }
                    }
                }
            }

            if cancelled_mid_stream {
                // Nothing from a half-received stream is ever written to the session.
                return Err(EngineError::Cancelled);
            }
            if let Some(err) = stream_error {
                let _ = event_tx.send(CoreEvent::Error(err.to_string())).await;
                return Err(err.into());
            }
            let Some(assistant_msg) = completed else {
                let err = ProviderError::IncompleteStream;
                let _ = event_tx.send(CoreEvent::Error(err.to_string())).await;
                return Err(err.into());
            };

            session.append(assistant_msg.clone())?;

            if assistant_msg.tool_calls.is_empty() {
                let _ = event_tx.send(CoreEvent::TurnCompleted { step }).await;
                return Ok(TurnSummary {
                    steps_used: step,
                    final_text: assistant_msg.content.clone(),
                });
            }

            let calls = assistant_msg.tool_calls.clone();
            for (index, tc) in calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    Self::fill_cancelled_results(session, &calls[index..])?;
                    return Err(EngineError::Cancelled);
                }

                let _ = event_tx
                    .send(CoreEvent::ToolCallProposed {
                        id: tc.id.clone(),
                        name: tc.function.name.clone(),
                        arguments: tc.function.arguments.clone(),
                    })
                    .await;

                // `Some` means the call was blocked before execution (deny or denied approval).
                let mut blocked: Option<(String, bool)> = None;

                let decision = {
                    let allows = match self.session_allows.read() {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    self.policy.evaluate_with_session(tc, &allows)
                };
                match decision {
                    PolicyDecision::Allow => {}
                    PolicyDecision::Deny { reason } => {
                        blocked = Some((format!("Policy denied: {reason}"), true));
                    }
                    PolicyDecision::Ask { reason } => {
                        let (respond_to, response) = oneshot::channel();
                        let session_allow_hint = self
                            .policy
                            .session_allow_scope_for(tc)
                            .map(|scope| scope.display_label());
                        let request = ApprovalRequest {
                            tool_call_id: tc.id.clone(),
                            tool_name: tc.function.name.clone(),
                            arguments: tc.function.arguments.clone(),
                            reason,
                            session_allow_hint,
                            respond_to,
                        };
                        let _ = event_tx.send(CoreEvent::ApprovalRequired(request)).await;

                        let decision = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                Self::fill_cancelled_results(session, &calls[index..])?;
                                return Err(EngineError::Cancelled);
                            }
                            decision = response => decision,
                        };

                        match decision {
                            Ok(ApprovalDecision::AllowOnce) => {}
                            Ok(ApprovalDecision::AllowForSession) => {
                                // Only record a scope the policy itself considers safe; a spurious
                                // AllowForSession on an unrememberable call just runs once.
                                if let Some(scope) = self.policy.session_allow_scope_for(tc) {
                                    match self.session_allows.write() {
                                        Ok(mut guard) => guard.insert(scope),
                                        Err(poisoned) => poisoned.into_inner().insert(scope),
                                    }
                                }
                            }
                            Ok(ApprovalDecision::Deny { reason }) => {
                                let detail = reason.unwrap_or_else(|| "denied".to_string());
                                blocked =
                                    Some((format!("User denied tool execution: {detail}"), true));
                            }
                            // Front end dropped the responder: treat as a denial.
                            Err(_) => {
                                blocked =
                                    Some(("User denied tool execution: denied".to_string(), true));
                            }
                        }
                    }
                }

                let (content, is_error, spilled_path) = match blocked {
                    Some((content, is_error)) => (content, is_error, None),
                    None => {
                        match serde_json::from_str::<serde_json::Value>(&tc.function.arguments) {
                            Err(err) => (
                                format!("Tool error: invalid arguments json: {err}"),
                                true,
                                None,
                            ),
                            Ok(args) => {
                                let ctx = ToolContext {
                                    tool_call_id: tc.id.clone(),
                                    policy: self.policy.clone(),
                                    shell: self.shell.clone(),
                                    limiter: self.limiter.clone(),
                                    cancel: cancel.clone(),
                                };
                                let result = tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => {
                                        Self::fill_cancelled_results(session, &calls[index..])?;
                                        return Err(EngineError::Cancelled);
                                    }
                                    result = self.registry.execute(&tc.function.name, &ctx, args) => result,
                                };
                                match result {
                                    Ok(output) => {
                                        (output.content, output.is_error, output.spilled_path)
                                    }
                                    Err(err) => (format!("Tool error: {err}"), true, None),
                                }
                            }
                        }
                    }
                };

                self.record_tool_result(
                    session,
                    &event_tx,
                    &tc.id,
                    &tc.function.name,
                    content,
                    is_error,
                    spilled_path,
                )
                .await?;

                if cancel.is_cancelled() {
                    Self::fill_cancelled_results(session, &calls[index + 1..])?;
                    return Err(EngineError::Cancelled);
                }
            }
        }

        Err(EngineError::MaxStepsExceeded(self.config.max_steps))
    }

    /// Append `[cancelled by user]` tool results for every call that never got one, so the
    /// session never contains an `assistant(tool_calls)` with a missing `tool(tool_call_id)`.
    fn fill_cancelled_results(
        session: &mut SessionStore,
        remaining: &[ToolCall],
    ) -> Result<(), EngineError> {
        for tc in remaining {
            session.append(Message::tool_result(&tc.id, CANCELLED_RESULT))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_tool_result(
        &self,
        session: &mut SessionStore,
        event_tx: &mpsc::Sender<CoreEvent>,
        id: &str,
        name: &str,
        content: String,
        is_error: bool,
        spilled_path: Option<PathBuf>,
    ) -> Result<(), EngineError> {
        let preview = preview_chars(&content, OUTPUT_PREVIEW_CHARS);
        session.append(Message::tool_result(id, content))?;
        let _ = event_tx
            .send(CoreEvent::ToolExecuted {
                id: id.to_string(),
                name: name.to_string(),
                output_preview: preview,
                spilled_path,
                is_error,
            })
            .await;
        Ok(())
    }
}

fn preview_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::EventStream;
    use crate::schema::{FunctionCall, ModelProfile, Role, ToolCall};
    use async_trait::async_trait;
    use serde_json::{Map, Value, json};
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Mutex;

    /// Canned provider: pops one scripted response per call, then repeats `fallback`.
    struct MockProvider {
        responses: Mutex<VecDeque<Vec<StreamEvent>>>,
        fallback: Vec<StreamEvent>,
        captured: Mutex<Vec<Vec<Message>>>,
        seen_profiles: Mutex<Vec<ModelProfile>>,
    }

    impl MockProvider {
        fn scripted(responses: Vec<Vec<StreamEvent>>) -> Arc<Self> {
            let fallback = responses.last().cloned().unwrap_or_default();
            Arc::new(Self {
                responses: Mutex::new(responses.into()),
                fallback,
                captured: Mutex::new(Vec::new()),
                seen_profiles: Mutex::new(Vec::new()),
            })
        }

        fn captured(&self) -> Vec<Vec<Message>> {
            self.captured.lock().unwrap().clone()
        }

        fn captured_profiles(&self) -> Vec<ModelProfile> {
            self.seen_profiles.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl LlmProvider for MockProvider {
        async fn stream_chat(
            &self,
            profile: &ModelProfile,
            messages: &[Message],
            _tools: &[Value],
        ) -> Result<EventStream, ProviderError> {
            self.captured.lock().unwrap().push(messages.to_vec());
            self.seen_profiles.lock().unwrap().push(profile.clone());
            let script = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| self.fallback.clone());
            Ok(Box::pin(futures_util::stream::iter(
                script.into_iter().map(Ok),
            )))
        }
    }

    fn profile() -> ModelProfile {
        ModelProfile {
            name: "mock".to_string(),
            base_url: "http://invalid.local".to_string(),
            api_key_env: "MOCK_KEY".to_string(),
            model: "mock-model".to_string(),
            reasoning_effort: None,
            extra_body: Map::new(),
            max_context_chars: 100_000,
        }
    }

    fn engine_with(root: &Path, provider: Arc<dyn LlmProvider>, max_steps: usize) -> AgentEngine {
        AgentEngine::new(
            provider,
            profile(),
            Arc::new(PolicyEngine::new(root).unwrap()),
            Arc::new(crate::shell::NativeShellAdapter),
            Arc::new(OutputLimiter::with_defaults(root.to_path_buf())),
            Arc::new(ToolRegistry::with_builtins()),
            EngineConfig {
                max_steps,
                keep_recent_turns: 3,
            },
        )
    }

    fn make_tc(id: &str, name: &str, args: Value, sig: Option<&str>) -> ToolCall {
        let mut extra = Map::new();
        if let Some(sig) = sig {
            extra.insert(
                "extra_content".to_string(),
                json!({"google": {"thought_signature": sig}}),
            );
        }
        ToolCall {
            id: id.to_string(),
            kind: "function".to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: args.to_string(),
                extra: Map::new(),
            },
            extra,
        }
    }

    fn completion(msg: Message) -> Vec<StreamEvent> {
        vec![StreamEvent::MessageComplete(Box::new(msg))]
    }

    #[tokio::test]
    async fn test_engine_multi_turn_tool_loop_preserves_metadata_on_turn2() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "hello from file\n").unwrap();

        let provider = MockProvider::scripted(vec![
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "call_1",
                    "read_file",
                    json!({"path": "a.txt"}),
                    Some("sig_t1"),
                )],
            )),
            vec![
                StreamEvent::TextDelta("done".to_string()),
                StreamEvent::MessageComplete(Box::new(Message::assistant(
                    Some("done".to_string()),
                    vec![],
                ))),
            ],
        ]);
        let engine = engine_with(tmp.path(), provider.clone(), 5);

        let (tx, _rx) = mpsc::channel(256);
        let mut session = SessionStore::in_memory(None);
        let summary = engine
            .run_user_turn(
                &mut session,
                "please read a.txt".to_string(),
                tx,
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(summary.steps_used, 2);
        assert_eq!(summary.final_text.as_deref(), Some("done"));

        let captured = provider.captured();
        assert_eq!(captured.len(), 2);
        let turn2 = &captured[1];

        let assistant = turn2
            .iter()
            .find(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
            .expect("turn 2 must replay the assistant tool_call message");
        assert_eq!(
            assistant.tool_calls[0]
                .extra
                .get("extra_content")
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(|v| v.as_str()),
            Some("sig_t1"),
            "thought_signature must survive into the second request"
        );
        let tool_msg = turn2
            .iter()
            .find(|m| m.role == Role::Tool)
            .expect("turn 2 must include the tool result");
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_1"));
        assert!(
            tool_msg
                .content
                .as_deref()
                .unwrap_or("")
                .contains("hello from file")
        );

        // session log ends with the final assistant answer
        assert_eq!(session.messages().len(), 4);
        assert_eq!(
            session.messages().last().unwrap().content.as_deref(),
            Some("done")
        );
    }

    async fn run_with_approval(
        engine: &AgentEngine,
        session: &mut SessionStore,
        reply: ApprovalDecision,
    ) -> (Result<TurnSummary, EngineError>, usize) {
        let (tx, mut rx) = mpsc::channel(256);
        let driver = async {
            let mut approvals = 0usize;
            while let Some(event) = rx.recv().await {
                if let CoreEvent::ApprovalRequired(req) = event {
                    approvals += 1;
                    let _ = req.respond_to.send(reply.clone());
                }
            }
            approvals
        };
        let turn = engine.run_user_turn(
            session,
            "write a file".to_string(),
            tx,
            CancellationToken::new(),
        );
        let (result, approvals) = tokio::join!(turn, driver);
        (result, approvals)
    }

    #[tokio::test]
    async fn test_engine_approval_allow_and_deny_flow() {
        // --- deny ---
        let deny_root = tempfile::tempdir().unwrap();
        let deny_provider = MockProvider::scripted(vec![
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "w1",
                    "write_file",
                    json!({"path": "denied.txt", "content": "nope"}),
                    None,
                )],
            )),
            completion(Message::assistant(Some("understood".to_string()), vec![])),
        ]);
        let deny_engine = engine_with(deny_root.path(), deny_provider.clone(), 5);
        let mut deny_session = SessionStore::in_memory(None);
        let (result, approvals) = run_with_approval(
            &deny_engine,
            &mut deny_session,
            ApprovalDecision::Deny {
                reason: Some("not now".to_string()),
            },
        )
        .await;
        assert_eq!(approvals, 1);
        assert_eq!(result.unwrap().steps_used, 2);
        assert!(!deny_root.path().join("denied.txt").exists());
        let turn2 = &deny_provider.captured()[1];
        let tool_msg = turn2.iter().find(|m| m.role == Role::Tool).unwrap();
        assert!(
            tool_msg
                .content
                .as_deref()
                .unwrap_or("")
                .contains("User denied tool execution: not now")
        );

        // --- allow once ---
        let allow_root = tempfile::tempdir().unwrap();
        let allow_provider = MockProvider::scripted(vec![
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "w2",
                    "write_file",
                    json!({"path": "allowed.txt", "content": "hello"}),
                    None,
                )],
            )),
            completion(Message::assistant(Some("written".to_string()), vec![])),
        ]);
        let allow_engine = engine_with(allow_root.path(), allow_provider.clone(), 5);
        let mut allow_session = SessionStore::in_memory(None);
        let (result, approvals) = run_with_approval(
            &allow_engine,
            &mut allow_session,
            ApprovalDecision::AllowOnce,
        )
        .await;
        assert_eq!(approvals, 1);
        assert_eq!(result.unwrap().steps_used, 2);
        assert_eq!(
            std::fs::read_to_string(allow_root.path().join("allowed.txt")).unwrap(),
            "hello"
        );
    }

    #[tokio::test]
    async fn test_engine_max_steps_stops_infinite_tool_loop() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "x").unwrap();
        let provider = MockProvider::scripted(vec![completion(Message::assistant(
            None,
            vec![make_tc("loop", "read_file", json!({"path": "a.txt"}), None)],
        ))]);
        let engine = engine_with(tmp.path(), provider.clone(), 3);

        let (tx, _rx) = mpsc::channel(256);
        let mut session = SessionStore::in_memory(None);
        let err = engine
            .run_user_turn(&mut session, "go".to_string(), tx, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(
            matches!(err, EngineError::MaxStepsExceeded(3)),
            "got {err:?}"
        );
        assert_eq!(provider.captured().len(), 3);
        // every assistant(tool_calls) got its tool reply
        let assistant_calls = session
            .messages()
            .iter()
            .filter(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
            .count();
        let tool_replies = session
            .messages()
            .iter()
            .filter(|m| m.role == Role::Tool)
            .count();
        assert_eq!(assistant_calls, 3);
        assert_eq!(tool_replies, 3);
    }

    #[tokio::test]
    async fn test_engine_cancellation_during_approval_keeps_tool_pairs_valid() {
        let tmp = tempfile::tempdir().unwrap();
        let provider = MockProvider::scripted(vec![completion(Message::assistant(
            None,
            vec![
                make_tc(
                    "w1",
                    "write_file",
                    json!({"path": "w1.txt", "content": "a"}),
                    None,
                ),
                make_tc(
                    "w2",
                    "write_file",
                    json!({"path": "w2.txt", "content": "b"}),
                    None,
                ),
            ],
        ))]);
        let engine = engine_with(tmp.path(), provider, 5);

        let (tx, mut rx) = mpsc::channel(256);
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        let driver = async {
            let mut approvals = 0usize;
            while let Some(event) = rx.recv().await {
                if let CoreEvent::ApprovalRequired(req) = event {
                    approvals += 1;
                    assert_eq!(req.tool_call_id, "w1");
                    token.cancel();
                    drop(req);
                }
            }
            approvals
        };
        let mut session = SessionStore::in_memory(None);
        let turn = engine.run_user_turn(&mut session, "write two files".to_string(), tx, cancel);
        let (result, approvals) = tokio::join!(turn, driver);

        assert_eq!(approvals, 1);
        assert!(
            matches!(result, Err(EngineError::Cancelled)),
            "got {result:?}"
        );
        assert!(!tmp.path().join("w1.txt").exists());
        assert!(!tmp.path().join("w2.txt").exists());

        let msgs = session.messages();
        let assistant = msgs
            .iter()
            .find(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
            .unwrap();
        assert_eq!(assistant.tool_calls.len(), 2);
        let tool_msgs: Vec<&Message> = msgs.iter().filter(|m| m.role == Role::Tool).collect();
        assert_eq!(tool_msgs.len(), 2);
        for (tc, tool_msg) in assistant.tool_calls.iter().zip(tool_msgs.iter()) {
            assert_eq!(tool_msg.tool_call_id.as_deref(), Some(tc.id.as_str()));
            assert_eq!(tool_msg.content.as_deref(), Some("[cancelled by user]"));
        }
    }

    /// Drive one `run_user_turn`, replying to approval requests from `decisions` in order.
    /// Returns the turn result plus the `session_allow_hint` of every approval asked for.
    async fn run_turn_collect_approvals(
        engine: &AgentEngine,
        session: &mut SessionStore,
        input: &str,
        decisions: Vec<ApprovalDecision>,
    ) -> (Result<TurnSummary, EngineError>, Vec<Option<String>>) {
        let (tx, mut rx) = mpsc::channel(256);
        let driver = async {
            let mut queue: VecDeque<ApprovalDecision> = decisions.into();
            let mut hints = Vec::new();
            while let Some(event) = rx.recv().await {
                if let CoreEvent::ApprovalRequired(req) = event {
                    hints.push(req.session_allow_hint.clone());
                    let reply = queue.pop_front().unwrap_or(ApprovalDecision::Deny {
                        reason: Some("unexpected approval request".to_string()),
                    });
                    let _ = req.respond_to.send(reply);
                }
            }
            hints
        };
        let turn = engine.run_user_turn(session, input.to_string(), tx, CancellationToken::new());
        let (result, hints) = tokio::join!(turn, driver);
        (result, hints)
    }

    #[tokio::test]
    async fn test_engine_allow_for_session_skips_second_prompt_and_clears() {
        let tmp = tempfile::tempdir().unwrap();
        let provider = MockProvider::scripted(vec![
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "w1",
                    "write_file",
                    json!({"path": "a.txt", "content": "one"}),
                    None,
                )],
            )),
            completion(Message::assistant(
                Some("first written".to_string()),
                vec![],
            )),
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "w2",
                    "write_file",
                    json!({"path": "b.txt", "content": "two"}),
                    None,
                )],
            )),
            completion(Message::assistant(
                Some("second written".to_string()),
                vec![],
            )),
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "w3",
                    "write_file",
                    json!({"path": "c.txt", "content": "three"}),
                    None,
                )],
            )),
            completion(Message::assistant(
                Some("third written".to_string()),
                vec![],
            )),
        ]);
        let engine = engine_with(tmp.path(), provider, 5);
        let mut session = SessionStore::in_memory(None);

        // first write: prompted once, user chooses "allow for session"
        let (result, hints) = run_turn_collect_approvals(
            &engine,
            &mut session,
            "write a",
            vec![ApprovalDecision::AllowForSession],
        )
        .await;
        assert_eq!(hints, vec![Some("tool: write_file".to_string())]);
        assert_eq!(result.unwrap().steps_used, 2);
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("a.txt")).unwrap(),
            "one"
        );

        // second write: no approval prompt at all
        let (result, hints) =
            run_turn_collect_approvals(&engine, &mut session, "write b", vec![]).await;
        assert!(
            hints.is_empty(),
            "expected no approval prompt, got {hints:?}"
        );
        assert_eq!(result.unwrap().steps_used, 2);
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("b.txt")).unwrap(),
            "two"
        );

        // after clearing the session allowlist the prompt comes back
        engine.clear_session_allows();
        let (result, hints) = run_turn_collect_approvals(
            &engine,
            &mut session,
            "write c",
            vec![ApprovalDecision::AllowOnce],
        )
        .await;
        assert_eq!(hints.len(), 1);
        assert_eq!(result.unwrap().steps_used, 2);
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("c.txt")).unwrap(),
            "three"
        );
    }

    #[tokio::test]
    async fn test_engine_set_profile_switches_model_at_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "hello").unwrap();
        let provider = MockProvider::scripted(vec![
            completion(Message::assistant(
                None,
                vec![make_tc(
                    "call_1",
                    "read_file",
                    json!({"path": "a.txt"}),
                    Some("sig_profile"),
                )],
            )),
            completion(Message::assistant(Some("done A".to_string()), vec![])),
            completion(Message::assistant(Some("done B".to_string()), vec![])),
        ]);
        let engine = engine_with(tmp.path(), provider.clone(), 5);
        assert_eq!(engine.current_profile().name, "mock");

        let mut session = SessionStore::in_memory(None);
        let (result, _) = run_turn_collect_approvals(&engine, &mut session, "read", vec![]).await;
        assert_eq!(result.unwrap().steps_used, 2);

        let mut profile_b = engine.current_profile();
        profile_b.name = "profile-b".to_string();
        profile_b.model = "model-b".to_string();
        profile_b.reasoning_effort = Some("high".to_string());
        engine.set_profile(profile_b);
        assert_eq!(engine.current_profile().model, "model-b");

        let (result, _) = run_turn_collect_approvals(&engine, &mut session, "again", vec![]).await;
        assert_eq!(result.unwrap().steps_used, 1);

        let profiles = provider.captured_profiles();
        assert_eq!(profiles.len(), 3);
        assert_eq!(profiles[0].model, "mock-model");
        assert_eq!(profiles[1].model, "mock-model");
        assert_eq!(profiles[2].name, "profile-b");
        assert_eq!(profiles[2].model, "model-b");
        assert_eq!(profiles[2].reasoning_effort.as_deref(), Some("high"));

        // the earlier thought_signature is still replayed after the switch
        let captured = provider.captured();
        let third = &captured[2];
        let assistant = third
            .iter()
            .find(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
            .expect("replayed history must include the tool_call assistant message");
        assert_eq!(
            assistant.tool_calls[0]
                .extra
                .get("extra_content")
                .and_then(|v| v.pointer("/google/thought_signature"))
                .and_then(|v| v.as_str()),
            Some("sig_profile")
        );
    }
}
