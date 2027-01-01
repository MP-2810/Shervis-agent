//! TUI state machine: transcript, UTF-8 safe input buffer, async engine driver with
//! approval handshake, plus the headless (non-interactive) driver.

use std::path::PathBuf;
use std::sync::Arc;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use agent_core::engine::{
    AgentEngine, ApprovalDecision, ApprovalRequest, CoreEvent, EngineError, TurnSummary,
};
use agent_core::session::SessionStore;

/// A finished (or failed) turn handed back from the spawned task.
pub type TurnResult = (SessionStore, Result<TurnSummary, EngineError>);

pub const SCROLL_PAGE_LINES: usize = 10;

#[derive(Debug)]
pub enum EngineEvent {
    Core(CoreEvent),
    Done(TurnResult),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppState {
    Idle,
    Running { step: usize },
    Approval,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppAction {
    None,
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptEntry {
    User(String),
    Assistant(String),
    Reasoning(String),
    Tool {
        name: String,
        summary: String,
        is_error: bool,
        spilled: Option<PathBuf>,
    },
    Error(String),
    Info(String),
}

/// Single-line (or newline-containing) editor buffer with a cursor counted in `char`s,
/// never raw bytes: inserting/removing multibyte text stays on UTF-8 boundaries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputBuffer {
    text: String,
    cursor_char: usize,
}

impl InputBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    pub fn cursor_char(&self) -> usize {
        self.cursor_char
    }

    /// Byte offset of the cursor, always on a char boundary.
    pub fn cursor_byte(&self) -> usize {
        self.byte_index(self.cursor_char)
    }

    fn byte_index(&self, char_index: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_index)
            .map(|(byte, _)| byte)
            .unwrap_or(self.text.len())
    }

    pub fn insert_char(&mut self, ch: char) {
        let byte = self.cursor_byte();
        self.text.insert(byte, ch);
        self.cursor_char += 1;
    }

    pub fn insert_str(&mut self, s: &str) {
        let byte = self.cursor_byte();
        self.text.insert_str(byte, s);
        self.cursor_char += s.chars().count();
    }

    pub fn backspace(&mut self) {
        if self.cursor_char == 0 {
            return;
        }
        let prev_byte = self.byte_index(self.cursor_char - 1);
        let cur_byte = self.cursor_byte();
        self.text.replace_range(prev_byte..cur_byte, "");
        self.cursor_char -= 1;
    }

    pub fn delete(&mut self) {
        let len = self.char_len();
        if self.cursor_char >= len {
            return;
        }
        let cur_byte = self.cursor_byte();
        let next_byte = self.byte_index(self.cursor_char + 1);
        self.text.replace_range(cur_byte..next_byte, "");
    }

    pub fn move_left(&mut self) {
        self.cursor_char = self.cursor_char.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        let len = self.char_len();
        if self.cursor_char < len {
            self.cursor_char += 1;
        }
    }

    pub fn move_home(&mut self) {
        self.cursor_char = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor_char = self.char_len();
    }

    pub fn take(&mut self) -> String {
        self.cursor_char = 0;
        std::mem::take(&mut self.text)
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor_char = 0;
    }
}

pub struct App {
    pub engine: Arc<AgentEngine>,
    pub session: Option<SessionStore>,
    pub model_name: String,
    pub workspace: PathBuf,
    pub input: InputBuffer,
    pub entries: Vec<TranscriptEntry>,
    /// Lines scrolled up from the bottom; 0 means follow the tail.
    pub scroll_offset: usize,
    pub auto_scroll: bool,
    pub state: AppState,
    pub pending_approval: Option<ApprovalRequest>,
    pub should_quit: bool,
    current_step: usize,
    cancel: Option<CancellationToken>,
    core_rx: Option<mpsc::Receiver<CoreEvent>>,
    done_rx: Option<oneshot::Receiver<TurnResult>>,
    assistant_entry: Option<usize>,
    reasoning_entry: Option<usize>,
}

impl App {
    pub fn new(
        engine: Arc<AgentEngine>,
        session: SessionStore,
        model_name: String,
        workspace: PathBuf,
    ) -> Self {
        Self {
            engine,
            session: Some(session),
            model_name,
            workspace,
            input: InputBuffer::new(),
            entries: Vec::new(),
            scroll_offset: 0,
            auto_scroll: true,
            state: AppState::Idle,
            pending_approval: None,
            should_quit: false,
            current_step: 0,
            cancel: None,
            core_rx: None,
            done_rx: None,
            assistant_entry: None,
            reasoning_entry: None,
        }
    }

    pub fn status_text(&self) -> String {
        match &self.state {
            AppState::Idle => "IDLE".to_string(),
            AppState::Running { step } => format!("RUNNING step {step}"),
            AppState::Approval => "APPROVAL".to_string(),
        }
    }

    /// Kick off one user turn: move the session into a spawned task and stream events back.
    pub fn start_turn(&mut self, input: String) {
        if !matches!(self.state, AppState::Idle) {
            return;
        }
        let Some(mut session) = self.session.take() else {
            return;
        };
        self.entries.push(TranscriptEntry::User(input.clone()));

        let engine = self.engine.clone();
        let (event_tx, event_rx) = mpsc::channel(256);
        let (done_tx, done_rx) = oneshot::channel();
        let cancel = CancellationToken::new();

        self.core_rx = Some(event_rx);
        self.done_rx = Some(done_rx);
        self.cancel = Some(cancel.clone());
        self.current_step = 0;
        self.state = AppState::Running { step: 0 };
        self.assistant_entry = None;
        self.reasoning_entry = None;
        self.scroll_offset = 0;
        self.auto_scroll = true;

        tokio::spawn(async move {
            let result = engine
                .run_user_turn(&mut session, input, event_tx, cancel)
                .await;
            let _ = done_tx.send((session, result));
        });
    }

    pub fn handle_core_event(&mut self, event: CoreEvent) {
        match event {
            CoreEvent::TurnStarted { step } => {
                self.current_step = step;
                self.state = AppState::Running { step };
                self.assistant_entry = None;
                self.reasoning_entry = None;
            }
            CoreEvent::TextDelta(text) => match self.assistant_entry {
                Some(index)
                    if matches!(self.entries.get(index), Some(TranscriptEntry::Assistant(_))) =>
                {
                    if let Some(TranscriptEntry::Assistant(buf)) = self.entries.get_mut(index) {
                        buf.push_str(&text);
                    }
                }
                _ => {
                    self.entries.push(TranscriptEntry::Assistant(text));
                    self.assistant_entry = Some(self.entries.len() - 1);
                }
            },
            CoreEvent::ReasoningDelta(text) => match self.reasoning_entry {
                Some(index)
                    if matches!(self.entries.get(index), Some(TranscriptEntry::Reasoning(_))) =>
                {
                    if let Some(TranscriptEntry::Reasoning(buf)) = self.entries.get_mut(index) {
                        buf.push_str(&text);
                    }
                }
                _ => {
                    self.entries.push(TranscriptEntry::Reasoning(text));
                    self.reasoning_entry = Some(self.entries.len() - 1);
                }
            },
            CoreEvent::ToolCallProposed {
                id: _,
                name,
                arguments,
            } => {
                self.entries.push(TranscriptEntry::Tool {
                    name,
                    summary: truncate_chars(&arguments, 120),
                    is_error: false,
                    spilled: None,
                });
            }
            CoreEvent::ApprovalRequired(request) => {
                self.pending_approval = Some(request);
                self.state = AppState::Approval;
            }
            CoreEvent::ToolExecuted {
                id: _,
                name,
                output_preview,
                spilled_path,
                is_error,
            } => {
                self.entries.push(TranscriptEntry::Tool {
                    name,
                    summary: truncate_chars(&output_preview, 200),
                    is_error,
                    spilled: spilled_path,
                });
            }
            CoreEvent::TurnCompleted { .. } => {}
            CoreEvent::Error(message) => {
                self.entries.push(TranscriptEntry::Error(message));
            }
        }
    }

    fn respond_approval(&mut self, decision: ApprovalDecision) {
        if let Some(request) = self.pending_approval.take() {
            let _ = request.respond_to.send(decision);
        }
        if matches!(self.state, AppState::Approval) {
            self.state = AppState::Running {
                step: self.current_step,
            };
        }
    }

    pub fn cancel_current(&mut self) {
        if let Some(token) = &self.cancel {
            token.cancel();
        }
        // Dropping a pending request also lets the engine's cancel branch take over.
        self.pending_approval = None;
        if matches!(self.state, AppState::Approval) {
            self.state = AppState::Running {
                step: self.current_step,
            };
        }
    }

    pub fn scroll_up(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_add(lines);
        self.auto_scroll = false;
    }

    pub fn scroll_down(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        if self.scroll_offset == 0 {
            self.auto_scroll = true;
        }
    }

    fn submit_input(&mut self) {
        if self.input.is_empty() {
            return;
        }
        let command = self.input.text().trim().to_string();
        if command.is_empty() {
            return;
        }
        if command == "/quit" || command == "/exit" {
            self.input.clear();
            self.should_quit = true;
            return;
        }
        let text = self.input.take();
        self.start_turn(text);
    }

    /// Handle one key press. Returns whether the TUI should quit.
    pub fn handle_key(&mut self, key: KeyEvent) -> AppAction {
        if key.kind != KeyEventKind::Press {
            return AppAction::None;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        // Scrolling works in every state.
        match key.code {
            KeyCode::PageUp => {
                self.scroll_up(SCROLL_PAGE_LINES);
                return AppAction::None;
            }
            KeyCode::PageDown => {
                self.scroll_down(SCROLL_PAGE_LINES);
                return AppAction::None;
            }
            _ => {}
        }

        // Approval modal has the highest priority.
        if self.pending_approval.is_some() {
            match key.code {
                KeyCode::Char('c') if ctrl => self.cancel_current(),
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    self.respond_approval(ApprovalDecision::AllowOnce)
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.respond_approval(ApprovalDecision::Deny { reason: None })
                }
                _ => {}
            }
            return AppAction::None;
        }

        match &self.state {
            AppState::Idle => match key.code {
                KeyCode::Char('c') | KeyCode::Char('q') if ctrl => {
                    self.should_quit = true;
                    AppAction::Quit
                }
                KeyCode::Enter if shift || alt => {
                    self.input.insert_str("\n");
                    AppAction::None
                }
                KeyCode::Enter => {
                    self.submit_input();
                    AppAction::None
                }
                KeyCode::Char('\n') | KeyCode::Char('\r') => {
                    self.input.insert_str("\n");
                    AppAction::None
                }
                KeyCode::Char(ch) if !ctrl => {
                    self.input.insert_char(ch);
                    AppAction::None
                }
                KeyCode::Backspace => {
                    self.input.backspace();
                    AppAction::None
                }
                KeyCode::Delete => {
                    self.input.delete();
                    AppAction::None
                }
                KeyCode::Left => {
                    self.input.move_left();
                    AppAction::None
                }
                KeyCode::Right => {
                    self.input.move_right();
                    AppAction::None
                }
                KeyCode::Home => {
                    self.input.move_home();
                    AppAction::None
                }
                KeyCode::End => {
                    self.input.move_end();
                    AppAction::None
                }
                _ => AppAction::None,
            },
            AppState::Running { .. } | AppState::Approval => match key.code {
                KeyCode::Esc => {
                    self.cancel_current();
                    AppAction::None
                }
                KeyCode::Char('c') if ctrl => {
                    self.cancel_current();
                    AppAction::None
                }
                KeyCode::Up => {
                    self.scroll_up(1);
                    AppAction::None
                }
                KeyCode::Down => {
                    self.scroll_down(1);
                    AppAction::None
                }
                _ => AppAction::None,
            },
        }
    }

    /// Mouse wheel scrolling: positive means wheel up.
    pub fn handle_mouse_scroll(&mut self, delta_lines: i32) {
        if delta_lines > 0 {
            self.scroll_up(delta_lines as usize);
        } else if delta_lines < 0 {
            self.scroll_down(delta_lines.unsigned_abs() as usize);
        }
    }

    /// Wait for the next engine-side event (streamed `CoreEvent` or the finished turn).
    pub async fn next_engine_event(&mut self) -> EngineEvent {
        enum Step {
            Event(EngineEvent),
            CoreClosed,
            DoneClosed,
        }
        loop {
            let step = {
                let Self {
                    core_rx, done_rx, ..
                } = self;
                match (core_rx.as_mut(), done_rx.as_mut()) {
                    (Some(core), Some(done)) => tokio::select! {
                        event = core.recv() => match event {
                            Some(event) => Step::Event(EngineEvent::Core(event)),
                            None => Step::CoreClosed,
                        },
                        result = done => match result {
                            Ok(turn) => Step::Event(EngineEvent::Done(turn)),
                            Err(_) => Step::DoneClosed,
                        },
                    },
                    (Some(core), None) => match core.recv().await {
                        Some(event) => Step::Event(EngineEvent::Core(event)),
                        None => Step::CoreClosed,
                    },
                    (None, Some(done)) => match done.await {
                        Ok(turn) => Step::Event(EngineEvent::Done(turn)),
                        Err(_) => Step::DoneClosed,
                    },
                    (None, None) => std::future::pending().await,
                }
            };
            match step {
                Step::Event(event) => return event,
                Step::CoreClosed => self.core_rx = None,
                Step::DoneClosed => self.done_rx = None,
            }
        }
    }

    /// Bring the session back and settle state after the spawned turn task finished.
    pub fn complete_turn(&mut self, result: TurnResult) {
        // Flush events that were queued before the task ended.
        let mut pending = Vec::new();
        if let Some(rx) = self.core_rx.as_mut() {
            while let Ok(event) = rx.try_recv() {
                pending.push(event);
            }
        }
        for event in pending {
            self.handle_core_event(event);
        }
        let (session, outcome) = result;
        self.session = Some(session);
        self.core_rx = None;
        self.done_rx = None;
        self.cancel = None;
        self.pending_approval = None;
        self.state = AppState::Idle;
        match outcome {
            Ok(_summary) => {}
            Err(EngineError::Cancelled) => {
                self.entries
                    .push(TranscriptEntry::Info("turn cancelled".to_string()));
            }
            Err(err) => {
                self.entries.push(TranscriptEntry::Error(err.to_string()));
            }
        }
    }
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Headless single turn: stream text to `out`, auto-deny every approval request.
pub async fn run_headless_turn(
    engine: Arc<AgentEngine>,
    session: SessionStore,
    prompt: String,
    out: &mut dyn std::io::Write,
) -> TurnResult {
    let (event_tx, mut event_rx) = mpsc::channel::<CoreEvent>(256);
    let (done_tx, mut done_rx) = oneshot::channel::<TurnResult>();
    let cancel = CancellationToken::new();

    let handle = tokio::spawn(async move {
        let mut session = session;
        let result = engine
            .run_user_turn(&mut session, prompt, event_tx, cancel)
            .await;
        let _ = done_tx.send((session, result));
    });

    let mut finished: Option<TurnResult> = None;
    loop {
        tokio::select! {
            event = event_rx.recv() => {
                match event {
                    Some(event) => handle_headless_event(event, out),
                    None => break,
                }
            }
            result = &mut done_rx => {
                finished = result.ok();
                break;
            }
        }
    }

    let outcome = match finished {
        Some(pair) => pair,
        None => match done_rx.await {
            Ok(pair) => pair,
            Err(_) => (SessionStore::in_memory(None), Err(EngineError::Cancelled)),
        },
    };
    // The turn may finish before every queued event has been drained.
    while let Ok(event) = event_rx.try_recv() {
        handle_headless_event(event, out);
    }
    let _ = handle.await;
    outcome
}

fn handle_headless_event(event: CoreEvent, out: &mut dyn std::io::Write) {
    match event {
        CoreEvent::TextDelta(text) => {
            let _ = out.write_all(text.as_bytes());
            let _ = out.flush();
        }
        CoreEvent::ApprovalRequired(request) => {
            let _ = request.respond_to.send(ApprovalDecision::Deny {
                reason: Some("headless mode auto-denies approval requests".to_string()),
            });
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_core::engine::{AgentEngine, EngineConfig};
    use agent_core::policy::PolicyEngine;
    use agent_core::provider::{EventStream, LlmProvider, ProviderError, StreamEvent};
    use agent_core::schema::{FunctionCall, Message, ModelProfile, Role, ToolCall};
    use agent_core::shell::NativeShellAdapter;
    use agent_core::tools::{OutputLimiter, ToolRegistry};
    use async_trait::async_trait;
    use serde_json::{Map, Value, json};
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Mutex;

    struct MockProvider {
        script: Mutex<VecDeque<Vec<StreamEvent>>>,
    }

    impl MockProvider {
        fn new(script: Vec<Vec<StreamEvent>>) -> Self {
            Self {
                script: Mutex::new(script.into()),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for MockProvider {
        async fn stream_chat(
            &self,
            _profile: &ModelProfile,
            _messages: &[Message],
            _tools: &[Value],
        ) -> Result<EventStream, ProviderError> {
            let events = self.script.lock().unwrap().pop_front().unwrap_or_default();
            Ok(Box::pin(futures_util::stream::iter(
                events.into_iter().map(Ok),
            )))
        }
    }

    fn mock_engine(root: &Path, script: Vec<Vec<StreamEvent>>) -> Arc<AgentEngine> {
        let profile = ModelProfile {
            name: "mock".to_string(),
            base_url: "http://invalid.local/v1".to_string(),
            api_key_env: "MOCK_KEY".to_string(),
            model: "mock-model".to_string(),
            reasoning_effort: None,
            extra_body: Map::new(),
            max_context_chars: 100_000,
        };
        Arc::new(AgentEngine::new(
            Arc::new(MockProvider::new(script)),
            profile,
            Arc::new(PolicyEngine::new(root).unwrap()),
            Arc::new(NativeShellAdapter),
            Arc::new(OutputLimiter::with_defaults(root.to_path_buf())),
            Arc::new(ToolRegistry::with_builtins()),
            EngineConfig {
                max_steps: 5,
                keep_recent_turns: 3,
            },
        ))
    }

    #[test]
    fn test_input_buffer_utf8_chinese_editing() {
        let mut buf = InputBuffer::new();
        buf.insert_str("你好rust世界");
        assert_eq!(buf.text(), "你好rust世界");
        assert_eq!(buf.char_len(), 8);
        assert_eq!(buf.cursor_char(), 8);
        assert!(buf.text().is_char_boundary(buf.cursor_byte()));

        // move left twice: cursor sits between 't' and '世'
        buf.move_left();
        buf.move_left();
        assert_eq!(buf.cursor_char(), 6);
        buf.insert_char('!');
        assert_eq!(buf.text(), "你好rust!世界");
        assert_eq!(buf.cursor_char(), 7);

        // backspace removes the '!' just inserted
        buf.backspace();
        assert_eq!(buf.text(), "你好rust世界");
        assert_eq!(buf.cursor_char(), 6);

        // delete removes the char after the cursor ('世')
        buf.delete();
        assert_eq!(buf.text(), "你好rust界");
        assert_eq!(buf.cursor_char(), 6);

        // home / right / insert in the middle of multibyte text
        buf.move_home();
        assert_eq!(buf.cursor_char(), 0);
        buf.move_right();
        buf.insert_char('A');
        assert_eq!(buf.text(), "你A好rust界");
        assert_eq!(buf.cursor_char(), 2);
        assert!(buf.text().is_char_boundary(buf.cursor_byte()));

        // backspace at cursor 1 deletes the multibyte char before it ('你')
        buf.move_left();
        buf.backspace();
        assert_eq!(buf.text(), "A好rust界");
        assert_eq!(buf.cursor_char(), 0);
        buf.move_end();
        buf.backspace();
        assert_eq!(buf.text(), "A好rust");
        assert_eq!(buf.cursor_char(), 6);

        // boundaries are safe
        buf.move_home();
        buf.backspace();
        assert_eq!(buf.char_len(), 6);
        buf.move_end();
        buf.delete();
        assert_eq!(buf.text(), "A好rust");
        buf.insert_str("\n下一行\n");
        assert!(buf.text().contains("下一行"));
        assert!(buf.text().is_char_boundary(buf.cursor_byte()));
    }

    #[test]
    fn test_app_event_handling_and_approval_flow() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = mock_engine(tmp.path(), vec![]);
        let session = SessionStore::in_memory(None);
        let mut app = App::new(
            engine,
            session,
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );
        assert_eq!(app.state, AppState::Idle);

        app.handle_core_event(CoreEvent::TurnStarted { step: 1 });
        assert_eq!(app.state, AppState::Running { step: 1 });

        app.handle_core_event(CoreEvent::TextDelta("你好".to_string()));
        app.handle_core_event(CoreEvent::TextDelta("，前辈".to_string()));
        assert_eq!(
            app.entries.last(),
            Some(&TranscriptEntry::Assistant("你好，前辈".to_string()))
        );

        // approval -> press 'y' -> AllowOnce
        let (tx, mut rx) = oneshot::channel();
        app.handle_core_event(CoreEvent::ApprovalRequired(ApprovalRequest {
            tool_call_id: "call_1".to_string(),
            tool_name: "write_file".to_string(),
            arguments: json!({"path": "a.txt", "content": "x"}).to_string(),
            reason: "modifies workspace path".to_string(),
            respond_to: tx,
        }));
        assert_eq!(app.state, AppState::Approval);
        assert!(app.pending_approval.is_some());

        let action = app.handle_key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
        assert_eq!(action, AppAction::None);
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::AllowOnce);
        assert!(app.pending_approval.is_none());
        assert_eq!(app.state, AppState::Running { step: 1 });

        // approval -> press Esc -> Deny
        let (tx2, mut rx2) = oneshot::channel();
        app.handle_core_event(CoreEvent::ApprovalRequired(ApprovalRequest {
            tool_call_id: "call_2".to_string(),
            tool_name: "edit_file".to_string(),
            arguments: json!({"path": "a.txt", "old_text": "x", "new_text": "y"}).to_string(),
            reason: "modifies workspace path".to_string(),
            respond_to: tx2,
        }));
        assert_eq!(app.state, AppState::Approval);
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(
            rx2.try_recv().unwrap(),
            ApprovalDecision::Deny { reason: None }
        );
        assert_eq!(app.state, AppState::Running { step: 1 });

        // approval -> Ctrl+C cancels the turn token and drops the request
        let (tx3, mut rx3) = oneshot::channel();
        app.cancel = Some(CancellationToken::new());
        let token = app.cancel.clone().unwrap();
        app.handle_core_event(CoreEvent::ApprovalRequired(ApprovalRequest {
            tool_call_id: "call_3".to_string(),
            tool_name: "write_file".to_string(),
            arguments: "{}".to_string(),
            reason: "modifies workspace path".to_string(),
            respond_to: tx3,
        }));
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(token.is_cancelled());
        assert!(app.pending_approval.is_none());
        assert!(rx3.try_recv().is_err());

        // turn finishes: session comes back and state returns to Idle
        let session = SessionStore::in_memory(None);
        app.complete_turn((
            session,
            Ok(TurnSummary {
                steps_used: 1,
                final_text: Some("你好，前辈".to_string()),
            }),
        ));
        assert_eq!(app.state, AppState::Idle);
        assert!(app.session.is_some());

        // 'n' denies too
        let engine = mock_engine(tmp.path(), vec![]);
        let mut app2 = App::new(
            engine,
            SessionStore::in_memory(None),
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );
        let (tx4, mut rx4) = oneshot::channel();
        app2.handle_core_event(CoreEvent::ApprovalRequired(ApprovalRequest {
            tool_call_id: "call_4".to_string(),
            tool_name: "write_file".to_string(),
            arguments: "{}".to_string(),
            reason: "modifies workspace path".to_string(),
            respond_to: tx4,
        }));
        app2.handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE));
        assert_eq!(
            rx4.try_recv().unwrap(),
            ApprovalDecision::Deny { reason: None }
        );
    }

    #[tokio::test]
    async fn test_headless_mode_auto_denies_ask_and_completes() {
        let tmp = tempfile::tempdir().unwrap();
        let call = ToolCall {
            id: "w1".to_string(),
            kind: "function".to_string(),
            function: FunctionCall {
                name: "write_file".to_string(),
                arguments: json!({"path": "blocked.txt", "content": "nope"}).to_string(),
                extra: Map::new(),
            },
            extra: Map::new(),
        };
        let script = vec![
            vec![StreamEvent::MessageComplete(Box::new(Message::assistant(
                None,
                vec![call],
            )))],
            vec![
                StreamEvent::TextDelta("已放弃写入".to_string()),
                StreamEvent::MessageComplete(Box::new(Message::assistant(
                    Some("已放弃写入".to_string()),
                    vec![],
                ))),
            ],
        ];
        let engine = mock_engine(tmp.path(), script);
        let session = SessionStore::in_memory(None);
        let mut out: Vec<u8> = Vec::new();

        let (session, result) =
            run_headless_turn(engine, session, "write blocked.txt".to_string(), &mut out).await;
        let summary = result.unwrap();
        assert_eq!(summary.steps_used, 2);
        assert_eq!(summary.final_text.as_deref(), Some("已放弃写入"));
        assert!(String::from_utf8(out).unwrap().contains("已放弃写入"));
        assert!(!tmp.path().join("blocked.txt").exists());

        let tool_msg = session
            .messages()
            .iter()
            .find(|m| m.role == Role::Tool)
            .expect("denied tool call must still produce a tool result");
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("w1"));
        assert!(
            tool_msg
                .content
                .as_deref()
                .unwrap_or("")
                .contains("headless mode auto-denies")
        );
    }
}
