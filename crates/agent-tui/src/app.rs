//! TUI state machine: transcript, UTF-8 safe input buffer, async engine driver with
//! approval handshake, plus the headless (non-interactive) driver.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crossterm::event::{
    KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use agent_core::engine::{
    AgentEngine, ApprovalDecision, ApprovalRequest, CoreEvent, EngineError, TurnSummary,
};
use agent_core::schema::{Message, Role};
use agent_core::session::{SessionError, SessionMeta, SessionStore};

use crate::clipboard::CopyOutcome;
use crate::config::{self, AppConfig};
use crate::selection::{DocPos, Selection, WrappedTranscript};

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
    ToggleMouseCapture,
    CopyToClipboard(String),
}

/// Screen-space rectangle (and origin) of the transcript pane from the latest frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranscriptArea {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

impl TranscriptArea {
    pub fn contains(&self, col: u16, row: u16) -> bool {
        self.width > 0
            && self.height > 0
            && col >= self.x
            && col < self.x.saturating_add(self.width)
            && row >= self.y
            && row < self.y.saturating_add(self.height)
    }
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
    pub config: AppConfig,
    pub input: InputBuffer,
    pub entries: Vec<TranscriptEntry>,
    /// Lines scrolled up from the bottom; 0 means follow the tail.
    pub scroll_offset: usize,
    pub auto_scroll: bool,
    pub state: AppState,
    pub pending_approval: Option<ApprovalRequest>,
    pub should_quit: bool,
    /// Whether the terminal delivers mouse events to us (F2 / Alt+M toggles).
    pub mouse_capture_enabled: bool,
    pub selection: Option<Selection>,
    /// Short "Copied N chars" style notice shown in the status bar.
    pub copy_notice: Option<String>,
    transcript: WrappedTranscript,
    transcript_area: TranscriptArea,
    transcript_scroll_top: usize,
    current_step: usize,
    cancel: Option<CancellationToken>,
    core_rx: Option<mpsc::Receiver<CoreEvent>>,
    done_rx: Option<oneshot::Receiver<TurnResult>>,
    assistant_entry: Option<usize>,
    reasoning_entry: Option<usize>,
}

impl App {
    /// Kept for tests / callers without a config; production goes through `with_config`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(
        engine: Arc<AgentEngine>,
        session: SessionStore,
        model_name: String,
        workspace: PathBuf,
    ) -> Self {
        Self::with_config(engine, session, model_name, workspace, AppConfig::default())
    }

    pub fn with_config(
        engine: Arc<AgentEngine>,
        session: SessionStore,
        model_name: String,
        workspace: PathBuf,
        config: AppConfig,
    ) -> Self {
        let mut entries = transcript_from_messages(session.messages());
        if !entries.is_empty() {
            let count = entries.len();
            entries.push(TranscriptEntry::Info(format!(
                "Resumed session ({count} entries)"
            )));
        }
        Self {
            engine,
            session: Some(session),
            model_name,
            workspace,
            config,
            input: InputBuffer::new(),
            entries,
            scroll_offset: 0,
            auto_scroll: true,
            state: AppState::Idle,
            pending_approval: None,
            should_quit: false,
            mouse_capture_enabled: true,
            selection: None,
            copy_notice: None,
            transcript: WrappedTranscript::default(),
            transcript_area: TranscriptArea::default(),
            transcript_scroll_top: 0,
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
        match command.as_str() {
            "/quit" | "/exit" => {
                self.input.clear();
                self.should_quit = true;
                return;
            }
            "/clear" => {
                self.input.clear();
                self.handle_clear_command();
                return;
            }
            "/model" => {
                self.input.clear();
                self.handle_model_command("");
                return;
            }
            _ => {}
        }
        if let Some(rest) = command.strip_prefix("/model ") {
            self.input.clear();
            self.handle_model_command(rest.trim());
            return;
        }
        let text = self.input.take();
        self.start_turn(text);
    }

    /// `/model` (list) or `/model <name>` (switch). Never touches recorded history.
    fn handle_model_command(&mut self, requested: &str) {
        if requested.is_empty() {
            let available = if self.config.models.is_empty() {
                "(none)".to_string()
            } else {
                self.config
                    .models
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            self.entries.push(TranscriptEntry::Info(format!(
                "Current model: {} (available: {})",
                self.model_name, available
            )));
            return;
        }
        match config::resolve_model_profile(&self.config, Some(requested)) {
            Ok(profile) => {
                self.engine.set_profile(profile.clone());
                self.model_name = profile.name.clone();
                self.entries.push(TranscriptEntry::Info(format!(
                    "Switched model to {} ({})",
                    profile.name, profile.model
                )));
            }
            Err(err) => {
                self.entries.push(TranscriptEntry::Error(err.to_string()));
            }
        }
    }

    /// `/clear`: new session file (never overwriting the old one), fresh system prompt,
    /// and forgotten session approvals.
    fn handle_clear_command(&mut self) {
        self.entries.clear();
        self.scroll_offset = 0;
        self.auto_scroll = true;
        self.assistant_entry = None;
        self.reasoning_entry = None;
        self.selection = None;
        self.copy_notice = None;
        self.engine.clear_session_allows();

        let previous = self.session.take();
        let model = self.model_name.clone();
        let mut next = match previous.as_ref().and_then(|session| session.path()) {
            Some(old_path) => match fresh_session_sibling(old_path, &self.workspace, &model) {
                Ok(session) => session,
                Err(err) => {
                    self.entries.push(TranscriptEntry::Error(format!(
                        "failed to create new session file: {err}"
                    )));
                    SessionStore::in_memory(None)
                }
            },
            None => SessionStore::in_memory(None),
        };
        if let Err(err) = ensure_system_prompt(&mut next, &self.config, &self.workspace) {
            self.entries.push(TranscriptEntry::Error(format!(
                "failed to write system prompt: {err}"
            )));
        }
        self.session = Some(next);
        self.entries.push(TranscriptEntry::Info(
            "Session cleared (new session started)".to_string(),
        ));
    }

    /// Handle one key press. Returns whether the TUI should quit.
    pub fn handle_key(&mut self, key: KeyEvent) -> AppAction {
        if key.kind != KeyEventKind::Press {
            return AppAction::None;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        // Mouse capture toggle wins in every state. Ctrl+M is never bound (0x0d == Enter).
        let is_toggle_mouse = key.code == KeyCode::F(2)
            || (matches!(key.code, KeyCode::Char('m') | KeyCode::Char('M')) && alt && !ctrl);
        if is_toggle_mouse {
            self.mouse_capture_enabled = !self.mouse_capture_enabled;
            self.selection = None;
            return AppAction::ToggleMouseCapture;
        }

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
        if let Some(pending) = &self.pending_approval {
            let session_allow_hint_present = pending.session_allow_hint.is_some();
            match key.code {
                KeyCode::Char('c') if ctrl => self.cancel_current(),
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    self.respond_approval(ApprovalDecision::AllowOnce)
                }
                KeyCode::Char('a') | KeyCode::Char('A') if session_allow_hint_present => {
                    self.respond_approval(ApprovalDecision::AllowForSession)
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.respond_approval(ApprovalDecision::Deny { reason: None })
                }
                _ => {}
            }
            return AppAction::None;
        }

        match &self.state {
            AppState::Idle => {
                // any ordinary input key (or Esc) drops the highlight
                self.selection = None;
                match key.code {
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
                }
            }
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

    /// Record the transcript snapshot and screen geometry produced by the latest frame.
    pub fn set_render_state(
        &mut self,
        transcript: WrappedTranscript,
        area: TranscriptArea,
        scroll_top: usize,
    ) {
        self.transcript = transcript;
        self.transcript_area = area;
        self.transcript_scroll_top = scroll_top;
    }

    pub fn clear_selection(&mut self) {
        self.selection = None;
    }

    pub fn set_copy_notice(&mut self, outcome: CopyOutcome) {
        self.copy_notice = Some(if outcome.truncated {
            format!("Copied {} chars (truncated)", outcome.chars_copied)
        } else {
            format!("Copied {} chars", outcome.chars_copied)
        });
    }

    fn clamped_doc_pos(&self, col: u16, row: u16) -> DocPos {
        let area = self.transcript_area;
        if area.width == 0 || area.height == 0 {
            return DocPos {
                line: self.transcript_scroll_top,
                col: 0,
            };
        }
        let max_col = area.x + area.width - 1;
        let max_row = area.y + area.height - 1;
        let clamped_col = col.clamp(area.x, max_col);
        let clamped_row = row.clamp(area.y, max_row);
        DocPos {
            line: self.transcript_scroll_top + (clamped_row - area.y) as usize,
            col: clamped_col - area.x,
        }
    }

    /// Handle one terminal mouse event; returns an action for main to execute.
    pub fn handle_mouse(&mut self, mouse: MouseEvent) -> AppAction {
        if !self.mouse_capture_enabled
            || self.pending_approval.is_some()
            || mouse.modifiers.contains(KeyModifiers::SHIFT)
        {
            return AppAction::None;
        }
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                self.handle_mouse_scroll(1);
                AppAction::None
            }
            MouseEventKind::ScrollDown => {
                self.handle_mouse_scroll(-1);
                AppAction::None
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if self.transcript_area.contains(mouse.column, mouse.row) {
                    let pos = self.clamped_doc_pos(mouse.column, mouse.row);
                    self.selection = Some(Selection {
                        anchor: pos,
                        active: pos,
                    });
                } else {
                    self.selection = None;
                }
                AppAction::None
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                let pos = self.clamped_doc_pos(mouse.column, mouse.row);
                if let Some(sel) = self.selection.as_mut() {
                    sel.active = pos;
                }
                AppAction::None
            }
            MouseEventKind::Up(MouseButton::Left) => {
                let Some(sel) = self.selection else {
                    return AppAction::None;
                };
                if sel.is_empty() {
                    self.selection = None;
                    return AppAction::None;
                }
                let text = self.transcript.extract_text(sel);
                if text.is_empty() {
                    AppAction::None
                } else {
                    AppAction::CopyToClipboard(text)
                }
            }
            _ => AppAction::None,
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

/// Rebuild the transcript entries for stored messages (used to replay `--session` history).
pub fn transcript_from_messages(messages: &[Message]) -> Vec<TranscriptEntry> {
    let mut entries = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();
    for msg in messages {
        match msg.role {
            Role::System => {}
            Role::User => {
                if let Some(content) = &msg.content
                    && !content.is_empty()
                {
                    entries.push(TranscriptEntry::User(content.clone()));
                }
            }
            Role::Assistant => {
                if let Some(reasoning) = msg.extra.get("reasoning_content").and_then(|v| v.as_str())
                    && !reasoning.is_empty()
                {
                    entries.push(TranscriptEntry::Reasoning(reasoning.to_string()));
                }
                if let Some(content) = &msg.content
                    && !content.is_empty()
                {
                    entries.push(TranscriptEntry::Assistant(content.clone()));
                }
                for tc in &msg.tool_calls {
                    tool_names.insert(tc.id.clone(), tc.function.name.clone());
                    entries.push(TranscriptEntry::Tool {
                        name: tc.function.name.clone(),
                        summary: truncate_chars(&tc.function.arguments, 120),
                        is_error: false,
                        spilled: None,
                    });
                }
            }
            Role::Tool => {
                let name = msg
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| tool_names.get(id))
                    .cloned()
                    .unwrap_or_else(|| "tool".to_string());
                let content = msg.content.clone().unwrap_or_default();
                let is_error = [
                    "Tool error:",
                    "Policy denied:",
                    "User denied tool execution:",
                ]
                .iter()
                .any(|prefix| content.starts_with(prefix));
                entries.push(TranscriptEntry::Tool {
                    name,
                    summary: truncate_chars(&content, 200),
                    is_error,
                    spilled: None,
                });
            }
        }
    }
    entries
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Create a new JSONL session file with its meta record (shared by `--session` creation
/// and the `/clear` command).
pub fn create_session_file(
    path: PathBuf,
    workspace: &Path,
    model: &str,
) -> Result<SessionStore, SessionError> {
    let now = now_unix();
    let session_id = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("session_{now}"));
    let meta = SessionMeta {
        session_id,
        created_at_unix: now,
        workspace_root: workspace.display().to_string(),
        model: model.to_string(),
    };
    SessionStore::create(path, meta)
}

/// Append the system prompt only when the session is empty, so resumed sessions never get
/// a second system message.
pub fn ensure_system_prompt(
    session: &mut SessionStore,
    config: &AppConfig,
    workspace: &Path,
) -> Result<(), SessionError> {
    if session.messages().is_empty() {
        session.append(Message::system(config::system_prompt_text(
            config, workspace,
        )))?;
    }
    Ok(())
}

/// New timestamped JSONL next to `old_path`; the old session file is never touched.
fn fresh_session_sibling(
    old_path: &Path,
    workspace: &Path,
    model: &str,
) -> Result<SessionStore, SessionError> {
    let parent = old_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let unix = now_unix();
    let mut chosen = None;
    for seq in 0..1000u32 {
        let candidate = parent.join(format!("session_{unix}_{seq}.jsonl"));
        if !candidate.exists() {
            chosen = Some(candidate);
            break;
        }
    }
    let path = chosen.unwrap_or_else(|| {
        let stem = old_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "session".to_string());
        parent.join(format!("session_{unix}_{stem}.jsonl"))
    });
    create_session_file(path, workspace, model)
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
            session_allow_hint: None,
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
            session_allow_hint: None,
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
            session_allow_hint: None,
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
            session_allow_hint: None,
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

    fn test_config() -> AppConfig {
        let mut models = std::collections::BTreeMap::new();
        models.insert(
            "alpha".to_string(),
            crate::config::ModelProfileConfig {
                base_url: "http://invalid.local/v1".to_string(),
                api_key_env: "MOCK_KEY".to_string(),
                model: "model-a".to_string(),
                reasoning_effort: None,
                extra_body: Map::new(),
                max_context_chars: 50_000,
            },
        );
        models.insert(
            "beta".to_string(),
            crate::config::ModelProfileConfig {
                base_url: "http://invalid.local/v1".to_string(),
                api_key_env: "MOCK_KEY".to_string(),
                model: "model-b".to_string(),
                reasoning_effort: Some("high".to_string()),
                extra_body: json!({"temperature": 0.2})
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
                max_context_chars: 60_000,
            },
        );
        AppConfig {
            default_model: "alpha".to_string(),
            system_prompt: None,
            max_steps: 5,
            keep_recent_turns: 3,
            shell_allow_prefixes: None,
            models,
        }
    }

    fn approval_request(
        id: &str,
        tool: &str,
        hint: Option<String>,
    ) -> (ApprovalRequest, oneshot::Receiver<ApprovalDecision>) {
        let (tx, rx) = oneshot::channel();
        (
            ApprovalRequest {
                tool_call_id: id.to_string(),
                tool_name: tool.to_string(),
                arguments: "{}".to_string(),
                reason: "needs approval".to_string(),
                session_allow_hint: hint,
                respond_to: tx,
            },
            rx,
        )
    }

    #[test]
    fn test_session_history_replayed_into_transcript_on_init() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = mock_engine(tmp.path(), vec![]);
        let mut session = SessionStore::in_memory(None);
        session.append(Message::system("sys prompt")).unwrap();
        session.append(Message::user("帮我看看 a.txt")).unwrap();
        let mut assistant = Message::assistant(
            None,
            vec![
                ToolCall {
                    id: "call_1".to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: "read_file".to_string(),
                        arguments: json!({"path": "a.txt"}).to_string(),
                        extra: Map::new(),
                    },
                    extra: Map::new(),
                },
                ToolCall {
                    id: "call_2".to_string(),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: "shell_exec".to_string(),
                        arguments: json!({"command": "cargo test"}).to_string(),
                        extra: Map::new(),
                    },
                    extra: Map::new(),
                },
            ],
        );
        assistant.extra.insert(
            "reasoning_content".to_string(),
            Value::String("先读文件".to_string()),
        );
        session.append(assistant).unwrap();
        session
            .append(Message::tool_result("call_1", "1: hello"))
            .unwrap();
        session
            .append(Message::tool_result("call_2", "Tool error: boom"))
            .unwrap();
        // unknown tool_call_id falls back to the name "tool"
        session
            .append(Message::tool_result("ghost", "Policy denied: nope"))
            .unwrap();
        session
            .append(Message::assistant(Some("读完了".to_string()), vec![]))
            .unwrap();

        let app = App::new(
            engine,
            session,
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );

        // System message is skipped; everything else is replayed in order.
        assert_eq!(app.entries.len(), 9);
        assert_eq!(
            app.entries[0],
            TranscriptEntry::User("帮我看看 a.txt".to_string())
        );
        assert_eq!(
            app.entries[1],
            TranscriptEntry::Reasoning("先读文件".to_string())
        );
        assert_eq!(
            app.entries[2],
            TranscriptEntry::Tool {
                name: "read_file".to_string(),
                summary: json!({"path": "a.txt"}).to_string(),
                is_error: false,
                spilled: None,
            }
        );
        assert_eq!(
            app.entries[3],
            TranscriptEntry::Tool {
                name: "shell_exec".to_string(),
                summary: json!({"command": "cargo test"}).to_string(),
                is_error: false,
                spilled: None,
            }
        );
        assert_eq!(
            app.entries[4],
            TranscriptEntry::Tool {
                name: "read_file".to_string(),
                summary: "1: hello".to_string(),
                is_error: false,
                spilled: None,
            }
        );
        assert_eq!(
            app.entries[5],
            TranscriptEntry::Tool {
                name: "shell_exec".to_string(),
                summary: "Tool error: boom".to_string(),
                is_error: true,
                spilled: None,
            }
        );
        assert_eq!(
            app.entries[6],
            TranscriptEntry::Tool {
                name: "tool".to_string(),
                summary: "Policy denied: nope".to_string(),
                is_error: true,
                spilled: None,
            }
        );
        assert_eq!(
            app.entries[7],
            TranscriptEntry::Assistant("读完了".to_string())
        );
        assert_eq!(
            app.entries[8],
            TranscriptEntry::Info("Resumed session (8 entries)".to_string())
        );

        // An empty session stays empty: no resume banner.
        let engine = mock_engine(tmp.path(), vec![]);
        let fresh = App::new(
            engine,
            SessionStore::in_memory(None),
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );
        assert!(fresh.entries.is_empty());
    }

    #[test]
    fn test_approval_a_key_allows_for_session_only_with_hint() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = mock_engine(tmp.path(), vec![]);
        let mut app = App::new(
            engine,
            SessionStore::in_memory(None),
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );

        // With a hint: 'a' sends AllowForSession
        let (req, mut rx) =
            approval_request("w1", "write_file", Some("tool: write_file".to_string()));
        app.handle_core_event(CoreEvent::ApprovalRequired(req));
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::AllowForSession);
        assert!(app.pending_approval.is_none());

        // Without a hint: 'a' is ignored, the modal stays open
        let (req, mut rx) = approval_request("w2", "shell_exec", None);
        app.handle_core_event(CoreEvent::ApprovalRequired(req));
        app.handle_key(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::NONE));
        assert!(app.pending_approval.is_some());
        assert!(rx.try_recv().is_err());
        app.handle_key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE));
        assert_eq!(rx.try_recv().unwrap(), ApprovalDecision::AllowOnce);
    }

    async fn drive_engine_turn(
        engine: &Arc<AgentEngine>,
        mut session: SessionStore,
        input: &str,
        decisions: Vec<ApprovalDecision>,
    ) -> (SessionStore, Result<TurnSummary, EngineError>, usize) {
        let (tx, mut rx) = mpsc::channel(256);
        let mut queue: VecDeque<ApprovalDecision> = decisions.into();
        let driver = async {
            let mut approvals = 0usize;
            while let Some(event) = rx.recv().await {
                if let CoreEvent::ApprovalRequired(req) = event {
                    approvals += 1;
                    let reply = queue
                        .pop_front()
                        .unwrap_or(ApprovalDecision::Deny { reason: None });
                    let _ = req.respond_to.send(reply);
                }
            }
            approvals
        };
        let engine = engine.clone();
        let prompt = input.to_string();
        let turn = async move {
            let result = engine
                .run_user_turn(&mut session, prompt, tx, CancellationToken::new())
                .await;
            (session, result)
        };
        let ((session, result), approvals) = tokio::join!(turn, driver);
        (session, result, approvals)
    }

    #[tokio::test]
    async fn test_slash_model_and_clear_commands() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let make_call = |id: &str, path: &str| ToolCall {
            id: id.to_string(),
            kind: "function".to_string(),
            function: FunctionCall {
                name: "write_file".to_string(),
                arguments: json!({"path": path, "content": "x"}).to_string(),
                extra: Map::new(),
            },
            extra: Map::new(),
        };
        let script = vec![
            vec![StreamEvent::MessageComplete(Box::new(Message::assistant(
                None,
                vec![make_call("w1", "d.txt")],
            )))],
            vec![StreamEvent::MessageComplete(Box::new(Message::assistant(
                Some("wrote d".to_string()),
                vec![],
            )))],
            vec![StreamEvent::MessageComplete(Box::new(Message::assistant(
                None,
                vec![make_call("w2", "e.txt")],
            )))],
            vec![StreamEvent::MessageComplete(Box::new(Message::assistant(
                Some("wrote e".to_string()),
                vec![],
            )))],
        ];
        let engine = mock_engine(root, script);
        let config = test_config();

        let old_session_path = root.join("work/old.jsonl");
        let mut session = create_session_file(old_session_path.clone(), root, "model-a").unwrap();
        ensure_system_prompt(&mut session, &config, root).unwrap();
        session
            .append(Message::user("old question".to_string()))
            .unwrap();

        let mut app = App::with_config(
            engine.clone(),
            session,
            "alpha".to_string(),
            root.to_path_buf(),
            config,
        );

        // --- /model (list) ---
        app.input.insert_str("/model");
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        match app.entries.last() {
            Some(TranscriptEntry::Info(text)) => {
                assert!(text.contains("alpha"), "got: {text}");
                assert!(text.contains("beta"), "got: {text}");
                assert!(text.contains("Current model: alpha"), "got: {text}");
            }
            other => panic!("expected an Info entry, got {other:?}"),
        }
        assert!(app.input.is_empty());

        // --- /model beta (switch) ---
        app.input.insert_str("/model beta");
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(app.model_name, "beta");
        assert_eq!(engine.current_profile().model, "model-b");
        assert_eq!(
            engine.current_profile().reasoning_effort.as_deref(),
            Some("high")
        );
        assert_eq!(
            engine.current_profile().extra_body.get("temperature"),
            Some(&json!(0.2))
        );
        assert!(matches!(
            app.entries.last(),
            Some(TranscriptEntry::Info(text)) if text.contains("Switched model to beta")
        ));

        // --- /model nope (invalid: error, model unchanged) ---
        app.input.insert_str("/model nope");
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            app.entries.last(),
            Some(TranscriptEntry::Error(_))
        ));
        assert_eq!(app.model_name, "beta");
        assert_eq!(engine.current_profile().model, "model-b");

        // Grant "allow for session" for write_file via a real engine turn, using the same
        // session the App holds.
        let session = app.session.take().expect("session present while idle");
        let (session, result, approvals) = drive_engine_turn(
            &engine,
            session,
            "write d.txt",
            vec![ApprovalDecision::AllowForSession],
        )
        .await;
        assert_eq!(approvals, 1);
        assert!(result.is_ok());
        assert!(root.join("d.txt").exists());
        app.session = Some(session);

        // --- /clear ---
        app.entries.push(TranscriptEntry::Info("stale".to_string()));
        app.scroll_offset = 5;
        app.auto_scroll = false;
        app.input.insert_str("/clear");
        app.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        assert_eq!(app.entries.len(), 1);
        assert_eq!(
            app.entries[0],
            TranscriptEntry::Info("Session cleared (new session started)".to_string())
        );
        assert_eq!(app.scroll_offset, 0);
        assert!(app.auto_scroll);

        // old file untouched and still loadable with its history
        let old_reloaded = SessionStore::load(&old_session_path).unwrap();
        assert!(old_reloaded.messages().len() >= 2);
        assert_eq!(
            old_reloaded.messages()[1].content.as_deref(),
            Some("old question")
        );

        // new session is a sibling file with exactly one System message
        let new_session = app.session.as_ref().expect("session present after /clear");
        let new_path = new_session
            .path()
            .expect("file-backed session")
            .to_path_buf();
        assert_ne!(new_path, old_session_path);
        assert_eq!(new_path.parent(), old_session_path.parent());
        assert_eq!(new_session.messages().len(), 1);
        assert_eq!(new_session.messages()[0].role, Role::System);

        // session allowlist was cleared: write_file asks again
        let session = app.session.take().expect("session present while idle");
        let (session, result, approvals) = drive_engine_turn(
            &engine,
            session,
            "write e.txt",
            vec![ApprovalDecision::AllowOnce],
        )
        .await;
        assert_eq!(
            approvals, 1,
            "approval must be requested again after /clear"
        );
        assert!(result.is_ok());
        assert!(root.join("e.txt").exists());
        app.session = Some(session);
    }

    #[test]
    fn test_toggle_mouse_capture_f2_and_alt_m_without_inserting_text() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = mock_engine(tmp.path(), vec![]);
        let mut app = App::new(
            engine,
            SessionStore::in_memory(None),
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );
        assert!(app.mouse_capture_enabled);

        // F2 toggles off
        let action = app.handle_key(KeyEvent::new(KeyCode::F(2), KeyModifiers::NONE));
        assert_eq!(action, AppAction::ToggleMouseCapture);
        assert!(!app.mouse_capture_enabled);

        // Alt+M toggles back on and must not type 'm' into the input box
        let action = app.handle_key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::ALT));
        assert_eq!(action, AppAction::ToggleMouseCapture);
        assert!(app.mouse_capture_enabled);
        assert!(app.input.text().is_empty());

        // Ctrl+M is never bound
        let action = app.handle_key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::CONTROL));
        assert_eq!(action, AppAction::None);
        assert!(app.mouse_capture_enabled);
        assert!(app.input.text().is_empty());

        // plain 'm' still types normally
        let action = app.handle_key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE));
        assert_eq!(action, AppAction::None);
        assert_eq!(app.input.text(), "m");

        // toggling clears an active selection
        app.selection = Some(Selection {
            anchor: DocPos { line: 0, col: 0 },
            active: DocPos { line: 0, col: 3 },
        });
        app.handle_key(KeyEvent::new(KeyCode::F(2), KeyModifiers::NONE));
        assert!(app.selection.is_none());
    }

    fn render_frame(app: &mut App, width: u16, height: u16) {
        let backend = ratatui::backend::TestBackend::new(width, height);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        terminal.draw(|frame| crate::ui::draw(frame, app)).unwrap();
    }

    fn mouse_event(
        kind: MouseEventKind,
        column: u16,
        row: u16,
        modifiers: KeyModifiers,
    ) -> MouseEvent {
        MouseEvent {
            kind,
            column,
            row,
            modifiers,
        }
    }

    #[test]
    fn test_mouse_drag_copy_on_select_and_shift_passthrough() {
        let tmp = tempfile::tempdir().unwrap();
        let engine = mock_engine(tmp.path(), vec![]);
        let mut app = App::new(
            engine,
            SessionStore::in_memory(None),
            "mock-model".to_string(),
            tmp.path().to_path_buf(),
        );
        app.entries
            .push(TranscriptEntry::Assistant("hello world".to_string()));
        render_frame(&mut app, 80, 24);

        // Transcript pane starts below the 1-row status bar. "Shervis: " is 9 cells wide,
        // so cols 9..=10 on row 1 are "he".
        let down = mouse_event(
            MouseEventKind::Down(MouseButton::Left),
            9,
            1,
            KeyModifiers::NONE,
        );
        assert_eq!(app.handle_mouse(down), AppAction::None);
        assert!(app.selection.is_some());
        let drag = mouse_event(
            MouseEventKind::Drag(MouseButton::Left),
            10,
            1,
            KeyModifiers::NONE,
        );
        assert_eq!(app.handle_mouse(drag), AppAction::None);
        let up = mouse_event(
            MouseEventKind::Up(MouseButton::Left),
            10,
            1,
            KeyModifiers::NONE,
        );
        assert_eq!(
            app.handle_mouse(up),
            AppAction::CopyToClipboard("he".to_string())
        );

        // plain click (no drag) clears the selection and copies nothing
        app.selection = None;
        let click_down = mouse_event(
            MouseEventKind::Down(MouseButton::Left),
            9,
            1,
            KeyModifiers::NONE,
        );
        app.handle_mouse(click_down);
        let click_up = mouse_event(
            MouseEventKind::Up(MouseButton::Left),
            9,
            1,
            KeyModifiers::NONE,
        );
        assert_eq!(app.handle_mouse(click_up), AppAction::None);
        assert!(app.selection.is_none());

        // Shift + drag is passed through to the terminal (native copy fallback)
        let shifted_down = mouse_event(
            MouseEventKind::Down(MouseButton::Left),
            9,
            1,
            KeyModifiers::SHIFT,
        );
        assert_eq!(app.handle_mouse(shifted_down), AppAction::None);
        assert!(app.selection.is_none());
        let shifted_drag = mouse_event(
            MouseEventKind::Drag(MouseButton::Left),
            12,
            1,
            KeyModifiers::SHIFT,
        );
        assert_eq!(app.handle_mouse(shifted_drag), AppAction::None);
        assert!(app.selection.is_none());
        let shifted_up = mouse_event(
            MouseEventKind::Up(MouseButton::Left),
            12,
            1,
            KeyModifiers::SHIFT,
        );
        assert_eq!(app.handle_mouse(shifted_up), AppAction::None);

        // with mouse capture disabled, drag is ignored entirely
        app.mouse_capture_enabled = false;
        assert_eq!(
            app.handle_mouse(mouse_event(
                MouseEventKind::Down(MouseButton::Left),
                9,
                1,
                KeyModifiers::NONE
            )),
            AppAction::None
        );
        assert!(app.selection.is_none());
    }
}
