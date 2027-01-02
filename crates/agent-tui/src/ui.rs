//! Pure rendering: turns an `App` snapshot into ratatui widgets. No I/O, no state changes.

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::app::{App, AppState, TranscriptArea, TranscriptEntry, truncate_chars};
use crate::selection::WrappedTranscript;

const PROMPT: &str = "› ";

pub fn draw(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    let chunks = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(4),
    ])
    .split(area);

    draw_status(frame, chunks[0], app);
    draw_transcript(frame, chunks[1], app);
    draw_input(frame, chunks[2], app);
    if app.pending_approval.is_some() {
        draw_approval(frame, area, app);
    }
}

fn draw_status(frame: &mut Frame, area: Rect, app: &App) {
    let status_style = match app.state {
        AppState::Idle => Style::default().fg(Color::Green),
        AppState::Running { .. } => Style::default().fg(Color::Yellow),
        AppState::Approval => Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
    };
    let mouse_style = if app.mouse_capture_enabled {
        Style::default().fg(Color::Green)
    } else {
        Style::default().fg(Color::Yellow)
    };
    let mouse_label = if app.mouse_capture_enabled {
        "Mouse: ON"
    } else {
        "Mouse: OFF"
    };
    let workspace = short_path(&app.workspace.to_string_lossy(), 32);
    let mut spans = vec![
        Span::styled(
            "[Shervis]",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" | "),
        Span::styled(app.model_name.clone(), Style::default().fg(Color::Magenta)),
        Span::raw(" | "),
        Span::raw(workspace),
        Span::raw(" | "),
        Span::styled(app.status_text(), status_style),
        Span::raw(" | "),
        Span::styled(format!("{mouse_label} (F2/Alt+M)"), mouse_style),
    ];
    if let Some(notice) = &app.copy_notice {
        spans.push(Span::raw(" | "));
        spans.push(Span::styled(
            notice.clone(),
            Style::default().fg(Color::Cyan),
        ));
    }
    spans.push(Span::raw(
        " | Enter send · PgUp/PgDn scroll · Ctrl+C stop/quit",
    ));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_transcript(frame: &mut Frame, area: Rect, app: &mut App) {
    let lines = build_transcript_lines(app);
    let wrapped = WrappedTranscript::from_lines(&lines, area.width);
    let total = wrapped.lines.len();
    let visible = area.height as usize;
    let offset = if app.auto_scroll {
        0
    } else {
        app.scroll_offset
    };
    let scroll_top = total.saturating_sub(visible.saturating_add(offset));

    let selection = app.selection;
    let end = (scroll_top + visible).min(total);
    let mut visible_lines: Vec<Line<'static>> = Vec::with_capacity(visible);
    for row in scroll_top..end {
        let highlight = selection.and_then(|sel| wrapped.row_highlight(sel, row));
        visible_lines.push(wrapped.lines[row].to_ratatui_line(highlight));
    }
    frame.render_widget(Paragraph::new(visible_lines), area);

    app.set_render_state(
        wrapped,
        TranscriptArea {
            x: area.x,
            y: area.y,
            width: area.width,
            height: area.height,
        },
        scroll_top,
    );
}

fn build_transcript_lines(app: &App) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    for entry in &app.entries {
        match entry {
            TranscriptEntry::User(text) => {
                push_prefixed(
                    &mut lines,
                    Span::styled(
                        "You: ",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    text,
                );
            }
            TranscriptEntry::Assistant(text) => {
                push_prefixed(
                    &mut lines,
                    Span::styled(
                        "Shervis: ",
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD),
                    ),
                    text,
                );
            }
            TranscriptEntry::Reasoning(text) => {
                push_prefixed(
                    &mut lines,
                    Span::styled(
                        "· thinking: ",
                        Style::default()
                            .fg(Color::DarkGray)
                            .add_modifier(Modifier::ITALIC),
                    ),
                    text,
                );
            }
            TranscriptEntry::Tool {
                name,
                summary,
                is_error,
                spilled,
            } => {
                let color = if *is_error { Color::Red } else { Color::Yellow };
                let mut spans = vec![
                    Span::styled(format!("⚙ {name} "), Style::default().fg(color)),
                    Span::styled(summary.clone(), Style::default().fg(Color::Gray)),
                ];
                if let Some(path) = spilled {
                    spans.push(Span::styled(
                        format!(" [saved: {}]", path.display()),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
                lines.push(Line::from(spans));
            }
            TranscriptEntry::Error(text) => {
                push_prefixed(
                    &mut lines,
                    Span::styled(
                        "✖ error: ",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                    text,
                );
            }
            TranscriptEntry::Info(text) => {
                push_prefixed(
                    &mut lines,
                    Span::styled("· ", Style::default().fg(Color::DarkGray)),
                    text,
                );
            }
        }
    }
    lines
}

fn push_prefixed(lines: &mut Vec<Line<'static>>, prefix: Span<'static>, body: &str) {
    for (index, part) in body.split('\n').enumerate() {
        if index == 0 {
            lines.push(Line::from(vec![
                prefix.clone(),
                Span::raw(part.to_string()),
            ]));
        } else {
            lines.push(Line::from(vec![
                Span::raw("  "),
                Span::raw(part.to_string()),
            ]));
        }
    }
}

fn draw_input(frame: &mut Frame, area: Rect, app: &App) {
    let block = Block::default().borders(Borders::ALL).title(" Input ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let text = app.input.text();
    let cursor = app.input.cursor_char();

    // Locate the cursor in (line, display column), counting wide (CJK) chars as two cells.
    let (cursor_line, cursor_col) = cursor_display_pos(text, cursor);

    let prompt_width = UnicodeWidthStr::width(PROMPT);
    let mut display: Vec<String> = text
        .split('\n')
        .enumerate()
        .map(|(index, part)| {
            if index == 0 {
                format!("{PROMPT}{part}")
            } else {
                format!("  {part}")
            }
        })
        .collect();
    if display.is_empty() {
        display.push(PROMPT.to_string());
    }

    let inner_height = inner.height as usize;
    let top_line = (cursor_line + 1).saturating_sub(inner_height);
    let visible: Vec<String> = display
        .into_iter()
        .skip(top_line)
        .take(inner_height)
        .collect();

    frame.render_widget(Paragraph::new(visible.join("\n")), inner);

    if matches!(app.state, AppState::Idle) {
        let col_abs = cursor_col + if cursor_line == 0 { prompt_width } else { 2 };
        let x = inner
            .x
            .saturating_add((col_abs.min(u16::MAX as usize)) as u16)
            .min(inner.x + inner.width.saturating_sub(1));
        let y = inner
            .y
            .saturating_add((cursor_line - top_line) as u16)
            .min(inner.y + inner.height.saturating_sub(1));
        frame.set_cursor_position(Position::new(x, y));
    }
}

fn draw_approval(frame: &mut Frame, area: Rect, app: &App) {
    let Some(request) = &app.pending_approval else {
        return;
    };
    let width = (area.width * 3 / 4).max(40).min(area.width);
    let height = (area.height / 2).max(8).min(area.height);
    let popup = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );

    frame.render_widget(Clear, popup);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )
        .title(" Approval required ");
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let lines = vec![
        Line::from(vec![
            Span::styled("Tool: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(request.tool_name.clone()),
            Span::styled("  id: ", Style::default().fg(Color::DarkGray)),
            Span::raw(request.tool_call_id.clone()),
        ]),
        Line::from(vec![
            Span::styled("Reason: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(request.reason.clone()),
        ]),
        Line::from(Span::styled(
            "Arguments:",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::raw(truncate_chars(&request.arguments, 800))),
        Line::from(""),
        Line::from(Span::styled(
            approval_hint_line(request.session_allow_hint.as_deref()),
            Style::default().fg(Color::Cyan),
        )),
    ];
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn approval_hint_line(session_allow_hint: Option<&str>) -> String {
    match session_allow_hint {
        Some(hint) => format!(
            "[y / Enter] Allow once    [a] Allow for session ({hint})    [n / Esc] Deny    [Ctrl+C] Cancel turn"
        ),
        None => "[y / Enter] Allow once    [n / Esc] Deny    [Ctrl+C] Cancel turn".to_string(),
    }
}

fn short_path(path: &str, max_chars: usize) -> String {
    if path.chars().count() <= max_chars {
        return path.to_string();
    }
    let tail: String = {
        let chars: Vec<char> = path.chars().collect();
        chars[chars.len() - (max_chars.saturating_sub(1))..]
            .iter()
            .collect()
    };
    format!("…{tail}")
}

/// Position of the `char`-indexed cursor as (line, display column), with CJK and
/// other wide characters counted as two terminal cells.
fn cursor_display_pos(text: &str, cursor_char: usize) -> (usize, usize) {
    let mut line = 0usize;
    let mut col = 0usize;
    for (index, ch) in text.chars().enumerate() {
        if index == cursor_char {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 0;
        } else {
            col += UnicodeWidthChar::width(ch).unwrap_or(0);
        }
    }
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::{approval_hint_line, cursor_display_pos};

    #[test]
    fn test_approval_hint_line_offers_session_allow_only_when_available() {
        let with_hint = approval_hint_line(Some("tool: write_file"));
        assert!(with_hint.contains("[a] Allow for session (tool: write_file)"));
        assert!(with_hint.contains("[y / Enter] Allow once"));
        assert!(with_hint.contains("[n / Esc] Deny"));

        let without = approval_hint_line(None);
        assert!(!without.contains("[a]"));
        assert!(without.contains("[y / Enter] Allow once"));
        assert!(without.contains("[n / Esc] Deny"));
    }

    #[test]
    fn test_cursor_display_pos_counts_wide_chars_as_two_cells() {
        assert_eq!(cursor_display_pos("", 0), (0, 0));
        assert_eq!(cursor_display_pos("abc", 2), (0, 2));
        assert_eq!(cursor_display_pos("你好", 1), (0, 2));
        assert_eq!(cursor_display_pos("你好", 2), (0, 4));
        assert_eq!(cursor_display_pos("a你b", 2), (0, 3));
        assert_eq!(cursor_display_pos("你好\nab", 4), (1, 1));
        // combining marks take no cell
        assert_eq!(cursor_display_pos("e\u{301}", 2), (0, 1));
    }
}
