//! Deterministic soft-wrapped transcript layout shared by rendering and mouse selection.
//!
//! Pure data + pure functions: no terminal I/O, no crossterm event types. Both the
//! visible window and the selection highlight/extraction come from the same
//! `WrappedTranscript`, so wrap points can never disagree with mouse coordinates.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthChar;

/// Document-level visual coordinate (independent of scrolling):
/// `(visual_line_index, display_col)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DocPos {
    pub line: usize,
    pub col: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub anchor: DocPos,
    pub active: DocPos,
}

impl Selection {
    pub fn normalized(&self) -> (DocPos, DocPos) {
        if self.anchor <= self.active {
            (self.anchor, self.active)
        } else {
            (self.active, self.anchor)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.anchor == self.active
    }
}

#[derive(Debug, Clone)]
pub struct CharCell {
    pub ch: char,
    pub style: Style,
    /// Start column within this visual line (0-based).
    pub col_start: u16,
    /// 0 / 1 / 2 terminal cells.
    pub width: u8,
}

#[derive(Debug, Clone)]
pub struct VisualLine {
    pub cells: Vec<CharCell>,
    /// `true` when this row is a soft wrap of the previous row: no `'\n'` between them.
    pub soft_wrapped: bool,
}

impl VisualLine {
    /// Build a ratatui line, merging runs of equal style; cells inside `highlight_cols`
    /// (inclusive range) get `Modifier::REVERSED` added on top of their style.
    pub fn to_ratatui_line(&self, highlight_cols: Option<(u16, u16)>) -> Line<'static> {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut run_text = String::new();
        let mut run_style: Option<Style> = None;
        let mut follow_selected = false;

        for cell in &self.cells {
            let selected = match highlight_cols {
                None => false,
                Some((lo, hi)) => {
                    if cell.width == 0 {
                        follow_selected
                    } else {
                        let cell_end = cell.col_start + cell.width as u16 - 1;
                        let hit = cell.col_start <= hi && cell_end >= lo;
                        follow_selected = hit;
                        hit
                    }
                }
            };

            let mut style = cell.style;
            if selected {
                style = style.add_modifier(Modifier::REVERSED);
            }

            match run_style {
                Some(current) if current == style => run_text.push(cell.ch),
                Some(current) => {
                    spans.push(Span::styled(std::mem::take(&mut run_text), current));
                    run_text.push(cell.ch);
                    run_style = Some(style);
                }
                None => {
                    run_text.push(cell.ch);
                    run_style = Some(style);
                }
            }
        }
        if let Some(style) = run_style {
            spans.push(Span::styled(run_text, style));
        }
        Line::from(spans)
    }
}

#[derive(Debug, Clone, Default)]
pub struct WrappedTranscript {
    pub lines: Vec<VisualLine>,
    pub width: u16,
}

impl WrappedTranscript {
    /// Deterministically wrap logical lines to `width` terminal cells.
    ///
    /// Wide characters (CJK, width 2) are never split across rows: when only one cell is
    /// left on the current row the whole character moves to the next row. Each logical
    /// line produces at least one visual line (empty lines become an empty row).
    pub fn from_lines(lines: &[Line<'_>], width: u16) -> Self {
        if width == 0 {
            return Self {
                lines: Vec::new(),
                width: 0,
            };
        }

        let mut visual_lines: Vec<VisualLine> = Vec::new();
        for logical in lines {
            let mut current = VisualLine {
                cells: Vec::new(),
                soft_wrapped: false,
            };
            let mut cur_col: u16 = 0;

            for span in &logical.spans {
                let style = span.style;
                for ch in expand_tabs(&span.content) {
                    let w = UnicodeWidthChar::width(ch).unwrap_or(0) as u16;
                    if cur_col > 0 && cur_col.saturating_add(w) > width {
                        visual_lines.push(current);
                        current = VisualLine {
                            cells: Vec::new(),
                            soft_wrapped: true,
                        };
                        cur_col = 0;
                    }
                    current.cells.push(CharCell {
                        ch,
                        style,
                        col_start: cur_col,
                        width: w as u8,
                    });
                    cur_col = cur_col.saturating_add(w);
                }
            }
            visual_lines.push(current);
        }

        Self {
            lines: visual_lines,
            width,
        }
    }

    /// Inclusive column range highlighted on `row`, or `None` when the row is outside the
    /// selection or the selection is empty.
    pub fn row_highlight(&self, sel: Selection, row: usize) -> Option<(u16, u16)> {
        if sel.is_empty() || self.lines.is_empty() || self.width == 0 {
            return None;
        }
        let last = self.lines.len() - 1;
        let (start, end) = sel.normalized();
        let start_line = start.line.min(last);
        let end_line = end.line.min(last);
        if row < start_line || row > end_line {
            return None;
        }
        let lo = if row == start_line { start.col } else { 0 };
        let hi = if row == end_line { end.col } else { u16::MAX };
        Some((lo, hi))
    }

    /// Extract the selected text. Soft-wrapped rows join without a newline; real line
    /// breaks keep `'\n'`. Columns beyond a row's text simply select nothing extra.
    pub fn extract_text(&self, sel: Selection) -> String {
        if sel.is_empty() || self.lines.is_empty() {
            return String::new();
        }
        let last = self.lines.len() - 1;
        let (start, end) = sel.normalized();
        let start_line = start.line.min(last);
        let end_line = end.line.min(last);

        let mut out = String::new();
        for (row, visual) in self
            .lines
            .iter()
            .enumerate()
            .take(end_line + 1)
            .skip(start_line)
        {
            if row > start_line && !visual.soft_wrapped {
                out.push('\n');
            }
            let (col_lo, col_hi) = if start_line == end_line {
                (start.col, end.col)
            } else if row == start_line {
                (start.col, u16::MAX)
            } else if row == end_line {
                (0, end.col)
            } else {
                (0, u16::MAX)
            };

            let mut follow_selected = false;
            for cell in &visual.cells {
                if cell.width == 0 {
                    if follow_selected {
                        out.push(cell.ch);
                    }
                    continue;
                }
                let cell_end = cell.col_start + cell.width as u16 - 1;
                let hit = cell.col_start <= col_hi && cell_end >= col_lo;
                follow_selected = hit;
                if hit {
                    out.push(cell.ch);
                }
            }
        }
        out
    }
}

/// Expand `\t` into four spaces so tab stops never drift between rows.
fn expand_tabs(text: &str) -> Vec<char> {
    let mut chars = Vec::with_capacity(text.chars().count());
    for ch in text.chars() {
        if ch == '\t' {
            chars.extend([' '; 4]);
        } else {
            chars.push(ch);
        }
    }
    chars
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::style::Color;

    fn sel(a_line: usize, a_col: u16, b_line: usize, b_col: u16) -> Selection {
        Selection {
            anchor: DocPos {
                line: a_line,
                col: a_col,
            },
            active: DocPos {
                line: b_line,
                col: b_col,
            },
        }
    }

    fn row_text(wrapped: &WrappedTranscript, row: usize) -> String {
        wrapped.lines[row].cells.iter().map(|c| c.ch).collect()
    }

    #[test]
    fn test_wrap_and_extract_cjk_wide_chars_and_soft_wrap() {
        // Card example: width 6, "你好世界" (8 cells) -> "你好世" / "界"
        let wrapped = WrappedTranscript::from_lines(&[Line::from("你好世界")], 6);
        assert_eq!(wrapped.lines.len(), 2);
        assert_eq!(row_text(&wrapped, 0), "你好世");
        assert_eq!(row_text(&wrapped, 1), "界");
        assert!(!wrapped.lines[0].soft_wrapped);
        assert!(wrapped.lines[1].soft_wrapped);
        // the wide char on the wrapped row starts at column 0 and keeps its width
        assert_eq!(wrapped.lines[1].cells[0].col_start, 0);
        assert_eq!(wrapped.lines[1].cells[0].width, 2);
        // selecting across the soft wrap must not introduce a newline
        assert_eq!(wrapped.extract_text(sel(0, 0, 1, 1)), "你好世界");

        // Mixed text with a real line break after it, width 6:
        // "a你好" (1+2+2=5 cells), then "世"(wraps: 5+2 > 6) "界b" on the next row.
        let lines = vec![Line::from("a你好世界b"), Line::from("第二行")];
        let wrapped = WrappedTranscript::from_lines(&lines, 6);
        assert_eq!(row_text(&wrapped, 0), "a你好");
        assert_eq!(row_text(&wrapped, 1), "世界b");
        assert_eq!(row_text(&wrapped, 2), "第二行");
        assert!(wrapped.lines[1].soft_wrapped);
        assert!(!wrapped.lines[2].soft_wrapped);

        // across the soft wrap: no '\n'
        assert_eq!(wrapped.extract_text(sel(0, 0, 1, 4)), "a你好世界b");
        // across the real newline: '\n' is kept
        assert_eq!(wrapped.extract_text(sel(0, 0, 2, 2)), "a你好世界b\n第二");

        // both halves of a wide char select the whole character
        // row 0: a@0 你@1-2 好@3-4
        assert_eq!(wrapped.extract_text(sel(0, 1, 0, 2)), "你");
        // selecting only the second cell of 你 still yields the full char
        assert_eq!(wrapped.extract_text(sel(0, 2, 0, 1)), "你");
        assert_eq!(wrapped.extract_text(sel(0, 2, 0, 3)), "你好");
        // dragging past the end of a row selects nothing extra
        assert_eq!(wrapped.extract_text(sel(0, 0, 0, 40)), "a你好");
        // empty input width yields nothing
        let empty = WrappedTranscript::from_lines(&lines, 0);
        assert!(empty.lines.is_empty());
        assert_eq!(empty.extract_text(sel(0, 0, 0, 1)), "");
    }

    #[test]
    fn test_extract_reverse_drag_and_empty_selection() {
        let lines = vec![Line::from("hello"), Line::from("wörld")];
        let wrapped = WrappedTranscript::from_lines(&lines, 20);
        assert_eq!(wrapped.lines.len(), 2);

        let forward = sel(0, 1, 1, 1); // "ello\nwö"
        let backward = sel(1, 1, 0, 1);
        assert_eq!(
            wrapped.extract_text(forward),
            wrapped.extract_text(backward)
        );
        assert_eq!(wrapped.extract_text(forward), "ello\nwö");
        assert_eq!(forward.normalized(), backward.normalized());
        assert_eq!(forward.normalized().0, DocPos { line: 0, col: 1 });

        // plain click without drag: empty text
        let click = sel(1, 3, 1, 3);
        assert!(click.is_empty());
        assert_eq!(wrapped.extract_text(click), String::new());

        // out-of-range lines are clamped to the last row without panicking
        let clamped = wrapped.extract_text(sel(99, 0, 99, 5));
        assert_eq!(clamped, "wörld");
    }

    #[test]
    fn test_highlight_cells_mark_reversed_style() {
        let red = Style::default().fg(Color::Red);
        let line = Line::from(vec![Span::styled("ab", red), Span::raw("cd")]);
        let wrapped = WrappedTranscript::from_lines(&[line], 20);
        let visual = &wrapped.lines[0];
        // "ab" @0,1 ; "cd" @2,3 -> highlight cols 1..=2
        let rendered = visual.to_ratatui_line(Some((1, 2)));
        let mut flags: Vec<(char, bool, Option<Color>)> = Vec::new();
        for span in &rendered.spans {
            for ch in span.content.chars() {
                flags.push((
                    ch,
                    span.style.add_modifier.contains(Modifier::REVERSED),
                    span.style.fg,
                ));
            }
        }
        assert_eq!(
            flags,
            vec![
                ('a', false, Some(Color::Red)),
                ('b', true, Some(Color::Red)),
                ('c', true, None),
                ('d', false, None),
            ]
        );

        // no highlight -> nothing reversed
        let plain = visual.to_ratatui_line(None);
        assert!(
            plain
                .spans
                .iter()
                .all(|s| !s.style.add_modifier.contains(Modifier::REVERSED))
        );

        // row_highlight only covers rows inside the selection
        let selection = sel(0, 1, 0, 2);
        assert_eq!(wrapped.row_highlight(selection, 0), Some((1, 2)));
        assert_eq!(wrapped.row_highlight(selection, 1), None);
        assert_eq!(wrapped.row_highlight(sel(0, 0, 0, 0), 0), None);
    }
}
