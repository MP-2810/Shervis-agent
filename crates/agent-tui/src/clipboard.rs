//! Clipboard via OSC 52 escape sequences, with a tiny pure-Rust Base64 encoder.
//! No native clipboard libraries, no `unsafe`.

use std::io::Write;

/// Raw payload bytes accepted before truncation (UTF-8 char boundary safe).
pub const MAX_OSC52_RAW_BYTES: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyOutcome {
    pub bytes_copied: usize,
    pub chars_copied: usize,
    pub truncated: bool,
}

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 Base64 with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(BASE64_TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(BASE64_TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64_TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64_TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Truncate to at most `max_bytes`, backing up to a UTF-8 char boundary.
fn truncate_utf8(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}

/// Build the OSC 52 sequence for `text`.
///
/// Plain terminal: `ESC ] 52 ; c ; <b64> BEL`.
/// Inside tmux: the same sequence wrapped in a DCS passthrough with an extra ESC.
pub fn build_osc52_sequence(text: &str, in_tmux: bool) -> (String, CopyOutcome) {
    let (kept, truncated) = truncate_utf8(text, MAX_OSC52_RAW_BYTES);
    let outcome = CopyOutcome {
        bytes_copied: kept.len(),
        chars_copied: kept.chars().count(),
        truncated,
    };
    let payload = base64_encode(kept.as_bytes());
    let sequence = if in_tmux {
        format!("\x1bPtmux;\x1b\x1b]52;c;{payload}\x07\x1b\\")
    } else {
        format!("\x1b]52;c;{payload}\x07")
    };
    (sequence, outcome)
}

/// Write the OSC 52 sequence to `writer` (main passes `&mut std::io::stdout()`) and flush.
pub fn write_osc52(writer: &mut impl Write, text: &str) -> std::io::Result<CopyOutcome> {
    let in_tmux = std::env::var_os("TMUX").is_some();
    let (sequence, outcome) = build_osc52_sequence(text, in_tmux);
    writer.write_all(sequence.as_bytes())?;
    writer.flush()?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_encode_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode("你好".as_bytes()), "5L2g5aW9");
        assert_eq!(base64_encode(b"Shervis-agent"), "U2hlcnZpcy1hZ2VudA==");
    }

    #[test]
    fn test_osc52_sequence_plain_tmux_and_truncation() {
        let (plain, outcome) = build_osc52_sequence("hi", false);
        assert!(plain.starts_with("\x1b]52;c;"));
        assert!(plain.ends_with("\x07"));
        assert_eq!(plain, format!("\x1b]52;c;{}\x07", base64_encode(b"hi")));
        assert_eq!(
            outcome,
            CopyOutcome {
                bytes_copied: 2,
                chars_copied: 2,
                truncated: false
            }
        );

        let (tmux, _) = build_osc52_sequence("hi", true);
        assert!(tmux.starts_with("\x1bPtmux;\x1b\x1b]52;c;"));
        assert!(tmux.ends_with("\x1b\\"));
        assert!(tmux.contains(&base64_encode(b"hi")));

        // 30_000 Chinese chars = 90_000 bytes > 65_536: must cut on a char boundary.
        let big = "你".repeat(30_000);
        let (sequence, outcome) = build_osc52_sequence(&big, false);
        assert!(outcome.truncated);
        assert!(outcome.bytes_copied <= MAX_OSC52_RAW_BYTES);
        assert_eq!(outcome.bytes_copied % 3, 0);
        assert_eq!(outcome.bytes_copied, outcome.chars_copied * 3);
        assert!(big.is_char_boundary(outcome.bytes_copied));
        let payload = sequence
            .strip_prefix("\x1b]52;c;")
            .and_then(|rest| rest.strip_suffix("\x07"))
            .expect("plain OSC 52 framing");
        assert_eq!(payload.len(), outcome.bytes_copied / 3 * 4);

        let mut sink: Vec<u8> = Vec::new();
        let written = write_osc52(&mut sink, "copy me").expect("write to memory sink");
        assert_eq!(written.chars_copied, 7);
        assert!(!written.truncated);
        assert!(
            String::from_utf8(sink)
                .expect("utf-8")
                .contains(&base64_encode(b"copy me"))
        );
    }
}
