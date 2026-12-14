use std::env;
use std::fmt::Write as _;
use std::num::NonZeroU16;
use std::ops::{Range, RangeInclusive};
use std::sync::LazyLock;

use ratatui::buffer::{Buffer, Cell, CellDiffOption};
use ratatui::layout::Rect;
use ratatui::text::Line;
use ratatui::widgets::{Paragraph, Widget, Wrap};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::wrap::Measure;

const HTTP_SCHEME: &str = "http://";
const HTTPS_SCHEME: &str = "https://";
const SCHEME_SEP: &str = "://";
const HTTP_PREFIX: &str = "http";
const STY_VAR: &str = "STY";
const TMUX_VAR: &str = "TMUX";
const TERM_VAR: &str = "TERM";
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const OSC8_OVERHEAD: usize = 36;
const URL_PRINTABLE_ASCII: RangeInclusive<u8> = b'!'..=b'~';
const DISALLOWED_URL_BYTES: &[u8] = b"<>\"`\\{}|^";
const TRAILING_PUNCT: &[u8] = b".,;:!?'\"";

static SUPPORTS_OSC8: LazyLock<bool> = LazyLock::new(|| {
    supports_osc8_from_env(|key| env::var_os(key).map(|value| value.to_string_lossy().into()))
});

/// GNU screen (without tmux) and dumb/linux consoles render OSC 8 payloads
/// as garbage text, so skip link wrapping there.
fn supports_osc8_from_env(get: impl Fn(&str) -> Option<String>) -> bool {
    if get(STY_VAR).is_some() && get(TMUX_VAR).is_none() {
        return false;
    }
    !matches!(get(TERM_VAR).as_deref(), Some("dumb" | "linux"))
}

pub(crate) fn annotate_paragraph(lines: &[Line<'static>], skip: u16, area: Rect, buf: &mut Buffer) {
    if !*SUPPORTS_OSC8 {
        return;
    }
    annotate_paragraph_unchecked(lines, skip, area, buf);
}

fn annotate_paragraph_unchecked(lines: &[Line<'static>], skip: u16, area: Rect, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 || !lines.iter().any(line_has_url_candidate) {
        return;
    }

    let mut measure = Measure::new(area.width);
    let mut doc_row: u16 = 0;
    let visible_end = skip.saturating_add(area.height);

    for line in lines {
        let line_rows = measure.rows(line);
        let line_end = doc_row.saturating_add(line_rows);
        if line_end > skip && doc_row < visible_end && line_has_url_candidate(line) {
            annotate_line(line, doc_row, line_rows, skip, area, buf);
        }
        doc_row = line_end;
        if doc_row >= visible_end {
            break;
        }
    }
}

/// Fast-path filter so non-URL lines avoid joining spans into a String.
/// Multi-span lines also check for `http` because syntax highlighting can
/// split `https` and `://` into separate spans.
fn line_has_url_candidate(line: &Line<'_>) -> bool {
    line.spans.iter().any(|span| {
        span.content.contains(SCHEME_SEP)
            || (line.spans.len() > 1 && span.content.contains(HTTP_PREFIX))
    })
}

fn annotate_line(
    line: &Line<'static>,
    doc_row: u16,
    line_rows: u16,
    skip: u16,
    area: Rect,
    buf: &mut Buffer,
) {
    let mut text = String::new();
    for span in &line.spans {
        text.push_str(span.content.as_ref());
    }
    let urls = find_urls(&text);
    if urls.is_empty() {
        return;
    }

    let ids: Vec<u64> = urls
        .iter()
        .enumerate()
        .map(|(occ, range)| link_id(&text[range.clone()], doc_row, occ))
        .collect();

    let max_width = usize::from(area.width);
    let mut graphemes = text
        .grapheme_indices(true)
        .filter(|(_, g)| !is_dropped_or_whitespace(g, max_width));

    let skip_in_line = skip.saturating_sub(doc_row);
    let vis_rows_end = (skip.saturating_add(area.height) - doc_row).min(line_rows);
    // When the top of a wrapped line is scrolled off-screen, re-render just
    // this line into a scratch buffer so we walk past the clipped rows with
    // ratatui's exact wrap breaks before annotating the visible tail.
    let scratch = (skip_in_line > 0).then(|| {
        let scratch_area = Rect::new(0, 0, area.width, line_rows);
        let mut scratch_buf = Buffer::empty(scratch_area);
        Paragraph::new(line.clone())
            .wrap(Wrap { trim: false })
            .render(scratch_area, &mut scratch_buf);
        scratch_buf
    });

    let mut url_idx = 0;
    for r in 0..vis_rows_end {
        let mut x: u16 = 0;
        while x < area.width {
            let Some(sym) = (if let Some(ref scratch_buf) = scratch {
                scratch_buf.cell((x, r)).map(Cell::symbol)
            } else {
                buf.cell((area.x + x, area.y + (doc_row + r - skip)))
                    .map(Cell::symbol)
            }) else {
                return;
            };
            let cell_w = (sym.width() as u16).max(1);
            if sym.chars().all(char::is_whitespace) {
                x = x.saturating_add(cell_w);
                continue;
            }
            let Some((byte_start, g)) = graphemes.next() else {
                return;
            };
            // Bail if the rendered buffer ever diverges from our grapheme walk
            // rather than attaching a URL to the wrong cells.
            if sym != g {
                return;
            }
            while url_idx < urls.len() && byte_start >= urls[url_idx].end {
                url_idx += 1;
            }
            if r >= skip_in_line && url_idx < urls.len() && byte_start >= urls[url_idx].start {
                let screen_y = area.y + (doc_row + r - skip);
                if let Some(cell) = buf.cell_mut((area.x + x, screen_y)) {
                    wrap_cell(cell, ids[url_idx], &text[urls[url_idx].clone()]);
                }
            }
            x = x.saturating_add(cell_w);
        }
    }
}

fn is_dropped_or_whitespace(grapheme: &str, max_width: usize) -> bool {
    grapheme
        .chars()
        .all(|c| c.is_whitespace() || c.is_control())
        || grapheme.width() > max_width
        || grapheme.width() == 0
}

fn find_urls(text: &str) -> Vec<Range<usize>> {
    let mut urls = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0;

    while pos < bytes.len() {
        let Some(rel) = find_next_scheme(&text[pos..]) else {
            break;
        };
        let start = pos + rel;
        let scheme_len = if text[start..].starts_with(HTTPS_SCHEME) {
            HTTPS_SCHEME.len()
        } else {
            HTTP_SCHEME.len()
        };
        let mut end = start + scheme_len;
        while end < bytes.len() && is_url_byte(bytes[end]) {
            end += 1;
        }
        end = trim_trailing_url_punct(&text[start..end]) + start;
        if end > start + scheme_len {
            urls.push(start..end);
            pos = end;
        } else {
            pos = start + scheme_len;
        }
    }

    urls
}

fn find_next_scheme(s: &str) -> Option<usize> {
    match (s.find(HTTP_SCHEME), s.find(HTTPS_SCHEME)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn is_url_byte(b: u8) -> bool {
    URL_PRINTABLE_ASCII.contains(&b) && !DISALLOWED_URL_BYTES.contains(&b)
}

/// Strip sentence punctuation and unmatched closing delimiters (`)`, `]`) so
/// prose like `(https://example.com/foo).` and `[docs](https://...)` resolve
/// cleanly while preserving balanced parens in URLs like Wikipedia links.
fn trim_trailing_url_punct(candidate: &str) -> usize {
    let bytes = candidate.as_bytes();
    let mut end = bytes.len();
    loop {
        if end == 0 {
            break;
        }
        let last = bytes[end - 1];
        if TRAILING_PUNCT.contains(&last) {
            end -= 1;
            continue;
        }
        if last == b')' && count_byte(&bytes[..end], b')') > count_byte(&bytes[..end], b'(') {
            end -= 1;
            continue;
        }
        if last == b']' && count_byte(&bytes[..end], b']') > count_byte(&bytes[..end], b'[') {
            end -= 1;
            continue;
        }
        break;
    }
    end
}

fn count_byte(bytes: &[u8], target: u8) -> usize {
    bytes.iter().filter(|&&b| b == target).count()
}

fn link_id(url: &str, doc_row: u16, occurrence: usize) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &b in url.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for b in doc_row.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for b in occurrence.to_le_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Wrap each cell in its own open/close OSC 8 sequence with a shared `id=`.
/// Ratatui's diff renderer can redraw individual cells on later frames without
/// touching neighbors, so self-contained cells avoid dangling link state while
/// terminals still group wrapped rows under the same `id=`. `ForcedWidth` keeps
/// ratatui's cursor advance equal to the visible glyph width.
fn wrap_cell(cell: &mut Cell, id: u64, url: &str) {
    let sym = cell.symbol().to_owned();
    let width = NonZeroU16::new(sym.width() as u16).unwrap_or(NonZeroU16::MIN);
    let mut wrapped = String::with_capacity(OSC8_OVERHEAD + url.len() + sym.len());
    let _ = write!(
        wrapped,
        "\u{1b}]8;id={id:016x};{url}\u{7}{sym}\u{1b}]8;;\u{7}"
    );
    cell.set_symbol(&wrapped)
        .set_diff_option(CellDiffOption::ForcedWidth(width));
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::{Buffer, CellDiffOption};
    use ratatui::layout::Rect;
    use ratatui::text::{Line, Span};
    use ratatui::widgets::{Paragraph, Widget, Wrap};
    use test_case::test_case;

    use super::{annotate_paragraph_unchecked, find_urls, supports_osc8_from_env};

    fn url_slices(text: &str) -> Vec<&str> {
        find_urls(text).into_iter().map(|r| &text[r]).collect()
    }

    #[test_case("See https://example.com/a/b.", &["https://example.com/a/b"] ; "strips_trailing_period")]
    #[test_case("(https://example.com/foo).", &["https://example.com/foo"] ; "strips_unbalanced_paren_and_period")]
    #[test_case("https://en.wikipedia.org/wiki/Rust_(lang)", &["https://en.wikipedia.org/wiki/Rust_(lang)"] ; "keeps_balanced_parens")]
    #[test_case("[docs](https://maki.sh/docs/intro)", &["https://maki.sh/docs/intro"] ; "extracts_markdown_link_url")]
    #[test_case("http://a.test and https://b.test/x", &["http://a.test", "https://b.test/x"] ; "multiple_urls_on_one_line")]
    #[test_case("bare https:// ignored", &[] ; "scheme_without_host_ignored")]
    fn find_urls_extracts_clean_targets(input: &str, expected: &[&str]) {
        assert_eq!(url_slices(input), expected);
    }

    #[test_case(&[("TERM", "tmux-256color")], true ; "tmux_enabled")]
    #[test_case(&[("TERM", "xterm-256color")], true ; "xterm_enabled")]
    #[test_case(&[("TERM", "dumb")], false ; "dumb_disabled")]
    #[test_case(&[("TERM", "linux")], false ; "linux_console_disabled")]
    #[test_case(&[("STY", "1.pts"), ("TERM", "screen")], false ; "gnu_screen_disabled")]
    fn supports_osc8_env_cases(env: &[(&str, &str)], expected: bool) {
        let actual = supports_osc8_from_env(|key| {
            env.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_owned())
        });
        assert_eq!(actual, expected);
    }

    #[test]
    fn wrapped_url_annotates_all_rows_with_shared_id_and_full_url() {
        let url = "https://example.com/very/long/path/to/file.rs";
        let lines = vec![Line::from(vec![
            Span::raw("See "),
            Span::raw(url),
            Span::raw(" now"),
        ])];
        let area = Rect::new(0, 0, 20, 4);
        let mut buf = Buffer::empty(area);
        Paragraph::new(lines.clone())
            .wrap(Wrap { trim: false })
            .render(area, &mut buf);
        annotate_paragraph_unchecked(&lines, 0, area, &mut buf);

        let mut linked_chars = String::new();
        let mut seen_rows = Vec::new();
        let mut seen_prefix: Option<String> = None;
        for y in 0..area.height {
            for x in 0..area.width {
                let cell = &buf[(x, y)];
                let sym = cell.symbol();
                if let Some(rest) = sym.strip_prefix("\u{1b}]8;") {
                    assert!(matches!(cell.diff_option, CellDiffOption::ForcedWidth(_)));
                    let (header, tail) = rest.split_once('\u{7}').unwrap();
                    let ch = tail.strip_suffix("\u{1b}]8;;\u{7}").unwrap();
                    assert!(header.ends_with(&format!(";{url}")));
                    match &seen_prefix {
                        Some(prev) => assert_eq!(prev, header),
                        None => seen_prefix = Some(header.to_owned()),
                    }
                    linked_chars.push_str(ch);
                    if seen_rows.last() != Some(&y) {
                        seen_rows.push(y);
                    }
                }
            }
        }
        assert_eq!(linked_chars, url);
        assert!(seen_rows.len() >= 2, "URL must span multiple rows");
    }

    #[test]
    fn top_clipped_wrapped_url_preserves_full_target_on_visible_tail() {
        let url = "https://example.com/abcdefghijklmnop/qrstuvwxyz";
        let lines = vec![Line::from(url.to_owned())];
        let area = Rect::new(0, 0, 20, 2);
        let mut buf = Buffer::empty(area);
        Paragraph::new(lines.clone())
            .wrap(Wrap { trim: false })
            .scroll((1, 0))
            .render(area, &mut buf);
        annotate_paragraph_unchecked(&lines, 1, area, &mut buf);

        let mut tail = String::new();
        for y in 0..area.height {
            for x in 0..area.width {
                let sym = buf[(x, y)].symbol();
                if let Some(rest) = sym.strip_prefix("\u{1b}]8;") {
                    let (header, after) = rest.split_once('\u{7}').unwrap();
                    assert!(header.ends_with(&format!(";{url}")));
                    tail.push_str(after.strip_suffix("\u{1b}]8;;\u{7}").unwrap());
                }
            }
        }
        assert_eq!(tail, &url[20..]);
    }

    #[test]
    fn wide_chars_before_url_do_not_shift_annotation() {
        let url = "https://example.com/ok";
        let lines = vec![Line::from(format!("日本語 {url} end"))];
        let area = Rect::new(0, 0, 18, 3);
        let mut buf = Buffer::empty(area);
        Paragraph::new(lines.clone())
            .wrap(Wrap { trim: false })
            .render(area, &mut buf);
        annotate_paragraph_unchecked(&lines, 0, area, &mut buf);

        let mut linked = String::new();
        for y in 0..area.height {
            for x in 0..area.width {
                let sym = buf[(x, y)].symbol();
                if let Some(rest) = sym.strip_prefix("\u{1b}]8;") {
                    let (_, after) = rest.split_once('\u{7}').unwrap();
                    linked.push_str(after.strip_suffix("\u{1b}]8;;\u{7}").unwrap());
                }
            }
        }
        assert_eq!(linked, url);
    }
}
