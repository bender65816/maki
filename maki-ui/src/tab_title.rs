use std::env;
use std::io::{self, IsTerminal, Write, stdout};
use std::process::{Command as StdCommand, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::process::Command as ProcessCommand;
use tokio::runtime::Handle;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::timeout;

const MAX_TITLE_CHARS: usize = 120;
/// Slot 1 of XTPUSHTITLE/XTPOPTITLE saves and restores the icon/tab title
/// separately from the window title stack (slot 2) managed in `terminal.rs`.
const PUSH_ICON_TITLE_SEQUENCE: &str = "\u{1b}[22;1t";
const CLEAR_ICON_TITLE_SEQUENCE: &str = "\u{1b}]1;\u{7}";
const POP_ICON_TITLE_SEQUENCE: &str = "\u{1b}[23;1t";
const TMUX_CMD_TIMEOUT: Duration = Duration::from_millis(500);
const TMUX_WINDOW_STATE_FORMAT: &str = "#{automatic-rename}\t#{window_name}";
const TMUX_AUTO_RENAME_ON: &str = "1";
const TMUX_PANE_VAR: &str = "TMUX_PANE";
const TMUX_VAR: &str = "TMUX";

#[derive(Debug, Clone, PartialEq, Eq)]
enum OriginalTmuxTitle {
    AutoRename,
    Manual(String),
}

struct TmuxTabTitle {
    pane: String,
    /// Shared with the background worker so `Drop` can restore synchronously
    /// even if the worker was mid-update when the event loop exited.
    original: Arc<Mutex<Option<OriginalTmuxTitle>>>,
    /// `Some(title)` renames the window; `None` restores the saved state.
    /// Using a `watch` channel coalesces bursts of title updates off the UI thread.
    tx: Option<watch::Sender<Option<String>>>,
    worker: Option<JoinHandle<()>>,
}

enum TabTitleMode {
    Tmux(TmuxTabTitle),
    Direct { pushed: bool },
}

/// Mirrors window title updates to the terminal tab or tmux window name and
/// hands the original name back when cleared or when the session exits.
pub(crate) struct TabTitle {
    mode: TabTitleMode,
}

impl TabTitle {
    pub(crate) fn new() -> Self {
        let mode = match tmux_pane_from_env(|key| env::var(key).ok()) {
            Some(pane) => TabTitleMode::Tmux(TmuxTabTitle {
                pane,
                original: Arc::new(Mutex::new(None)),
                tx: None,
                worker: None,
            }),
            None => TabTitleMode::Direct { pushed: false },
        };
        Self { mode }
    }

    pub(crate) fn set(&mut self, title: &str) {
        let sanitized = sanitize_title(title);
        if sanitized.is_empty() {
            match &mut self.mode {
                TabTitleMode::Tmux(tmux) => tmux.clear(),
                TabTitleMode::Direct { .. } => self.restore(),
            }
            return;
        }
        match &mut self.mode {
            TabTitleMode::Tmux(tmux) => tmux.set(sanitized),
            TabTitleMode::Direct { pushed } => {
                if !stdout().is_terminal() {
                    return;
                }
                if !*pushed {
                    let _ = write_stdout(PUSH_ICON_TITLE_SEQUENCE);
                    *pushed = true;
                }
                let _ = write_stdout(&icon_title_sequence(&sanitized));
            }
        }
    }

    pub(crate) fn restore(&mut self) {
        match &mut self.mode {
            TabTitleMode::Tmux(tmux) => tmux.restore(),
            TabTitleMode::Direct { pushed } => {
                if *pushed && stdout().is_terminal() {
                    let _ = write_stdout(CLEAR_ICON_TITLE_SEQUENCE);
                    let _ = write_stdout(POP_ICON_TITLE_SEQUENCE);
                }
                *pushed = false;
            }
        }
    }
}

impl Drop for TabTitle {
    fn drop(&mut self) {
        self.restore();
    }
}

impl TmuxTabTitle {
    fn set(&mut self, title: String) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Some(title));
            return;
        }
        let Ok(handle) = Handle::try_current() else {
            return;
        };
        let (tx, mut rx) = watch::channel(Some(title));
        let pane = self.pane.clone();
        let original = Arc::clone(&self.original);
        let worker = handle.spawn(async move {
            loop {
                let next = rx.borrow_and_update().clone();
                match next {
                    Some(title) => {
                        // Snapshot the window state before the first rename:
                        // `tmux rename-window` implicitly disables `automatic-rename`,
                        // so querying afterward would lose whether it was automatic.
                        let needs_snapshot =
                            original.lock().unwrap_or_else(|e| e.into_inner()).is_none();
                        if needs_snapshot && let Some(state) = query_tmux_window_state(&pane).await
                        {
                            *original.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
                        }
                        run_tmux_async(&["rename-window", "-t", &pane, "--", &title]).await;
                    }
                    None => {
                        let saved = original.lock().unwrap_or_else(|e| e.into_inner()).take();
                        if let Some(state) = saved {
                            restore_tmux_async(&pane, &state).await;
                        }
                    }
                }
                if rx.changed().await.is_err() {
                    break;
                }
            }
        });
        self.tx = Some(tx);
        self.worker = Some(worker);
    }

    fn clear(&mut self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(None);
        }
    }

    fn stop_worker(&mut self) {
        self.tx = None;
        if let Some(worker) = self.worker.take() {
            worker.abort();
        }
    }

    fn restore(&mut self) {
        self.stop_worker();
        let original = self
            .original
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some(original) = original else {
            return;
        };
        // Teardown may run from `Drop` after the runtime stops polling tasks,
        // so run the final restore synchronously.
        match original {
            OriginalTmuxTitle::AutoRename => {
                run_tmux_sync(&["rename-window", "-t", &self.pane, "--", ""]);
                run_tmux_sync(&[
                    "set-window-option",
                    "-t",
                    &self.pane,
                    "automatic-rename",
                    "on",
                ]);
            }
            OriginalTmuxTitle::Manual(name) => {
                run_tmux_sync(&["rename-window", "-t", &self.pane, "--", &name]);
            }
        }
    }
}

fn tmux_pane_from_env(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    get(TMUX_VAR).filter(|v| !v.is_empty())?;
    get(TMUX_PANE_VAR).filter(|v| !v.is_empty())
}

/// Control characters would terminate OSC 1 early or inject escapes; collapsing
/// whitespace and capping length keeps tab bars tidy.
fn sanitize_title(title: &str) -> String {
    let cleaned = title
        .split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    match cleaned.char_indices().nth(MAX_TITLE_CHARS) {
        Some((byte_idx, _)) => cleaned[..byte_idx].to_owned(),
        None => cleaned,
    }
}

fn icon_title_sequence(sanitized: &str) -> String {
    format!("\u{1b}]1;{sanitized}\u{7}")
}

fn parse_tmux_window_state(output: &str) -> Option<OriginalTmuxTitle> {
    let line = output.lines().next()?;
    let (auto_rename, name) = line.split_once('\t')?;
    if auto_rename == TMUX_AUTO_RENAME_ON {
        Some(OriginalTmuxTitle::AutoRename)
    } else {
        Some(OriginalTmuxTitle::Manual(name.to_owned()))
    }
}

async fn query_tmux_window_state(pane: &str) -> Option<OriginalTmuxTitle> {
    let child = ProcessCommand::new("tmux")
        .args([
            "display-message",
            "-p",
            "-t",
            pane,
            TMUX_WINDOW_STATE_FORMAT,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;
    let output = timeout(TMUX_CMD_TIMEOUT, child.wait_with_output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    parse_tmux_window_state(&text)
}

async fn restore_tmux_async(pane: &str, state: &OriginalTmuxTitle) {
    match state {
        OriginalTmuxTitle::AutoRename => {
            run_tmux_async(&["rename-window", "-t", pane, "--", ""]).await;
            run_tmux_async(&["set-window-option", "-t", pane, "automatic-rename", "on"]).await;
        }
        OriginalTmuxTitle::Manual(name) => {
            run_tmux_async(&["rename-window", "-t", pane, "--", name]).await;
        }
    }
}

async fn run_tmux_async(args: &[&str]) {
    let Ok(mut child) = ProcessCommand::new("tmux")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    else {
        return;
    };
    let _ = timeout(TMUX_CMD_TIMEOUT, child.wait()).await;
}

fn run_tmux_sync(args: &[&str]) {
    let _ = StdCommand::new("tmux")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn write_stdout(seq: &str) -> io::Result<()> {
    let mut out = stdout().lock();
    out.write_all(seq.as_bytes()).and_then(|()| out.flush())
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_TITLE_CHARS, OriginalTmuxTitle, TMUX_PANE_VAR, TMUX_VAR, icon_title_sequence,
        parse_tmux_window_state, sanitize_title, tmux_pane_from_env,
    };
    use test_case::test_case;

    #[test_case("maki: fix bug", "maki: fix bug" ; "plain_title")]
    #[test_case("maki:\u{1b}\u{7}fix\n\tbug", "maki: fix bug" ; "strips_controls_and_collapses_whitespace")]
    #[test_case("   \t\n  ", "" ; "whitespace_only_becomes_empty")]
    fn sanitize_title_cases(input: &str, expected: &str) {
        assert_eq!(sanitize_title(input), expected);
    }

    #[test]
    fn sanitize_title_truncates_on_char_boundary() {
        let long = "あ".repeat(MAX_TITLE_CHARS + 10);
        let truncated = sanitize_title(&long);
        assert_eq!(truncated.chars().count(), MAX_TITLE_CHARS);
    }

    #[test]
    fn icon_title_sequence_uses_osc1() {
        assert_eq!(
            icon_title_sequence("maki: demo"),
            "\u{1b}]1;maki: demo\u{7}"
        );
    }

    #[test_case("1\tmaki\n", Some(OriginalTmuxTitle::AutoRename) ; "automatic_rename_enabled")]
    #[test_case("0\tcustom tab\n", Some(OriginalTmuxTitle::Manual("custom tab".into())) ; "manual_window_name")]
    #[test_case("", None ; "empty_output")]
    fn parse_tmux_window_state_cases(output: &str, expected: Option<OriginalTmuxTitle>) {
        assert_eq!(parse_tmux_window_state(output), expected);
    }

    #[test_case(Some("/tmp/tmux"), Some("%0"), Some("%0") ; "tmux_with_pane")]
    #[test_case(Some("/tmp/tmux"), None, None ; "tmux_without_pane")]
    #[test_case(None, Some("%0"), None ; "no_tmux")]
    fn tmux_pane_detection(tmux: Option<&str>, pane: Option<&str>, expected: Option<&str>) {
        let actual = tmux_pane_from_env(|key| match key {
            TMUX_VAR => tmux.map(str::to_owned),
            TMUX_PANE_VAR => pane.map(str::to_owned),
            _ => None,
        });
        assert_eq!(actual.as_deref(), expected);
    }
}
