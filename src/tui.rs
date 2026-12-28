mod layout;

use layout::{
    CODE_WIDTH, COUNT_WIDTH, ColumnSpec, DURATION_WIDTH, EFFORT_WIDTH, EGRESS_MAX_WIDTH,
    EGRESS_MIN_WIDTH, ENDPOINT_WIDE_WIDTH, ENDPOINT_WIDTH, ERROR_WIDTH, ID_WIDTH, LayoutTier,
    MODEL_MEDIUM_WIDTH, MODEL_NARROW_WIDTH, MODEL_WIDE_WIDTH, PROJECT_MEDIUM_WIDTH,
    PROJECT_WIDE_WIDTH, PROVIDER_WIDTH, RATE_WIDTH, STATUS_WIDTH, TIME_WIDTH, TOKEN_WIDTH,
};

use std::{
    collections::HashMap,
    io::{self, Stdout},
    sync::mpsc,
    time::{Duration, SystemTime},
};

use crossterm::{
    event::{self, Event, KeyCode, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use jiff::{Timestamp, Zoned, tz::TimeZone};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Cell, Clear, Paragraph, Row, Table, TableState, Wrap},
};
use tokio::sync::oneshot;

use crate::{
    monitor::snapshot::{
        ActiveSnapshot, CompletedSnapshot, MonitorSnapshot, SessionSnapshot, SnapshotUpdate,
    },
    monitor::{
        EgressState, MockMonitor, MonitorHandle, ProviderCredits, ProviderQuota,
        ProviderQuotaWindow, ProviderResetCredits, SESSION_TOKEN_BUCKET_SECS,
    },
    paths,
    registry::Registry,
};

const TEAL: Color = Color::Rgb(78, 201, 176);
const WHITE: Color = Color::Rgb(240, 244, 248);
const DIM_WHITE: Color = Color::Rgb(180, 190, 200);
const SEPARATOR: Color = Color::Rgb(72, 74, 82);
const BG: Color = Color::Rgb(18, 18, 22);
const PANEL_BG: Color = Color::Rgb(22, 22, 27);
const SELECTED_BG: Color = Color::Rgb(42, 45, 54);
const GREEN: Color = Color::Rgb(120, 200, 120);
const RED: Color = Color::Rgb(220, 120, 120);
const YELLOW: Color = Color::Rgb(220, 200, 100);
const BLUE: Color = Color::Rgb(120, 170, 230);
const PURPLE: Color = Color::Rgb(190, 140, 240);
const DIM: Color = Color::Rgb(100, 104, 114);
const SESSION_SPARKLINE_MIN_WIDTH: u16 = 170;
const SESSION_SPARKLINE_MAX_TOKENS: u64 = 4_000;

pub struct MonitorUiConfig<'a> {
    pub listen_url: String,
    pub port: u16,
    pub registry: &'a Registry,
    pub shutdown: Option<oneshot::Sender<()>>,
    pub shutdown_complete: Option<mpsc::Receiver<()>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitorExit {
    ShutdownComplete,
    ForceQuit,
    Detached,
}

pub fn run_monitor(
    handle: MonitorHandle,
    config: MonitorUiConfig<'_>,
) -> Result<MonitorExit, anyhow::Error> {
    run_monitor_loop(
        || SnapshotUpdate::Live(handle.snapshot().into()),
        UiSession::from(config),
    )
}

pub fn run_attached_monitor(
    snapshot: impl FnMut() -> SnapshotUpdate,
    listen_url: String,
) -> Result<MonitorExit, anyhow::Error> {
    let setup_text = format!(
        "Attached to {listen_url}\nClosing this dashboard leaves the proxy running.\nConfigure providers and authentication in the proxy service."
    );
    run_monitor_loop(
        snapshot,
        UiSession {
            listen_url,
            setup_text,
            shutdown: None,
            shutdown_complete: None,
        },
    )
}

pub fn run_mock_monitor(port: u16, registry: &Registry) -> Result<(), anyhow::Error> {
    let mut monitor = MockMonitor::new();
    run_monitor_loop(
        move || SnapshotUpdate::Live(monitor.snapshot().into()),
        UiSession {
            listen_url: "mock://tui-demo".to_string(),
            setup_text: mock_setup_text(port, registry),
            shutdown: None,
            shutdown_complete: None,
        },
    )
    .map(|_| ())
}

struct UiSession {
    listen_url: String,
    setup_text: String,
    shutdown: Option<oneshot::Sender<()>>,
    shutdown_complete: Option<mpsc::Receiver<()>>,
}

impl From<MonitorUiConfig<'_>> for UiSession {
    fn from(config: MonitorUiConfig<'_>) -> Self {
        Self {
            setup_text: setup_text(config.port, config.registry),
            listen_url: config.listen_url,
            shutdown: config.shutdown,
            shutdown_complete: config.shutdown_complete,
        }
    }
}

fn run_monitor_loop(
    mut snapshot: impl FnMut() -> SnapshotUpdate,
    config: UiSession,
) -> Result<MonitorExit, anyhow::Error> {
    let mut terminal = setup_terminal()?;
    let _guard = TerminalGuard;
    let mut app = MonitorApp {
        listen_url: config.listen_url,
        setup_text: config.setup_text,
        show_setup: false,
        show_help: false,
        detail: None,
        focus: FocusPane::Sessions,
        selected: 0,
        recent_selected: 0,
        tick: 0,
        phase: MonitorPhase::Running,
        shutdown: config.shutdown,
        shutdown_complete: config.shutdown_complete,
    };

    let run_result = run_monitor_events(&mut terminal, &mut snapshot, &mut app);
    if run_result.is_err() {
        app.begin_shutdown();
        let state = snapshot();
        let _ = terminal.draw(|frame| render(frame, &mut app, state.snapshot()));
        app.wait_for_shutdown_completion();
    }
    let cursor_result = terminal.show_cursor();
    let exit = run_result?;
    cursor_result?;
    Ok(exit)
}

fn run_monitor_events(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    mut snapshot: impl FnMut() -> SnapshotUpdate,
    app: &mut MonitorApp,
) -> Result<MonitorExit, anyhow::Error> {
    loop {
        let update = snapshot();
        let state = update.snapshot();
        app.clamp_selection(state.sessions.len(), state.recent.len());
        app.tick = app.tick.wrapping_add(1);
        terminal.draw(|frame| {
            render(frame, app, state);
            if let Some(error) = update.connection_error() {
                let area = frame.area();
                let banner = Rect::new(
                    area.x,
                    area.y + area.height.saturating_sub(1),
                    area.width,
                    1,
                );
                frame.render_widget(
                    Paragraph::new(format!("Reconnecting; showing last snapshot: {error}"))
                        .style(Style::default().fg(YELLOW).bg(BG)),
                    banner,
                );
            }
        })?;
        if app.shutdown_is_complete() {
            return Ok(MonitorExit::ShutdownComplete);
        }
        if event::poll(Duration::from_millis(250))? {
            match event::read()? {
                Event::Key(key) => match key.code {
                    KeyCode::Char('q') if app.is_attached() => return Ok(MonitorExit::Detached),
                    KeyCode::Char('c')
                        if app.is_attached() && key.modifiers.contains(KeyModifiers::CONTROL) =>
                    {
                        return Ok(MonitorExit::Detached);
                    }
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        if app.handle_ctrl_c() {
                            return Ok(MonitorExit::ForceQuit);
                        }
                    }
                    _ if app.phase == MonitorPhase::ShuttingDown => {}
                    KeyCode::Char('y') if app.phase == MonitorPhase::ConfirmingShutdown => {
                        app.begin_shutdown()
                    }
                    KeyCode::Char('n') | KeyCode::Esc | KeyCode::Char('q')
                        if app.phase == MonitorPhase::ConfirmingShutdown =>
                    {
                        app.cancel_shutdown_confirmation()
                    }
                    _ if app.phase == MonitorPhase::ConfirmingShutdown => {}
                    KeyCode::Char('q') => app.request_shutdown_confirmation(),
                    KeyCode::Char('?') => app.show_help = !app.show_help,
                    KeyCode::Char('b') => app.show_setup = !app.show_setup,
                    KeyCode::Tab => app.focus = app.focus.next(),
                    KeyCode::Down => app.move_down(state.sessions.len(), state.recent.len(), true),
                    KeyCode::Char('j') => {
                        app.move_down(state.sessions.len(), state.recent.len(), false)
                    }
                    KeyCode::Up => app.move_up(state.sessions.len(), state.recent.len(), true),
                    KeyCode::Char('k') => {
                        app.move_up(state.sessions.len(), state.recent.len(), false)
                    }
                    KeyCode::Right => app.focus = FocusPane::Recent,
                    KeyCode::Left => app.focus = FocusPane::Sessions,
                    KeyCode::Enter => {
                        app.detail = match app.focus {
                            FocusPane::Sessions if !state.sessions.is_empty() => {
                                Some(DetailView::Session)
                            }
                            FocusPane::Recent if !state.recent.is_empty() => {
                                Some(DetailView::Request)
                            }
                            _ => None,
                        }
                    }
                    KeyCode::Esc => {
                        if app.show_help {
                            app.show_help = false;
                        } else if app.show_setup {
                            app.show_setup = false;
                        } else {
                            app.detail = None;
                        }
                    }
                    _ => {}
                },
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FocusPane {
    Sessions,
    Recent,
}

impl FocusPane {
    fn next(self) -> Self {
        match self {
            Self::Sessions => Self::Recent,
            Self::Recent => Self::Sessions,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DetailView {
    Session,
    Request,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MonitorPhase {
    Running,
    ConfirmingShutdown,
    ShuttingDown,
}

struct MonitorApp {
    listen_url: String,
    setup_text: String,
    show_setup: bool,
    show_help: bool,
    detail: Option<DetailView>,
    focus: FocusPane,
    selected: usize,
    recent_selected: usize,
    tick: usize,
    phase: MonitorPhase,
    shutdown: Option<oneshot::Sender<()>>,
    shutdown_complete: Option<mpsc::Receiver<()>>,
}

impl MonitorApp {
    fn is_attached(&self) -> bool {
        self.shutdown.is_none() && self.shutdown_complete.is_none()
    }
    fn handle_ctrl_c(&mut self) -> bool {
        if self.phase == MonitorPhase::ShuttingDown {
            true
        } else {
            self.begin_shutdown();
            false
        }
    }

    fn request_shutdown_confirmation(&mut self) {
        if self.phase == MonitorPhase::Running {
            self.phase = MonitorPhase::ConfirmingShutdown;
        }
    }

    fn cancel_shutdown_confirmation(&mut self) {
        if self.phase == MonitorPhase::ConfirmingShutdown {
            self.phase = MonitorPhase::Running;
        }
    }

    fn begin_shutdown(&mut self) {
        if self.phase == MonitorPhase::ShuttingDown {
            return;
        }
        self.phase = MonitorPhase::ShuttingDown;
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }

    fn shutdown_is_complete(&self) -> bool {
        let Some(shutdown_complete) = &self.shutdown_complete else {
            return self.phase == MonitorPhase::ShuttingDown;
        };
        match shutdown_complete.try_recv() {
            Ok(()) | Err(mpsc::TryRecvError::Disconnected) => true,
            Err(mpsc::TryRecvError::Empty) => false,
        }
    }

    fn wait_for_shutdown_completion(&self) {
        if !self.shutdown_is_complete()
            && let Some(shutdown_complete) = &self.shutdown_complete
        {
            let _ = shutdown_complete.recv();
        }
    }

    fn clamp_selection(&mut self, sessions: usize, recent: usize) {
        self.selected = self.selected.min(sessions.saturating_sub(1));
        self.recent_selected = self.recent_selected.min(recent.saturating_sub(1));
    }

    fn move_down(&mut self, sessions: usize, recent: usize, switch_panes: bool) {
        match self.focus {
            FocusPane::Sessions => {
                if switch_panes && self.selected >= sessions.saturating_sub(1) && recent > 0 {
                    self.focus = FocusPane::Recent;
                    self.recent_selected = 0;
                } else {
                    self.selected = self
                        .selected
                        .saturating_add(1)
                        .min(sessions.saturating_sub(1));
                }
            }
            FocusPane::Recent => {
                self.recent_selected = self
                    .recent_selected
                    .saturating_add(1)
                    .min(recent.saturating_sub(1));
            }
        }
    }

    fn move_up(&mut self, sessions: usize, recent: usize, switch_panes: bool) {
        match self.focus {
            FocusPane::Sessions => self.selected = self.selected.saturating_sub(1),
            FocusPane::Recent => {
                if switch_panes && self.recent_selected == 0 && sessions > 0 {
                    self.focus = FocusPane::Sessions;
                    self.selected = sessions.saturating_sub(1);
                } else {
                    self.recent_selected = self
                        .recent_selected
                        .saturating_sub(1)
                        .min(recent.saturating_sub(1));
                }
            }
        }
    }
}

impl Drop for MonitorApp {
    fn drop(&mut self) {
        self.begin_shutdown();
    }
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

fn setup_terminal() -> Result<Terminal<CrosstermBackend<Stdout>>, anyhow::Error> {
    enable_raw_mode()?;
    execute!(io::stdout(), EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;
    Ok(terminal)
}

fn render(frame: &mut ratatui::Frame<'_>, app: &mut MonitorApp, state: &MonitorSnapshot) {
    let area = frame.area();
    frame.render_widget(Block::default().style(Style::default().bg(BG)), area);

    let codex_quota = state.provider_quotas.get("codex");
    let codex_reset_credits = state.provider_reset_credits.get("codex");
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints(if codex_quota.is_some() {
            vec![
                Constraint::Length(1),
                Constraint::Length(3),
                Constraint::Percentage(30),
                Constraint::Percentage(20),
                Constraint::Percentage(25),
                Constraint::Percentage(25),
                Constraint::Length(1),
            ]
        } else {
            vec![
                Constraint::Length(1),
                Constraint::Percentage(30),
                Constraint::Percentage(20),
                Constraint::Percentage(25),
                Constraint::Percentage(25),
                Constraint::Length(1),
            ]
        })
        .split(area);

    let content_offset = usize::from(codex_quota.is_some());
    render_header(frame, root[0], app, state);
    if let Some(quota) = codex_quota {
        render_subscription_usage(frame, root[1], quota, codex_reset_credits);
    }
    match app.detail {
        Some(DetailView::Session) => {
            render_session_detail(frame, root[1 + content_offset], state, app.selected)
        }
        Some(DetailView::Request) => {
            render_request_detail(frame, root[1 + content_offset], state, app.recent_selected)
        }
        None => render_sessions(
            frame,
            root[1 + content_offset],
            &state.sessions,
            app.selected,
            app.focus == FocusPane::Sessions,
            state.snapshot_at,
        ),
    }
    render_active(
        frame,
        root[2 + content_offset],
        &state.active,
        &state.provider_egress,
        app.tick,
    );
    render_recent(
        frame,
        root[3 + content_offset],
        &state.recent,
        app.recent_selected,
        app.focus == FocusPane::Recent,
    );
    render_events(frame, root[4 + content_offset], &state.recent);
    render_footer(frame, root[5 + content_offset], app);

    if app.show_setup {
        render_setup_overlay(frame, area, &app.setup_text);
    }
    if app.show_help {
        render_help_overlay(frame, area, app.is_attached());
    }
    match app.phase {
        MonitorPhase::Running => {}
        MonitorPhase::ConfirmingShutdown => render_shutdown_confirmation(frame, area),
        MonitorPhase::ShuttingDown => render_shutdown_overlay(frame, area, app.tick),
    }
}

fn render_header(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    app: &MonitorApp,
    state: &MonitorSnapshot,
) {
    let text = Line::from(vec![
        Span::styled(
            " claude-code-proxy",
            Style::default()
                .fg(BG)
                .bg(TEAL)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ", Style::default().fg(BG).bg(TEAL)),
        Span::styled(&app.listen_url, Style::default().fg(BG).bg(TEAL)),
        Span::styled("  uptime ", Style::default().fg(BG).bg(TEAL)),
        Span::styled(
            format_duration(state.uptime),
            Style::default()
                .fg(BG)
                .bg(TEAL)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  sessions ", Style::default().fg(BG).bg(TEAL)),
        Span::styled(
            state.sessions.len().to_string(),
            Style::default()
                .fg(BG)
                .bg(TEAL)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  active ", Style::default().fg(BG).bg(TEAL)),
        Span::styled(
            state.active.len().to_string(),
            Style::default()
                .fg(BG)
                .bg(TEAL)
                .add_modifier(Modifier::BOLD),
        ),
    ]);
    frame.render_widget(Paragraph::new(text).style(Style::default().bg(TEAL)), area);
}

fn render_subscription_usage(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    quota: &ProviderQuota,
    reset_credits: Option<&ProviderResetCredits>,
) {
    let block = panel("Subscription usage", false);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let line = quota_line(
        quota,
        reset_credits,
        LayoutTier::for_outer_width(area.width),
        area.width,
        SystemTime::now(),
    );
    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(PANEL_BG)),
        inner,
    );
}

fn quota_window(quota: &ProviderQuota, minutes: u64) -> Option<&ProviderQuotaWindow> {
    quota
        .windows
        .iter()
        .find(|window| window.window_minutes == minutes)
}

fn quota_line(
    quota: &ProviderQuota,
    reset_credits: Option<&ProviderResetCredits>,
    tier: LayoutTier,
    outer_width: u16,
    now: SystemTime,
) -> Line<'static> {
    let five_hour = quota_window(quota, 300);
    let week = quota_window(quota, 10_080);
    let single_window = match (five_hour, week) {
        (Some(window), None) => Some(("5h", window)),
        (None, Some(window)) => Some(("Week", window)),
        _ => None,
    };
    let mut spans = vec![Span::styled(" Codex  ", Style::default().fg(DIM_WHITE))];

    match tier {
        LayoutTier::Wide | LayoutTier::Expanded => {
            let wide = tier == LayoutTier::Wide;
            let paired_meter_width = if wide && reset_credits.is_some() {
                10
            } else if wide {
                18
            } else {
                8
            };
            if let Some((label, window)) = single_window {
                push_quota_meter(
                    &mut spans,
                    label,
                    Some(window),
                    if wide { 30 } else { 18 },
                    true,
                    true,
                    now,
                );
            } else {
                push_quota_meter(
                    &mut spans,
                    "5h",
                    five_hour,
                    paired_meter_width,
                    wide,
                    false,
                    now,
                );
                spans.push(quota_separator());
                push_quota_meter(
                    &mut spans,
                    "Week",
                    week,
                    paired_meter_width,
                    wide,
                    false,
                    now,
                );
            }
            let reset_detail = if outer_width >= 190 {
                ResetCreditDetail::Full
            } else if outer_width >= 180 {
                ResetCreditDetail::Compact
            } else {
                ResetCreditDetail::Count
            };
            push_quota_status(&mut spans, quota, reset_credits, now, wide, reset_detail);
        }
        LayoutTier::Medium | LayoutTier::Narrow => {
            let verbose = tier == LayoutTier::Medium;
            if let Some((label, window)) = single_window {
                push_quota_text(&mut spans, label, Some(window), verbose, now);
            } else {
                push_quota_text(&mut spans, "5h", five_hour, verbose, now);
                spans.push(quota_separator());
                push_quota_text(&mut spans, "Week", week, verbose, now);
            }
        }
        LayoutTier::Emergency => {
            let (label, window) = if week.is_some() {
                ("Week", week)
            } else {
                ("5h", five_hour)
            };
            push_quota_text(&mut spans, label, window, true, now);
        }
    }
    Line::from(spans)
}

fn push_quota_meter(
    spans: &mut Vec<Span<'static>>,
    label: &str,
    window: Option<&ProviderQuotaWindow>,
    width: usize,
    verbose: bool,
    precise_reset: bool,
    now: SystemTime,
) {
    spans.push(Span::styled(
        format!("{label:<5}"),
        Style::default().fg(DIM_WHITE).add_modifier(Modifier::BOLD),
    ));
    let Some(window) = window else {
        spans.push(Span::styled("unavailable", Style::default().fg(DIM)));
        return;
    };
    let remaining = quota_remaining_percent(window);
    let filled = ((remaining / 100.0) * width as f64).round() as usize;
    let color = quota_remaining_color(remaining);
    spans.push(Span::styled(
        "█".repeat(filled.min(width)),
        Style::default().fg(color),
    ));
    spans.push(Span::styled(
        "░".repeat(width.saturating_sub(filled)),
        Style::default().fg(SEPARATOR),
    ));
    spans.push(Span::styled(
        format!("  {:.0}%{}", remaining, if verbose { " left" } else { "" }),
        Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
    ));
    if let Some(reset) = quota_reset_label(window, now, precise_reset) {
        spans.push(Span::styled(
            if verbose {
                format!("  reset {reset}")
            } else {
                format!(" · {reset}")
            },
            Style::default().fg(DIM_WHITE),
        ));
    }
}

fn push_quota_text(
    spans: &mut Vec<Span<'static>>,
    label: &str,
    window: Option<&ProviderQuotaWindow>,
    verbose: bool,
    now: SystemTime,
) {
    spans.push(Span::styled(
        format!("{label} "),
        Style::default().fg(DIM_WHITE).add_modifier(Modifier::BOLD),
    ));
    let Some(window) = window else {
        spans.push(Span::styled("-", Style::default().fg(DIM)));
        return;
    };
    let remaining = quota_remaining_percent(window);
    spans.push(Span::styled(
        format!("{remaining:.0}%{}", if verbose { " left" } else { "" }),
        Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
    ));
    if let Some(reset) = quota_reset_label(window, now, false) {
        spans.push(Span::styled(
            if verbose {
                format!(" · reset {reset}")
            } else {
                format!(" · {reset}")
            },
            Style::default().fg(DIM_WHITE),
        ));
    }
}

#[derive(Clone, Copy)]
enum ResetCreditDetail {
    Count,
    Compact,
    Full,
}

fn push_quota_status(
    spans: &mut Vec<Span<'static>>,
    quota: &ProviderQuota,
    reset_credits: Option<&ProviderResetCredits>,
    now: SystemTime,
    verbose: bool,
    reset_detail: ResetCreditDetail,
) {
    if let Some((label, color)) = credits_label(quota.credits) {
        spans.push(quota_separator());
        spans.push(Span::styled("● ", Style::default().fg(color)));
        spans.push(Span::styled(label, Style::default().fg(DIM_WHITE)));
    }
    if let Some(reset_credits) = reset_credits {
        push_reset_credit_status(spans, reset_credits, now, reset_detail);
    }
    let age = now
        .duration_since(quota.updated_at)
        .unwrap_or(Duration::ZERO);
    spans.push(Span::styled(
        if verbose {
            format!("  updated {} ago", format_duration(age))
        } else {
            format!(" · {} ago", format_duration(age))
        },
        Style::default().fg(DIM),
    ));
}

fn push_reset_credit_status(
    spans: &mut Vec<Span<'static>>,
    reset_credits: &ProviderResetCredits,
    now: SystemTime,
    detail: ResetCreditDetail,
) {
    spans.push(quota_separator());
    let count = reset_credits.available_count;
    let label = match detail {
        ResetCreditDetail::Full if count == 1 => "full reset 1".to_string(),
        ResetCreditDetail::Full => format!("full resets {count}"),
        ResetCreditDetail::Count | ResetCreditDetail::Compact => format!("resets {count}"),
    };
    spans.push(Span::styled(
        label,
        Style::default()
            .fg(if count > 0 { GREEN } else { DIM_WHITE })
            .add_modifier(Modifier::BOLD),
    ));

    if count == 0 || matches!(detail, ResetCreditDetail::Count) {
        return;
    }
    let Some(expires_at) = reset_credits
        .earliest_expires_at
        .filter(|expires_at| *expires_at > now)
    else {
        return;
    };
    let Some(expiry) = format_reset_expiry(expires_at) else {
        return;
    };
    let expiry = match detail {
        ResetCreditDetail::Count => return,
        ResetCreditDetail::Compact => format!(" · exp {expiry}"),
        ResetCreditDetail::Full if count == 1 => format!(" · expires {expiry}"),
        ResetCreditDetail::Full => format!(" · earliest expires {expiry}"),
    };
    spans.push(Span::styled(expiry, Style::default().fg(DIM_WHITE)));
}

fn quota_separator() -> Span<'static> {
    Span::styled("  │  ", Style::default().fg(SEPARATOR))
}

fn quota_remaining_percent(window: &ProviderQuotaWindow) -> f64 {
    (100.0 - window.used_percent).clamp(0.0, 100.0)
}

fn quota_remaining_color(remaining: f64) -> Color {
    if remaining <= 10.0 {
        RED
    } else if remaining <= 25.0 {
        YELLOW
    } else {
        TEAL
    }
}

fn quota_reset_label(
    window: &ProviderQuotaWindow,
    now: SystemTime,
    precise: bool,
) -> Option<String> {
    let remaining = window
        .resets_at?
        .duration_since(now)
        .unwrap_or(Duration::ZERO);
    let seconds = remaining.as_secs();
    let days = seconds / 86_400;
    let hours = (seconds % 86_400) / 3_600;
    let minutes = (seconds % 3_600) / 60;
    let seconds = seconds % 60;
    Some(if precise && days > 0 {
        format!("{days}d{hours:02}h{minutes:02}m{seconds:02}s")
    } else if precise && hours > 0 {
        format!("{hours}h{minutes:02}m{seconds:02}s")
    } else if precise {
        format!("{minutes}m{seconds:02}s")
    } else if days > 0 {
        format!("{days}d{hours:02}h")
    } else if hours > 0 {
        format!("{hours}h{minutes:02}m")
    } else {
        format!("{minutes}m")
    })
}

fn credits_label(credits: ProviderCredits) -> Option<(&'static str, Color)> {
    if credits.unlimited == Some(true) {
        Some(("extra credits unlimited", GREEN))
    } else if credits.has_credits == Some(true) {
        Some(("extra credits available", GREEN))
    } else if credits.has_credits == Some(false) {
        Some(("extra credits unavailable", RED))
    } else {
        None
    }
}

fn panel(title: &'static str, focused: bool) -> Block<'static> {
    let color = if focused { TEAL } else { SEPARATOR };
    Block::default()
        .title(Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(if focused { TEAL } else { DIM_WHITE })
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(color))
        .style(Style::default().bg(PANEL_BG))
}

fn table_header_aligned(
    cells: impl IntoIterator<Item = (&'static str, Alignment)>,
) -> Row<'static> {
    Row::new(
        cells
            .into_iter()
            .map(|(cell, alignment)| {
                Cell::from(
                    Line::from(Span::styled(cell, Style::default().fg(TEAL))).alignment(alignment),
                )
            })
            .collect::<Vec<_>>(),
    )
    .style(Style::default().add_modifier(Modifier::BOLD))
}

fn render_empty_table_state(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    title: &'static str,
    focused: bool,
    message: &str,
) {
    frame.render_widget(panel(title, focused), area);
    let content = Rect {
        x: area.x.saturating_add(1),
        y: area.y.saturating_add(1),
        width: area.width.saturating_sub(2),
        height: area.height.saturating_sub(2),
    };
    if content.width == 0 || content.height == 0 {
        return;
    }

    let line = Rect {
        y: content.y + content.height.saturating_sub(1) / 2,
        height: 1,
        ..content
    };
    frame.render_widget(
        Paragraph::new(ellipsize(message, line.width.into()))
            .alignment(Alignment::Center)
            .style(Style::default().fg(DIM).bg(PANEL_BG)),
        line,
    );
}

fn muted_cell(value: impl Into<String>) -> Cell<'static> {
    Cell::from(Span::styled(value.into(), Style::default().fg(DIM)))
}

fn text_cell(value: impl Into<String>) -> Cell<'static> {
    Cell::from(Span::styled(value.into(), Style::default().fg(DIM_WHITE)))
}

fn model_cell(value: Option<&str>, width: usize) -> Cell<'static> {
    text_cell(ellipsize(value.unwrap_or("-"), width))
}

fn table_column_width(area: Rect, widths: &[Constraint], column: usize) -> usize {
    let table_width = area.width.saturating_sub(2);
    Layout::horizontal(widths.to_vec())
        .spacing(1)
        .split(Rect::new(0, 0, table_width, 1))
        .get(column)
        .map_or(0, |rect| usize::from(rect.width))
}

fn ellipsize(value: &str, width: usize) -> String {
    if value.chars().count() <= width {
        return value.to_string();
    }
    if width == 0 {
        return String::new();
    }

    value
        .chars()
        .take(width.saturating_sub(1))
        .chain(std::iter::once('…'))
        .collect()
}

fn display_session_id(session_id: Option<&str>) -> &str {
    let Some(session_id) = session_id.filter(|value| !value.is_empty()) else {
        return "no-session";
    };
    if uuid::Uuid::parse_str(session_id).is_ok() {
        return session_id
            .split_once('-')
            .map_or(session_id, |(first, _)| first);
    }
    session_id
}

fn number_cell(value: impl Into<String>) -> Cell<'static> {
    Cell::from(
        Line::from(Span::styled(value.into(), Style::default().fg(DIM_WHITE)))
            .alignment(Alignment::Right),
    )
}

fn status_cell(value: &str) -> Cell<'static> {
    Cell::from(Span::styled(value.to_string(), status_style(value)))
}

fn status_style(value: &str) -> Style {
    Style::default().fg(status_color(value))
}

fn status_color(value: &str) -> Color {
    match value {
        "completed" => GREEN,
        "streaming" => TEAL,
        "compacting" => PURPLE,
        "failed" => RED,
        "upstream" => BLUE,
        "selected" | "started" => YELLOW,
        _ => DIM_WHITE,
    }
}

fn http_status_style(status: Option<u16>) -> Style {
    Style::default().fg(http_status_color(status))
}

fn http_status_color(status: Option<u16>) -> Color {
    match status {
        Some(200..=299) => GREEN,
        Some(400..=499) => YELLOW,
        Some(500..=599) => RED,
        Some(_) => DIM_WHITE,
        None => DIM,
    }
}

fn rate_cell(value: String) -> Cell<'static> {
    let color = if value.contains("tok/s") {
        TEAL
    } else if value == "-" {
        DIM
    } else {
        DIM_WHITE
    };
    Cell::from(
        Line::from(Span::styled(value, Style::default().fg(color))).alignment(Alignment::Right),
    )
}

fn provider_cell(value: Option<&str>) -> Cell<'static> {
    let value = value.unwrap_or("-");
    let color = match value {
        "codex" => TEAL,
        "kimi" => Color::Rgb(190, 150, 220),
        "cursor" => Color::Rgb(140, 170, 230),
        "-" => DIM,
        _ => DIM_WHITE,
    };
    Cell::from(Span::styled(value.to_string(), Style::default().fg(color)))
}

fn detail_cell(value: &str) -> Cell<'static> {
    if value.is_empty() || value == "-" {
        Cell::from(Span::styled("", Style::default().fg(DIM)))
    } else {
        Cell::from(Span::styled(value.to_string(), Style::default().fg(YELLOW)))
    }
}

fn error_indicator(request: &CompletedSnapshot) -> &'static str {
    if request.status == crate::monitor::RequestStatus::Failed
        || request.http_status.is_some_and(|status| status >= 400)
        || request
            .error
            .as_deref()
            .is_some_and(|error| !error.is_empty())
    {
        "!"
    } else {
        ""
    }
}

fn compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{:.1}M", tokens as f64 / 1_000_000.0)
    } else if tokens >= 1_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else {
        tokens.to_string()
    }
}

fn token_value(value: Option<u64>) -> String {
    value.map(compact_tokens).unwrap_or_else(|| "-".to_string())
}

fn spinner(tick: usize) -> &'static str {
    const FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    FRAMES[tick % FRAMES.len()]
}

fn sparkline_bucket(timestamp: SystemTime) -> u64 {
    timestamp
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
        / SESSION_TOKEN_BUCKET_SECS
}

fn token_sparkline(
    samples: &[(SystemTime, u64)],
    width: usize,
    reference_at: SystemTime,
) -> String {
    const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

    if width == 0 {
        return String::new();
    }

    let mut buckets = HashMap::<u64, u64>::new();
    for (timestamp, tokens) in samples {
        let bucket = sparkline_bucket(*timestamp);
        let total = buckets.entry(bucket).or_default();
        *total = total.saturating_add(*tokens);
    }

    let current_bucket = sparkline_bucket(reference_at);
    let first_bucket = current_bucket.saturating_sub(width.saturating_sub(1) as u64);
    (first_bucket..=current_bucket)
        .map(|bucket| {
            let value = buckets.get(&bucket).copied().unwrap_or(0);
            if value == 0 {
                return ' ';
            }
            let scaled = value.min(SESSION_SPARKLINE_MAX_TOKENS);
            let level = (u128::from(scaled) * LEVELS.len() as u128)
                .div_ceil(u128::from(SESSION_SPARKLINE_MAX_TOKENS))
                .saturating_sub(1) as usize;
            LEVELS[level]
        })
        .collect()
}

fn token_sparkline_line(
    samples: &[(SystemTime, u64)],
    width: usize,
    reference_at: SystemTime,
) -> Line<'static> {
    let mut sparkline = token_sparkline(samples, width, reference_at);
    let current = sparkline
        .pop()
        .map_or_else(String::new, |value| value.to_string());
    Line::from(vec![
        Span::styled(sparkline, Style::default().fg(BLUE)),
        Span::styled(current, Style::default().fg(DIM)),
    ])
}

fn column_constraints<K>(columns: &[ColumnSpec<K>]) -> Vec<Constraint> {
    columns.iter().map(ColumnSpec::constraint).collect()
}

fn column_header<K>(columns: &[ColumnSpec<K>]) -> Row<'static> {
    table_header_aligned(
        columns
            .iter()
            .map(|column| (column.header, column.alignment)),
    )
}

fn target_cell(provider: Option<&str>, model: Option<&str>, width: usize) -> Cell<'static> {
    let provider = provider.unwrap_or("-");
    let model = model.unwrap_or("-");
    text_cell(ellipsize(&format!("{provider}/{model}"), width))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionColumn {
    Marker,
    Id,
    Project,
    Active,
    Requests,
    Failures,
    Counts,
    Provider,
    Model,
    Target,
    Effort,
    Input,
    Output,
    Rate,
    Activity,
    Status,
}

fn session_columns(tier: LayoutTier, show_full_sparkline: bool) -> Vec<ColumnSpec<SessionColumn>> {
    use SessionColumn as C;
    match (tier, show_full_sparkline) {
        (LayoutTier::Wide, true) => vec![
            ColumnSpec::fixed(C::Marker, "", Alignment::Left, 1),
            ColumnSpec::fixed(C::Id, "ID", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_WIDE_WIDTH),
            ColumnSpec::fixed(C::Active, "A", Alignment::Right, COUNT_WIDTH),
            ColumnSpec::fixed(C::Requests, "R", Alignment::Right, COUNT_WIDTH),
            ColumnSpec::fixed(C::Failures, "F", Alignment::Right, COUNT_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_WIDE_WIDTH),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::flex(C::Activity, "Tokens/10s · 4k", Alignment::Left, 1),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
        ],
        (LayoutTier::Expanded | LayoutTier::Wide, _) => vec![
            ColumnSpec::fixed(C::Marker, "", Alignment::Left, 1),
            ColumnSpec::fixed(C::Id, "ID", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_MEDIUM_WIDTH),
            ColumnSpec::fixed(C::Counts, "A/R/F", Alignment::Right, 7),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_NARROW_WIDTH),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::flex(C::Activity, "Tokens/10s", Alignment::Left, 1),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
        ],
        (LayoutTier::Medium, _) => vec![
            ColumnSpec::fixed(C::Marker, "", Alignment::Left, 1),
            ColumnSpec::fixed(C::Id, "ID", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_MEDIUM_WIDTH),
            ColumnSpec::fixed(C::Counts, "A/R/F", Alignment::Right, 7),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Activity, "Tok/10s", Alignment::Left, 8),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
        ],
        (LayoutTier::Narrow, _) => vec![
            ColumnSpec::fixed(C::Marker, "", Alignment::Left, 1),
            ColumnSpec::fixed(C::Id, "ID", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, 10),
            ColumnSpec::fixed(C::Counts, "A/R/F", Alignment::Right, 7),
            ColumnSpec::flex(C::Target, "Target", Alignment::Left, 1),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Activity, "Trend", Alignment::Left, 6),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
        ],
        (LayoutTier::Emergency, _) => vec![
            ColumnSpec::fixed(C::Marker, "", Alignment::Left, 1),
            ColumnSpec::fixed(C::Id, "ID", Alignment::Left, ID_WIDTH),
            ColumnSpec::flex(C::Target, "Target", Alignment::Left, 1),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
        ],
    }
}

fn render_sessions(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    sessions: &[SessionSnapshot],
    selected: usize,
    focused: bool,
    snapshot_at: SystemTime,
) {
    if sessions.is_empty() {
        render_empty_table_state(frame, area, "Sessions", focused, "No sessions");
        return;
    }

    let tier = LayoutTier::for_outer_width(area.width);
    let show_full_sparkline = tier == LayoutTier::Wide && area.width >= SESSION_SPARKLINE_MIN_WIDTH;
    let columns = session_columns(tier, show_full_sparkline);
    let widths = column_constraints(&columns);
    let rows = sessions.iter().enumerate().map(|(index, session)| {
        let cells = columns
            .iter()
            .enumerate()
            .map(|(column_index, column)| {
                let width = table_column_width(area, &widths, column_index);
                match column.key {
                    SessionColumn::Marker => {
                        let marker = if focused && index == selected {
                            ">"
                        } else {
                            " "
                        };
                        Cell::from(Span::styled(marker, Style::default().fg(TEAL)))
                    }
                    SessionColumn::Id => {
                        text_cell(display_session_id(session.session_id.as_deref()))
                    }
                    SessionColumn::Project => {
                        text_cell(ellipsize(session.project.as_deref().unwrap_or("-"), width))
                    }
                    SessionColumn::Active => number_cell(session.active_count.to_string()),
                    SessionColumn::Requests => number_cell(session.request_count.to_string()),
                    SessionColumn::Failures => number_cell(session.failure_count.to_string()),
                    SessionColumn::Counts => number_cell(format!(
                        "{}/{}/{}",
                        session.active_count, session.request_count, session.failure_count
                    )),
                    SessionColumn::Provider => provider_cell(session.provider.as_deref()),
                    SessionColumn::Model => model_cell(session.model.as_deref(), width),
                    SessionColumn::Target => {
                        target_cell(session.provider.as_deref(), session.model.as_deref(), width)
                    }
                    SessionColumn::Effort => text_cell(session.effort.as_deref().unwrap_or("-")),
                    SessionColumn::Input => number_cell(compact_tokens(session.input_tokens)),
                    SessionColumn::Output => number_cell(compact_tokens(session.output_tokens)),
                    SessionColumn::Rate => rate_cell(session.rate().label()),
                    SessionColumn::Activity => Cell::from(token_sparkline_line(
                        &session.output_token_samples,
                        width,
                        snapshot_at,
                    )),
                    SessionColumn::Status => status_cell(&session.last_status),
                }
            })
            .collect::<Vec<_>>();
        Row::new(cells).style(if index == selected {
            Style::default().bg(SELECTED_BG)
        } else {
            Style::default().bg(PANEL_BG)
        })
    });
    let table = Table::new(rows, widths.clone())
        .header(column_header(&columns))
        .block(panel("Sessions", focused));
    let mut table_state = TableState::default().with_selected(Some(selected));
    frame.render_stateful_widget(table, area, &mut table_state);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveColumn {
    Started,
    Status,
    Project,
    Session,
    Provider,
    Model,
    Target,
    Effort,
    Endpoint,
    Egress,
    Input,
    Output,
    Rate,
    Ttfb,
    Elapsed,
}

fn active_columns(tier: LayoutTier) -> Vec<ColumnSpec<ActiveColumn>> {
    use ActiveColumn as C;
    match tier {
        LayoutTier::Wide => vec![
            ColumnSpec::fixed(C::Started, "Started", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_WIDE_WIDTH),
            ColumnSpec::fixed(C::Session, "Session", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_WIDE_WIDTH),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(
                C::Endpoint,
                "Endpoint",
                Alignment::Left,
                ENDPOINT_WIDE_WIDTH,
            ),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Elapsed, "Elapsed", Alignment::Right, DURATION_WIDTH),
        ],
        LayoutTier::Expanded => vec![
            ColumnSpec::fixed(C::Started, "Started", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_MEDIUM_WIDTH),
            ColumnSpec::fixed(C::Session, "Session", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Endpoint, "Endpoint", Alignment::Left, ENDPOINT_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Elapsed, "Elapsed", Alignment::Right, DURATION_WIDTH),
        ],
        LayoutTier::Medium => vec![
            ColumnSpec::fixed(C::Started, "Started", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Endpoint, "Endpoint", Alignment::Left, ENDPOINT_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Elapsed, "Elapsed", Alignment::Right, DURATION_WIDTH),
        ],
        LayoutTier::Narrow => vec![
            ColumnSpec::fixed(C::Started, "Started", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Elapsed, "Elapsed", Alignment::Right, DURATION_WIDTH),
        ],
        LayoutTier::Emergency => vec![
            ColumnSpec::fixed(C::Started, "Started", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Status, "Status", Alignment::Left, STATUS_WIDTH),
            ColumnSpec::flex(C::Target, "Target", Alignment::Left, 1),
            ColumnSpec::fixed(C::Elapsed, "Elapsed", Alignment::Right, DURATION_WIDTH),
        ],
    }
}

fn fixed_column_budget<K>(columns: &[ColumnSpec<K>]) -> u16 {
    let widths = columns
        .iter()
        .map(|column| match column.width {
            layout::ColumnWidth::Fixed(width) => width,
            layout::ColumnWidth::Flex(_) => 0,
        })
        .sum::<u16>();
    widths.saturating_add(columns.len().saturating_sub(1) as u16)
}

fn active_egress_width(
    active: &[ActiveSnapshot],
    provider_egress: &HashMap<String, EgressState>,
) -> u16 {
    active
        .iter()
        .filter_map(|request| request.provider.as_deref())
        .filter_map(|provider| provider_egress.get(provider))
        .filter_map(|state| match state {
            EgressState::Available(address) => Some(address.len() as u16),
            EgressState::Resolving | EgressState::Unavailable => None,
        })
        .max()
        .unwrap_or(EGRESS_MIN_WIDTH)
        .clamp(EGRESS_MIN_WIDTH, EGRESS_MAX_WIDTH)
}

fn active_columns_for_width(width: u16, egress_width: u16) -> Vec<ColumnSpec<ActiveColumn>> {
    let inner_width = width.saturating_sub(2);
    let mut tier = LayoutTier::for_outer_width(width);
    let mut columns = active_columns(tier);
    if tier == LayoutTier::Wide && fixed_column_budget(&columns) > inner_width {
        tier = LayoutTier::Expanded;
        columns = active_columns(tier);
    }

    let egress_width = egress_width.clamp(EGRESS_MIN_WIDTH, EGRESS_MAX_WIDTH);
    let required_inner_width = fixed_column_budget(&columns)
        .saturating_add(1)
        .saturating_add(egress_width);
    if tier == LayoutTier::Wide && inner_width >= required_inner_width {
        let index = columns
            .iter()
            .position(|column| column.key == ActiveColumn::Endpoint)
            .expect("wide active schema must contain Endpoint");
        columns.insert(
            index + 1,
            ColumnSpec::fixed(
                ActiveColumn::Egress,
                "Egress",
                Alignment::Left,
                egress_width,
            ),
        );
    }

    if columns
        .iter()
        .any(|column| column.key == ActiveColumn::Egress)
    {
        let required_inner_width = fixed_column_budget(&columns)
            .saturating_add(1)
            .saturating_add(DURATION_WIDTH);
        if inner_width >= required_inner_width {
            let index = columns
                .iter()
                .position(|column| column.key == ActiveColumn::Elapsed)
                .expect("wide active schema must contain Elapsed");
            columns.insert(
                index,
                ColumnSpec::fixed(ActiveColumn::Ttfb, "TTFB", Alignment::Right, DURATION_WIDTH),
            );
        }
    }
    columns
}

fn render_active(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    active: &[ActiveSnapshot],
    provider_egress: &HashMap<String, EgressState>,
    tick: usize,
) {
    if active.is_empty() {
        render_empty_table_state(frame, area, "Active requests", false, "No active requests");
        return;
    }

    let egress_width = active_egress_width(active, provider_egress);
    let columns = active_columns_for_width(area.width, egress_width);
    let widths = column_constraints(&columns);
    let rows = active.iter().map(|request| {
        let status = if request.status == crate::monitor::RequestStatus::Compacting {
            format!("{}{}", spinner(tick), request.status.label())
        } else {
            format!("{} {}", spinner(tick), request.status.label())
        };
        let cells = columns
            .iter()
            .enumerate()
            .map(|(column_index, column)| {
                let width = table_column_width(area, &widths, column_index);
                match column.key {
                    ActiveColumn::Started => muted_cell(format_system_time(request.started_at)),
                    ActiveColumn::Status => Cell::from(Span::styled(
                        status.clone(),
                        status_style(request.status.label()),
                    )),
                    ActiveColumn::Project => {
                        text_cell(ellipsize(request.project.as_deref().unwrap_or("-"), width))
                    }
                    ActiveColumn::Session => {
                        text_cell(display_session_id(request.session_id.as_deref()))
                    }
                    ActiveColumn::Provider => provider_cell(request.provider.as_deref()),
                    ActiveColumn::Model => model_cell(request.model.as_deref(), width),
                    ActiveColumn::Target => {
                        target_cell(request.provider.as_deref(), request.model.as_deref(), width)
                    }
                    ActiveColumn::Effort => text_cell(request.effort.as_deref().unwrap_or("-")),
                    ActiveColumn::Endpoint => muted_cell(request.endpoint.label()),
                    ActiveColumn::Egress => {
                        let label = match request.provider.as_deref() {
                            Some(provider) => provider_egress
                                .get(provider)
                                .map(EgressState::label)
                                .unwrap_or("-"),
                            None => "…",
                        };
                        muted_cell(ellipsize(label, width))
                    }
                    ActiveColumn::Input => number_cell(token_value(request.input_tokens)),
                    ActiveColumn::Output => number_cell(token_value(request.output_tokens)),
                    ActiveColumn::Rate => rate_cell(request.rate().label()),
                    ActiveColumn::Ttfb => number_cell(
                        request
                            .ttfb
                            .map(format_request_duration)
                            .unwrap_or_else(|| "-".to_string()),
                    ),
                    ActiveColumn::Elapsed => {
                        number_cell(format_request_duration(request.elapsed()))
                    }
                }
            })
            .collect::<Vec<_>>();
        Row::new(cells).style(Style::default().bg(PANEL_BG))
    });
    let table = Table::new(rows, widths.clone())
        .header(column_header(&columns))
        .block(panel("Active requests", false));
    frame.render_widget(table, area);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecentColumn {
    Finished,
    Code,
    Project,
    Session,
    Provider,
    Model,
    Target,
    Effort,
    Endpoint,
    Ttfb,
    Latency,
    Rate,
    Input,
    Output,
    Details,
    Error,
}

fn recent_columns(tier: LayoutTier) -> Vec<ColumnSpec<RecentColumn>> {
    use RecentColumn as C;
    match tier {
        LayoutTier::Wide => vec![
            ColumnSpec::fixed(C::Finished, "Finished", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_WIDE_WIDTH),
            ColumnSpec::fixed(C::Session, "Session", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_WIDE_WIDTH),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Endpoint, "Endpoint", Alignment::Left, ENDPOINT_WIDTH),
            ColumnSpec::fixed(C::Latency, "Latency", Alignment::Right, DURATION_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::flex(C::Details, "Details", Alignment::Left, 1),
        ],
        LayoutTier::Expanded => vec![
            ColumnSpec::fixed(C::Finished, "Finished", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_MEDIUM_WIDTH),
            ColumnSpec::fixed(C::Session, "Session", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Latency, "Latency", Alignment::Right, DURATION_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Error, "!", Alignment::Right, ERROR_WIDTH),
        ],
        LayoutTier::Medium => vec![
            ColumnSpec::fixed(C::Finished, "Finished", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Effort, "Effort", Alignment::Left, EFFORT_WIDTH),
            ColumnSpec::fixed(C::Latency, "Latency", Alignment::Right, DURATION_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Error, "!", Alignment::Right, ERROR_WIDTH),
        ],
        LayoutTier::Narrow => vec![
            ColumnSpec::fixed(C::Finished, "Finished", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::flex(C::Model, "Model", Alignment::Left, 1),
            ColumnSpec::fixed(C::Latency, "Latency", Alignment::Right, DURATION_WIDTH),
            ColumnSpec::fixed(C::Rate, "Rate", Alignment::Right, RATE_WIDTH),
            ColumnSpec::fixed(C::Input, "In", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Output, "Out", Alignment::Right, TOKEN_WIDTH),
            ColumnSpec::fixed(C::Error, "!", Alignment::Right, ERROR_WIDTH),
        ],
        LayoutTier::Emergency => vec![
            ColumnSpec::fixed(C::Finished, "Finished", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::flex(C::Target, "Target", Alignment::Left, 1),
            ColumnSpec::fixed(C::Latency, "Latency", Alignment::Right, DURATION_WIDTH),
            ColumnSpec::fixed(C::Error, "!", Alignment::Right, ERROR_WIDTH),
        ],
    }
}

fn recent_columns_for_width(width: u16) -> Vec<ColumnSpec<RecentColumn>> {
    let tier = LayoutTier::for_outer_width(width);
    let mut columns = recent_columns(tier);
    // Preserve a readable Details cell instead of replacing its flex space at the threshold.
    let required_inner_width = fixed_column_budget(&columns)
        .saturating_add(DURATION_WIDTH)
        .saturating_add(1)
        .saturating_add(DURATION_WIDTH);
    if tier == LayoutTier::Wide && width.saturating_sub(2) >= required_inner_width {
        let index = columns
            .iter()
            .position(|column| column.key == RecentColumn::Latency)
            .expect("wide recent schema must contain Latency");
        columns.insert(
            index,
            ColumnSpec::fixed(RecentColumn::Ttfb, "TTFB", Alignment::Right, DURATION_WIDTH),
        );
    }
    columns
}

fn http_code_cell(status: Option<u16>) -> Cell<'static> {
    Cell::from(
        Line::from(Span::styled(
            status
                .map(|status| status.to_string())
                .unwrap_or_else(|| "-".to_string()),
            http_status_style(status),
        ))
        .alignment(Alignment::Right),
    )
}

fn render_recent(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    recent: &[CompletedSnapshot],
    selected: usize,
    focused: bool,
) {
    if recent.is_empty() {
        render_empty_table_state(
            frame,
            area,
            "Recent requests",
            focused,
            "No recent requests",
        );
        return;
    }

    let columns = recent_columns_for_width(area.width);
    let widths = column_constraints(&columns);
    let rows = recent.iter().enumerate().map(|(index, request)| {
        let cells = columns
            .iter()
            .enumerate()
            .map(|(column_index, column)| {
                let width = table_column_width(area, &widths, column_index);
                match column.key {
                    RecentColumn::Finished => muted_cell(format_system_time(request.finished_at)),
                    RecentColumn::Code => http_code_cell(request.http_status),
                    RecentColumn::Project => {
                        text_cell(ellipsize(request.project.as_deref().unwrap_or("-"), width))
                    }
                    RecentColumn::Session => {
                        text_cell(display_session_id(request.session_id.as_deref()))
                    }
                    RecentColumn::Provider => provider_cell(request.provider.as_deref()),
                    RecentColumn::Model => model_cell(request.model.as_deref(), width),
                    RecentColumn::Target => {
                        target_cell(request.provider.as_deref(), request.model.as_deref(), width)
                    }
                    RecentColumn::Effort => text_cell(request.effort.as_deref().unwrap_or("-")),
                    RecentColumn::Endpoint => muted_cell(request.endpoint.label()),
                    RecentColumn::Ttfb => number_cell(
                        request
                            .ttfb
                            .map(format_request_duration)
                            .unwrap_or_else(|| "-".to_string()),
                    ),
                    RecentColumn::Latency => number_cell(format_request_duration(request.latency)),
                    RecentColumn::Rate => rate_cell(request.rate().label()),
                    RecentColumn::Input => number_cell(token_value(request.input_tokens)),
                    RecentColumn::Output => number_cell(token_value(request.output_tokens)),
                    RecentColumn::Details => detail_cell(request.error.as_deref().unwrap_or("")),
                    RecentColumn::Error => detail_cell(error_indicator(request)),
                }
            })
            .collect::<Vec<_>>();
        Row::new(cells).style(if focused && index == selected {
            Style::default().bg(SELECTED_BG)
        } else {
            Style::default().bg(PANEL_BG)
        })
    });
    let table = Table::new(rows, widths.clone())
        .header(column_header(&columns))
        .block(panel("Recent requests", focused));
    let mut table_state = TableState::default().with_selected(Some(selected));
    frame.render_stateful_widget(table, area, &mut table_state);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EventColumn {
    Time,
    Code,
    Project,
    Session,
    Provider,
    Model,
    Message,
}

fn event_columns(tier: LayoutTier) -> Vec<ColumnSpec<EventColumn>> {
    use EventColumn as C;
    match tier {
        LayoutTier::Wide => vec![
            ColumnSpec::fixed(C::Time, "Time", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_WIDE_WIDTH),
            ColumnSpec::fixed(C::Session, "Session", Alignment::Left, ID_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_WIDE_WIDTH),
            ColumnSpec::flex(C::Message, "Message", Alignment::Left, 1),
        ],
        LayoutTier::Expanded => vec![
            ColumnSpec::fixed(C::Time, "Time", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Project, "Project", Alignment::Left, PROJECT_MEDIUM_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_MEDIUM_WIDTH),
            ColumnSpec::flex(C::Message, "Message", Alignment::Left, 1),
        ],
        LayoutTier::Medium => vec![
            ColumnSpec::fixed(C::Time, "Time", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_MEDIUM_WIDTH),
            ColumnSpec::flex(C::Message, "Message", Alignment::Left, 1),
        ],
        LayoutTier::Narrow => vec![
            ColumnSpec::fixed(C::Time, "Time", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::fixed(C::Provider, "Provider", Alignment::Left, PROVIDER_WIDTH),
            ColumnSpec::fixed(C::Model, "Model", Alignment::Left, MODEL_NARROW_WIDTH),
            ColumnSpec::flex(C::Message, "Message", Alignment::Left, 1),
        ],
        LayoutTier::Emergency => vec![
            ColumnSpec::fixed(C::Time, "Time", Alignment::Left, TIME_WIDTH),
            ColumnSpec::fixed(C::Code, "Code", Alignment::Right, CODE_WIDTH),
            ColumnSpec::flex(C::Message, "Message", Alignment::Left, 1),
        ],
    }
}

fn render_events(frame: &mut ratatui::Frame<'_>, area: Rect, recent: &[CompletedSnapshot]) {
    let events = recent
        .iter()
        .filter(|request| {
            request.status == crate::monitor::RequestStatus::Failed
                || request.http_status.is_some_and(|status| status >= 400)
                || request.error.is_some()
        })
        .take(12)
        .collect::<Vec<_>>();
    if events.is_empty() {
        render_empty_table_state(frame, area, "Events", false, "No events");
        return;
    }

    let columns = event_columns(LayoutTier::for_outer_width(area.width));
    let widths = column_constraints(&columns);
    let rows = events.iter().map(|request| {
        let message = request
            .error
            .as_deref()
            .filter(|error| !error.is_empty())
            .unwrap_or("-");
        let cells = columns
            .iter()
            .enumerate()
            .map(|(column_index, column)| {
                let width = table_column_width(area, &widths, column_index);
                match column.key {
                    EventColumn::Time => muted_cell(format_system_time(request.finished_at)),
                    EventColumn::Code => http_code_cell(request.http_status),
                    EventColumn::Project => {
                        text_cell(ellipsize(request.project.as_deref().unwrap_or("-"), width))
                    }
                    EventColumn::Session => {
                        text_cell(display_session_id(request.session_id.as_deref()))
                    }
                    EventColumn::Provider => provider_cell(request.provider.as_deref()),
                    EventColumn::Model => model_cell(request.model.as_deref(), width),
                    EventColumn::Message => detail_cell(message),
                }
            })
            .collect::<Vec<_>>();
        Row::new(cells).style(Style::default().bg(PANEL_BG))
    });
    let table = Table::new(rows, widths.clone())
        .header(column_header(&columns))
        .block(panel("Events", false));
    frame.render_widget(table, area);
}

fn render_session_detail(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    state: &MonitorSnapshot,
    selected: usize,
) {
    let lines = if let Some(session) = state.sessions.get(selected) {
        vec![
            detail_line("session", session.label(), WHITE),
            detail_line("project", session.project.as_deref().unwrap_or("-"), TEAL),
            detail_line("active requests", session.active_count.to_string(), YELLOW),
            detail_line(
                "total requests",
                session.request_count.to_string(),
                DIM_WHITE,
            ),
            detail_line("failures", session.failure_count.to_string(), RED),
            detail_line("provider", session.provider.as_deref().unwrap_or("-"), TEAL),
            detail_line("model", session.model.as_deref().unwrap_or("-"), DIM_WHITE),
            detail_line("effort", session.effort.as_deref().unwrap_or("-"), YELLOW),
            detail_line(
                "input tokens",
                compact_tokens(session.input_tokens),
                DIM_WHITE,
            ),
            detail_line(
                "output tokens",
                compact_tokens(session.output_tokens),
                DIM_WHITE,
            ),
            detail_line(
                "total tokens",
                format!(
                    "{}/{}",
                    compact_tokens(session.input_tokens),
                    compact_tokens(session.output_tokens)
                ),
                DIM_WHITE,
            ),
            detail_line("rate", session.rate().label(), TEAL),
            detail_line(
                "last status",
                session.last_status.as_str(),
                status_color(&session.last_status),
            ),
        ]
    } else {
        vec![Line::from(Span::styled(
            "No session selected",
            Style::default().fg(DIM),
        ))]
    };
    frame.render_widget(
        Paragraph::new(lines)
            .style(Style::default().bg(PANEL_BG))
            .block(panel("Session detail", true)),
        area,
    );
}

fn render_request_detail(
    frame: &mut ratatui::Frame<'_>,
    area: Rect,
    state: &MonitorSnapshot,
    selected: usize,
) {
    let Some(request) = state.recent.get(selected) else {
        frame.render_widget(
            Paragraph::new(vec![Line::from(Span::styled(
                "No request selected",
                Style::default().fg(DIM),
            ))])
            .style(Style::default().bg(PANEL_BG))
            .block(panel("Request detail", true)),
            area,
        );
        return;
    };

    let fixed_lines = vec![
        detail_line("request", request.request_id.clone(), WHITE),
        detail_line(
            "session",
            display_session_id(request.session_id.as_deref()),
            TEAL,
        ),
        detail_line(
            "session seq",
            request
                .session_seq
                .map(|seq| seq.to_string())
                .unwrap_or_else(|| "-".to_string()),
            DIM_WHITE,
        ),
        detail_line("endpoint", request.endpoint.label(), DIM_WHITE),
        detail_line("started", format_system_time(request.started_at), DIM_WHITE),
        detail_line(
            "finished",
            format_system_time(request.finished_at),
            DIM_WHITE,
        ),
        detail_line(
            "status",
            request.status.label(),
            status_color(request.status.label()),
        ),
        detail_line(
            "http status",
            request
                .http_status
                .map(|status| status.to_string())
                .unwrap_or_else(|| "-".to_string()),
            http_status_color(request.http_status),
        ),
        detail_line("provider", request.provider.as_deref().unwrap_or("-"), TEAL),
        detail_line("model", request.model.as_deref().unwrap_or("-"), DIM_WHITE),
        detail_line("effort", request.effort.as_deref().unwrap_or("-"), YELLOW),
        detail_line(
            "ttfb",
            request
                .ttfb
                .map(format_request_duration)
                .unwrap_or_else(|| "-".to_string()),
            DIM_WHITE,
        ),
        detail_line(
            "latency",
            format_request_duration(request.latency),
            DIM_WHITE,
        ),
        detail_line("rate", request.rate().label(), TEAL),
        detail_line("input tokens", token_value(request.input_tokens), DIM_WHITE),
        detail_line(
            "output tokens",
            token_value(request.output_tokens),
            DIM_WHITE,
        ),
        detail_line(
            "stream bytes",
            request.streamed_bytes.to_string(),
            DIM_WHITE,
        ),
        detail_line(
            "stream chunks",
            request.stream_chunks.to_string(),
            DIM_WHITE,
        ),
    ];
    let mut extra_lines = Vec::new();
    if let Some(error) = request.error.as_deref().filter(|error| !error.is_empty()) {
        extra_lines.push(detail_line("detail", error, YELLOW));
    }
    if let Some(path) = &request.traffic_capture_path {
        extra_lines.push(detail_line(
            "capture",
            path.to_string_lossy().into_owned(),
            DIM_WHITE,
        ));
    }

    if matches!(
        LayoutTier::for_outer_width(area.width),
        LayoutTier::Expanded | LayoutTier::Wide
    ) {
        const LEFT_FIELDS: [usize; 9] = [0, 1, 2, 3, 6, 7, 8, 9, 10];
        const RIGHT_FIELDS: [usize; 9] = [4, 5, 11, 12, 13, 14, 15, 16, 17];

        let block = panel("Request detail", true);
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let column_height = inner.height.min(LEFT_FIELDS.len() as u16);
        let column_area = Rect::new(inner.x, inner.y, inner.width, column_height);
        let columns = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .spacing(1)
            .split(column_area);
        let left = LEFT_FIELDS
            .iter()
            .map(|&index| fixed_lines[index].clone())
            .collect::<Vec<_>>();
        let right = RIGHT_FIELDS
            .iter()
            .map(|&index| fixed_lines[index].clone())
            .collect::<Vec<_>>();
        frame.render_widget(
            Paragraph::new(left).style(Style::default().bg(PANEL_BG)),
            columns[0],
        );
        frame.render_widget(
            Paragraph::new(right).style(Style::default().bg(PANEL_BG)),
            columns[1],
        );
        if !extra_lines.is_empty() && inner.height > column_height {
            frame.render_widget(
                Paragraph::new(extra_lines).style(Style::default().bg(PANEL_BG)),
                Rect::new(
                    inner.x,
                    inner.y.saturating_add(column_height),
                    inner.width,
                    inner.height.saturating_sub(column_height),
                ),
            );
        }
    } else {
        let mut lines = fixed_lines;
        lines.extend(extra_lines);
        frame.render_widget(
            Paragraph::new(lines)
                .style(Style::default().bg(PANEL_BG))
                .block(panel("Request detail", true)),
            area,
        );
    }
}

fn detail_line<'a>(label: &'static str, value: impl Into<String>, value_color: Color) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("  {label:<16}"), Style::default().fg(DIM)),
        Span::styled(value.into(), Style::default().fg(value_color)),
    ])
}

fn render_footer(frame: &mut ratatui::Frame<'_>, area: Rect, app: &MonitorApp) {
    let spans = vec![
        Span::raw(" "),
        Span::styled("q", Style::default().fg(TEAL)),
        Span::styled(
            if app.is_attached() {
                " detach  "
            } else {
                " quit  "
            },
            Style::default().fg(DIM),
        ),
        Span::styled("?", Style::default().fg(TEAL)),
        Span::styled(" help  ", Style::default().fg(DIM)),
        Span::styled("b", Style::default().fg(TEAL)),
        Span::styled(" setup  ", Style::default().fg(DIM)),
        Span::styled("arrows/j/k", Style::default().fg(TEAL)),
        Span::styled(" navigate  ", Style::default().fg(DIM)),
        Span::styled("Tab", Style::default().fg(TEAL)),
        Span::styled(" pane  ", Style::default().fg(DIM)),
        Span::styled("Enter", Style::default().fg(TEAL)),
        Span::styled(" open", Style::default().fg(DIM)),
    ];
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(BG)),
        area,
    );
}

fn render_shutdown_confirmation(frame: &mut ratatui::Frame<'_>, area: Rect) {
    let width = 44.min(area.width);
    let height = 5.min(area.height);
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, popup);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(Span::styled(
                "Shut down proxy?",
                Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
            )),
            Line::from(vec![
                Span::styled("y", Style::default().fg(TEAL)),
                Span::styled(" confirm   ", Style::default().fg(DIM_WHITE)),
                Span::styled("n/Esc/q", Style::default().fg(TEAL)),
                Span::styled(" cancel", Style::default().fg(DIM_WHITE)),
            ]),
        ])
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(YELLOW))
                .style(Style::default().bg(BG)),
        )
        .style(Style::default().bg(BG)),
        popup,
    );
}

fn render_shutdown_overlay(frame: &mut ratatui::Frame<'_>, area: Rect, tick: usize) {
    let width = 40.min(area.width);
    let height = 5.min(area.height);
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, popup);
    frame.render_widget(
        Paragraph::new(vec![
            Line::from(vec![
                Span::styled(format!("{} ", spinner(tick)), Style::default().fg(TEAL)),
                Span::styled(
                    "Shutting down...",
                    Style::default().fg(WHITE).add_modifier(Modifier::BOLD),
                ),
            ]),
            Line::from(Span::styled(
                "Press Ctrl-C to force quit",
                Style::default().fg(DIM_WHITE),
            )),
        ])
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(TEAL))
                .style(Style::default().bg(BG)),
        )
        .style(Style::default().bg(BG)),
        popup,
    );
}

fn render_help_overlay(frame: &mut ratatui::Frame<'_>, area: Rect, attached: bool) {
    let width = 48.min(area.width.saturating_sub(4)).max(24);
    let height = 12.min(area.height.saturating_sub(2)).max(8);
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(" Shortcuts ", Style::default().fg(TEAL)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(TEAL))
        .style(Style::default().bg(BG));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);
    let lines = [
        (
            "q / Ctrl-C",
            if attached {
                "detach dashboard"
            } else {
                "quit proxy"
            },
        ),
        ("?", "toggle help"),
        ("b", "toggle setup"),
        ("arrows", "navigate rows and panes"),
        ("j / k", "previous / next row"),
        ("Tab", "switch pane"),
        ("Enter", "open detail"),
        ("Esc", "close overlay / detail"),
    ];
    let content = lines
        .into_iter()
        .map(|(key, label)| {
            Line::from(vec![
                Span::raw("  "),
                Span::styled(format!("{key:<10}"), Style::default().fg(TEAL)),
                Span::styled(label, Style::default().fg(DIM_WHITE)),
            ])
        })
        .collect::<Vec<_>>();
    frame.render_widget(
        Paragraph::new(content).style(Style::default().bg(BG)),
        inner,
    );
}

fn render_setup_overlay(frame: &mut ratatui::Frame<'_>, area: Rect, setup_text: &str) {
    let width = 84.min(area.width.saturating_sub(4)).max(36);
    let content_height = setup_text.lines().count() as u16;
    let height = (content_height + 4)
        .min(area.height.saturating_sub(2))
        .max(8);
    let popup = Rect {
        x: area.x + area.width.saturating_sub(width) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    };
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(" Setup ", Style::default().fg(TEAL)))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(TEAL))
        .style(Style::default().bg(BG));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let mut lines = setup_text
        .lines()
        .map(|line| {
            let style = if line.starts_with("export ") {
                Style::default().fg(WHITE)
            } else {
                Style::default().fg(DIM_WHITE)
            };
            Line::from(vec![Span::raw("  "), Span::styled(line.to_string(), style)])
        })
        .collect::<Vec<_>>();
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::raw("  "),
        Span::styled("Esc", Style::default().fg(TEAL)),
        Span::styled(" close  ", Style::default().fg(DIM)),
        Span::styled("b", Style::default().fg(TEAL)),
        Span::styled(" toggle setup", Style::default().fg(DIM)),
    ]));
    frame.render_widget(
        Paragraph::new(lines)
            .style(Style::default().bg(BG))
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn mock_setup_text(port: u16, registry: &Registry) -> String {
    format!(
        "Mock mode uses deterministic simulated monitor traffic.\nNo proxy server is listening.\nRun `claude-code-proxy serve` to start the proxy.\n\n{}",
        setup_text(port, registry)
    )
}

pub fn setup_text(port: u16, registry: &Registry) -> String {
    let grouped = registry.grouped_models();
    let model_summary = ["codex", "kimi", "cursor"]
        .into_iter()
        .filter_map(|provider| {
            grouped
                .get(provider)
                .map(|models| format!("{provider}: {} models", models.len()))
        })
        .collect::<Vec<_>>()
        .join("  ");
    let mut lines = vec![
        format!("Logs: {}", paths::log_file().display()),
        format!("Config: {}", paths::config_dir().display()),
        format!("Providers: {model_summary}"),
    ];
    lines.push(format!(
        "export ANTHROPIC_BASE_URL=\"http://localhost:{port}\""
    ));
    lines.push("export ANTHROPIC_AUTH_TOKEN=\"anything\"".to_string());
    lines.push("export ANTHROPIC_MODEL=\"gpt-5.6-sol\"".to_string());
    lines.push("export ANTHROPIC_SMALL_FAST_MODEL=\"gpt-5.6-luna\"".to_string());
    lines.push("export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1".to_string());
    lines.join("\n")
}

fn format_duration(duration: Duration) -> String {
    let total = duration.as_secs();
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let seconds = total % 60;
    if hours > 0 {
        format!("{hours}h{minutes:02}m")
    } else if minutes > 0 {
        format!("{minutes}m{seconds:02}s")
    } else {
        format!("{seconds}s")
    }
}

fn format_request_duration(duration: Duration) -> String {
    if duration < Duration::from_secs(3_600) {
        format!("{:.2}s", duration.as_secs_f64())
    } else {
        format_duration(duration)
    }
}

fn format_system_time(time: SystemTime) -> String {
    format_system_time_in_zone(time, TimeZone::system())
}

fn format_reset_expiry(time: SystemTime) -> Option<String> {
    format_reset_expiry_in_zone(time, TimeZone::system())
}

fn format_reset_expiry_in_zone(time: SystemTime, time_zone: TimeZone) -> Option<String> {
    let timestamp = Timestamp::try_from(time).ok()?;
    Some(
        Zoned::new(timestamp, time_zone)
            .strftime("%-m/%-d")
            .to_string(),
    )
}

fn format_system_time_in_zone(time: SystemTime, time_zone: TimeZone) -> String {
    let Ok(timestamp) = Timestamp::try_from(time) else {
        return "-".to_string();
    };
    Zoned::new(timestamp, time_zone)
        .strftime("%H:%M:%S")
        .to_string()
}

#[cfg(test)]
mod tests {
    use ratatui::{backend::TestBackend, buffer::Buffer};

    use super::*;
    use crate::monitor::{EndpointKind, mock_state};

    fn draw(width: u16, height: u16, render: impl FnOnce(&mut ratatui::Frame<'_>)) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(render).unwrap();
        terminal.backend().buffer().clone()
    }

    fn buffer_text(buffer: &Buffer) -> String {
        (0..buffer.area.height)
            .map(|y| {
                (0..buffer.area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn placeholder_position(buffer: &Buffer, placeholder: &str) -> Option<(u16, u16)> {
        let symbols = placeholder
            .chars()
            .map(|character| character.to_string())
            .collect::<Vec<_>>();
        (0..buffer.area.height).find_map(|y| {
            (0..buffer.area.width).find_map(|x| {
                symbols
                    .iter()
                    .enumerate()
                    .all(|(offset, symbol)| {
                        x + (offset as u16) < buffer.area.width
                            && buffer[(x + offset as u16, y)].symbol() == symbol
                    })
                    .then_some((x, y))
            })
        })
    }

    fn assert_centered(buffer: &Buffer, placeholder: &str, expected_y: u16) {
        let (x, y) = placeholder_position(buffer, placeholder).unwrap();
        let left_space = x.saturating_sub(1);
        let right_space = buffer
            .area
            .width
            .saturating_sub(x + placeholder.chars().count() as u16 + 1);
        assert_eq!(y, expected_y);
        assert!(left_space.abs_diff(right_space) <= 1);
    }

    fn headers<K>(columns: &[ColumnSpec<K>]) -> Vec<&'static str> {
        columns.iter().map(|column| column.header).collect()
    }

    fn fixed_width<K: Copy + PartialEq>(columns: &[ColumnSpec<K>], key: K) -> Option<u16> {
        columns
            .iter()
            .find(|column| column.key == key)
            .and_then(|column| match column.width {
                layout::ColumnWidth::Fixed(width) => Some(width),
                layout::ColumnWidth::Flex(_) => None,
            })
    }

    fn flex_count<K>(columns: &[ColumnSpec<K>]) -> usize {
        columns
            .iter()
            .filter(|column| matches!(column.width, layout::ColumnWidth::Flex(_)))
            .count()
    }

    fn alignment<K: Copy + PartialEq>(columns: &[ColumnSpec<K>], key: K) -> Option<Alignment> {
        columns
            .iter()
            .find(|column| column.key == key)
            .map(|column| column.alignment)
    }

    #[test]
    fn format_system_time_applies_non_utc_time_zone() {
        let timestamp = SystemTime::UNIX_EPOCH + Duration::from_secs(20 * 60 * 60);
        let time_zone = TimeZone::fixed(jiff::tz::offset(5));

        assert_eq!(format_system_time_in_zone(timestamp, time_zone), "01:00:00");
    }

    #[test]
    fn reset_credit_expiry_uses_compact_local_month_and_day() {
        let timestamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1_789_948_800);
        let time_zone = TimeZone::fixed(jiff::tz::offset(0));

        assert_eq!(
            format_reset_expiry_in_zone(timestamp, time_zone).as_deref(),
            Some("9/21")
        );
    }

    #[test]
    fn request_duration_uses_hundredths_without_widening_duration_columns() {
        assert_eq!(
            format_request_duration(Duration::from_millis(6_910)),
            "6.91s"
        );
        assert_eq!(
            format_request_duration(Duration::from_millis(62_340)),
            "62.34s"
        );
        assert_eq!(format_request_duration(Duration::from_secs(3_600)), "1h00m");
    }

    #[test]
    fn request_tables_share_time_status_provider_model_rhythm() {
        assert_eq!(
            headers(&active_columns(LayoutTier::Medium))[..4],
            ["Started", "Status", "Provider", "Model"]
        );
        assert_eq!(
            headers(&recent_columns(LayoutTier::Medium))[..4],
            ["Finished", "Code", "Provider", "Model"]
        );
        assert_eq!(
            headers(&event_columns(LayoutTier::Medium))[..4],
            ["Time", "Code", "Provider", "Model"]
        );
    }

    #[test]
    fn wide_tables_share_content_column_widths() {
        let sessions = session_columns(LayoutTier::Wide, true);
        let active = active_columns(LayoutTier::Wide);
        let recent = recent_columns(LayoutTier::Wide);
        let events = event_columns(LayoutTier::Wide);

        assert_eq!(
            fixed_width(&sessions, SessionColumn::Project),
            Some(PROJECT_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&active, ActiveColumn::Project),
            Some(PROJECT_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&recent, RecentColumn::Project),
            Some(PROJECT_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&events, EventColumn::Project),
            Some(PROJECT_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&sessions, SessionColumn::Model),
            Some(MODEL_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&active, ActiveColumn::Model),
            Some(MODEL_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&recent, RecentColumn::Model),
            Some(MODEL_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&events, EventColumn::Model),
            Some(MODEL_WIDE_WIDTH)
        );
        assert_eq!(
            fixed_width(&active, ActiveColumn::Provider),
            Some(PROVIDER_WIDTH)
        );
        assert_eq!(
            fixed_width(&recent, RecentColumn::Provider),
            Some(PROVIDER_WIDTH)
        );
        assert_eq!(
            fixed_width(&active, ActiveColumn::Endpoint),
            Some(ENDPOINT_WIDE_WIDTH)
        );
        assert_eq!(flex_count(&active), 0);
    }

    #[test]
    fn responsive_schemas_fit_their_minimum_terminal_widths() {
        assert!(fixed_column_budget(&session_columns(LayoutTier::Emergency, false)) <= 75);
        assert!(fixed_column_budget(&session_columns(LayoutTier::Narrow, false)) <= 76);
        assert!(fixed_column_budget(&session_columns(LayoutTier::Medium, false)) <= 88);
        assert!(fixed_column_budget(&session_columns(LayoutTier::Expanded, false)) <= 118);
        assert!(fixed_column_budget(&session_columns(LayoutTier::Wide, true)) <= 168);

        assert!(fixed_column_budget(&active_columns(LayoutTier::Emergency)) <= 75);
        assert!(fixed_column_budget(&active_columns(LayoutTier::Narrow)) <= 76);
        assert!(fixed_column_budget(&active_columns(LayoutTier::Medium)) <= 88);
        assert!(fixed_column_budget(&active_columns(LayoutTier::Expanded)) <= 118);
        assert!(fixed_column_budget(&active_columns(LayoutTier::Wide)) <= 154);

        assert!(fixed_column_budget(&recent_columns(LayoutTier::Emergency)) <= 75);
        assert!(fixed_column_budget(&recent_columns(LayoutTier::Narrow)) <= 76);
        assert!(fixed_column_budget(&recent_columns(LayoutTier::Medium)) <= 88);
        assert!(fixed_column_budget(&recent_columns(LayoutTier::Expanded)) <= 118);
        assert!(fixed_column_budget(&recent_columns(LayoutTier::Wide)) <= 152);

        assert!(fixed_column_budget(&event_columns(LayoutTier::Emergency)) <= 75);
        assert!(fixed_column_budget(&event_columns(LayoutTier::Narrow)) <= 76);
        assert!(fixed_column_budget(&event_columns(LayoutTier::Medium)) <= 88);
        assert!(fixed_column_budget(&event_columns(LayoutTier::Expanded)) <= 118);
        assert!(fixed_column_budget(&event_columns(LayoutTier::Wide)) <= 152);
    }

    #[test]
    fn active_table_renders_expected_headers_at_tier_boundaries() {
        let state: MonitorSnapshot = mock_state().into();
        let render_at = |width| {
            let buffer = draw(width, 8, |frame| {
                render_active(
                    frame,
                    frame.area(),
                    &state.active,
                    &state.provider_egress,
                    0,
                )
            });
            buffer_text(&buffer)
        };

        let emergency = render_at(77);
        assert!(emergency.contains("Started"), "{emergency}");
        assert!(emergency.contains("Target"), "{emergency}");
        assert!(!emergency.contains("Rate"), "{emergency}");

        let narrow = render_at(78);
        assert!(narrow.contains("Provider"), "{narrow}");
        assert!(narrow.contains("Model"), "{narrow}");
        assert!(narrow.contains("Effort"), "{narrow}");
        assert!(!narrow.contains("Project"), "{narrow}");

        let medium = render_at(90);
        assert!(medium.contains("Provider"), "{medium}");
        assert!(medium.contains("Model"), "{medium}");
        assert!(medium.contains("Endpoint"), "{medium}");
        assert!(!medium.contains("Egress"), "{medium}");
        assert!(!medium.contains("Project"), "{medium}");

        let expanded = render_at(120);
        assert!(expanded.contains("Project"), "{expanded}");
        assert!(expanded.contains("Session"), "{expanded}");
        assert!(expanded.contains("Endpoint"), "{expanded}");
        assert!(!expanded.contains("Egress"), "{expanded}");
        assert!(!expanded.contains("In"), "{expanded}");

        let wide_edge = render_at(154);
        assert!(wide_edge.contains("Project"), "{wide_edge}");
        assert!(wide_edge.contains("Session"), "{wide_edge}");
        assert!(!wide_edge.contains("Egress"), "{wide_edge}");
        assert!(!wide_edge.contains("In"), "{wide_edge}");
        assert!(!wide_edge.contains("Out"), "{wide_edge}");

        let wide = render_at(156);
        assert!(wide.contains("Project"), "{wide}");
        assert!(wide.contains("Session"), "{wide}");
        assert!(!wide.contains("Egress"), "{wide}");
        assert!(!wide.contains("TTFB"), "{wide}");
        assert!(wide.contains("In"), "{wide}");
        assert!(wide.contains("Out"), "{wide}");

        let timed_wide = render_at(181);
        assert!(timed_wide.contains("Egress"), "{timed_wide}");
        assert!(timed_wide.contains("TTFB"), "{timed_wide}");
        assert!(timed_wide.contains("Elapsed"), "{timed_wide}");

        let timed_buffer = draw(181, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        });
        let (ttfb_x, header_y) = placeholder_position(&timed_buffer, "TTFB").unwrap();
        assert_eq!(timed_buffer[(ttfb_x + 3, header_y + 3)].symbol(), "-");
    }

    #[test]
    fn active_egress_width_tracks_the_longest_visible_address() {
        let mut state: MonitorSnapshot = mock_state().into();
        assert_eq!(
            active_egress_width(&state.active, &state.provider_egress),
            EGRESS_MIN_WIDTH
        );

        let address = "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff";
        state.provider_egress.insert(
            "codex".to_string(),
            EgressState::Available(address.to_string()),
        );

        assert_eq!(
            active_egress_width(&state.active, &state.provider_egress),
            EGRESS_MAX_WIDTH
        );
    }

    #[test]
    fn wide_active_table_shows_compact_ipv4_without_squeezing_project() {
        let state: MonitorSnapshot = mock_state().into();
        let egress_width = active_egress_width(&state.active, &state.provider_egress);
        let minimum_outer_width =
            fixed_column_budget(&active_columns(LayoutTier::Wide)) + 1 + egress_width + 2;

        let hidden = buffer_text(&draw(minimum_outer_width - 1, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        }));
        assert!(!hidden.contains("Egress"), "{hidden}");

        let columns = active_columns_for_width(220, egress_width);
        let widths = column_constraints(&columns);
        let project_index = columns
            .iter()
            .position(|column| column.key == ActiveColumn::Project)
            .unwrap();
        assert_eq!(
            fixed_width(&columns, ActiveColumn::Egress),
            Some(EGRESS_MIN_WIDTH)
        );
        assert_eq!(
            fixed_width(&columns, ActiveColumn::Ttfb),
            Some(DURATION_WIDTH)
        );
        assert_eq!(
            table_column_width(Rect::new(0, 0, 220, 1), &widths, project_index),
            usize::from(PROJECT_WIDE_WIDTH)
        );

        let visible = buffer_text(&draw(220, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        }));
        assert!(visible.contains("Egress"), "{visible}");
        assert!(visible.contains("TTFB"), "{visible}");
        assert!(visible.contains("4.00s"), "{visible}");
        assert!(visible.contains("178.249.214.12"), "{visible}");
        assert!(visible.contains("claude-code-pro…"), "{visible}");
    }

    #[test]
    fn wide_active_table_keeps_full_ipv6_egress() {
        let mut state: MonitorSnapshot = mock_state().into();
        let address = "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff";
        state.provider_egress.insert(
            "codex".to_string(),
            EgressState::Available(address.to_string()),
        );
        let egress_width = active_egress_width(&state.active, &state.provider_egress);
        let minimum_outer_width =
            fixed_column_budget(&active_columns(LayoutTier::Wide)) + 1 + egress_width + 2;

        let egress_only = draw(minimum_outer_width, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        });
        let egress_only = buffer_text(&egress_only);
        assert!(egress_only.contains(address));
        assert!(!egress_only.contains("TTFB"), "{egress_only}");

        let timed = draw(minimum_outer_width + DURATION_WIDTH + 1, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        });
        assert!(buffer_text(&timed).contains("TTFB"));
    }

    #[test]
    fn wide_recent_table_adds_ttfb_without_replacing_latency() {
        let without_ttfb = recent_columns_for_width(162);
        assert!(
            without_ttfb
                .iter()
                .all(|column| column.key != RecentColumn::Ttfb)
        );
        assert!(
            without_ttfb
                .iter()
                .any(|column| column.key == RecentColumn::Latency)
        );

        let with_ttfb = recent_columns_for_width(163);
        assert_eq!(
            fixed_width(&with_ttfb, RecentColumn::Ttfb),
            Some(DURATION_WIDTH)
        );
        assert_eq!(
            fixed_width(&with_ttfb, RecentColumn::Latency),
            Some(DURATION_WIDTH)
        );

        let state: MonitorSnapshot = mock_state().into();
        let rendered = buffer_text(&draw(220, 8, |frame| {
            render_recent(frame, frame.area(), &state.recent, 0, false)
        }));
        assert!(rendered.contains("TTFB"), "{rendered}");
        assert!(rendered.contains("Latency"), "{rendered}");
        assert!(rendered.contains("1.25s"), "{rendered}");
        assert!(rendered.contains("4.82s"), "{rendered}");
    }

    #[test]
    fn schemas_only_flex_expandable_content_columns() {
        for tier in [
            LayoutTier::Emergency,
            LayoutTier::Narrow,
            LayoutTier::Medium,
            LayoutTier::Expanded,
            LayoutTier::Wide,
        ] {
            let sessions = session_columns(tier, tier == LayoutTier::Wide);
            let active = active_columns(tier);
            let recent = recent_columns(tier);
            let events = event_columns(tier);

            assert_eq!(flex_count(&sessions), 1);
            assert_eq!(flex_count(&active), usize::from(tier != LayoutTier::Wide));
            assert_eq!(flex_count(&recent), 1);
            assert_eq!(flex_count(&events), 1);
            assert_eq!(
                sessions
                    .iter()
                    .filter(|column| column.header.is_empty())
                    .count(),
                1
            );
            assert!(active.iter().all(|column| !column.header.is_empty()));
            assert!(recent.iter().all(|column| !column.header.is_empty()));
            assert!(events.iter().all(|column| !column.header.is_empty()));
        }
    }

    #[test]
    fn metric_columns_are_right_aligned() {
        let sessions = session_columns(LayoutTier::Wide, true);
        for key in [
            SessionColumn::Active,
            SessionColumn::Requests,
            SessionColumn::Failures,
            SessionColumn::Input,
            SessionColumn::Output,
            SessionColumn::Rate,
        ] {
            assert_eq!(alignment(&sessions, key), Some(Alignment::Right));
        }

        let active = active_columns_for_width(220, EGRESS_MIN_WIDTH);
        for key in [
            ActiveColumn::Input,
            ActiveColumn::Output,
            ActiveColumn::Rate,
            ActiveColumn::Ttfb,
            ActiveColumn::Elapsed,
        ] {
            assert_eq!(alignment(&active, key), Some(Alignment::Right));
        }

        let recent = recent_columns_for_width(220);
        for key in [
            RecentColumn::Code,
            RecentColumn::Ttfb,
            RecentColumn::Latency,
            RecentColumn::Rate,
            RecentColumn::Input,
            RecentColumn::Output,
        ] {
            assert_eq!(alignment(&recent, key), Some(Alignment::Right));
        }
    }

    #[test]
    fn narrow_schemas_use_available_space_for_context() {
        let sessions = session_columns(LayoutTier::Narrow, false);
        assert!(
            sessions
                .iter()
                .any(|column| column.key == SessionColumn::Project)
        );
        assert!(
            sessions
                .iter()
                .any(|column| column.key == SessionColumn::Target)
        );

        let active = active_columns(LayoutTier::Narrow);
        assert!(
            active
                .iter()
                .any(|column| column.key == ActiveColumn::Provider)
        );
        assert!(
            active
                .iter()
                .any(|column| column.key == ActiveColumn::Model)
        );
        assert!(
            active
                .iter()
                .any(|column| column.key == ActiveColumn::Effort)
        );

        let recent = recent_columns(LayoutTier::Narrow);
        assert!(
            recent
                .iter()
                .any(|column| column.key == RecentColumn::Provider)
        );
        assert!(
            recent
                .iter()
                .any(|column| column.key == RecentColumn::Input)
        );
        assert!(
            recent
                .iter()
                .any(|column| column.key == RecentColumn::Output)
        );

        let events = event_columns(LayoutTier::Emergency);
        assert_eq!(headers(&events), ["Time", "Code", "Message"]);
    }

    #[test]
    fn display_session_id_shortens_uuids() {
        assert_eq!(
            display_session_id(Some("57c7c914-ada4-4f40-9672-985f950fbb66")),
            "57c7c914"
        );
    }

    #[test]
    fn display_session_id_handles_atypical_ids() {
        assert_eq!(display_session_id(Some("custom-session")), "custom-session");
        assert_eq!(display_session_id(Some("")), "no-session");
        assert_eq!(display_session_id(None), "no-session");
    }

    #[test]
    fn ellipsize_marks_truncated_values() {
        assert_eq!(ellipsize("claude-sonnet-4-6", 16), "claude-sonnet-4…");
        assert_eq!(ellipsize("gpt-5.6-sol", 16), "gpt-5.6-sol");
        assert_eq!(ellipsize("anything", 0), "");
    }

    #[test]
    fn token_sparkline_uses_fixed_wall_clock_buckets() {
        let samples = [
            (SystemTime::UNIX_EPOCH + Duration::from_secs(78), 2_000),
            (SystemTime::UNIX_EPOCH + Duration::from_secs(85), 3_000),
            (SystemTime::UNIX_EPOCH + Duration::from_secs(100), 4_000),
        ];
        let bucket_start = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let bucket_end = SystemTime::UNIX_EPOCH + Duration::from_secs(109);
        let next_bucket = SystemTime::UNIX_EPOCH + Duration::from_secs(110);

        assert_eq!(token_sparkline(&[], 4, bucket_start), "    ");
        assert_eq!(token_sparkline(&samples, 4, bucket_start), "▄▆ █");
        assert_eq!(token_sparkline(&samples, 4, bucket_end), "▄▆ █");
        assert_eq!(token_sparkline(&samples, 4, next_bucket), "▆ █ ");
        assert_eq!(token_sparkline(&samples, 0, bucket_start), "");
    }

    #[test]
    fn token_sparkline_uses_fixed_shared_scale() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let current = (now, 2_000);
        let offscreen_peak = (SystemTime::UNIX_EPOCH, 4_000);

        assert_eq!(token_sparkline(&[current], 2, now), " ▄");
        assert_eq!(token_sparkline(&[offscreen_peak, current], 2, now), " ▄");
        assert_eq!(token_sparkline(&[(now, 10_000)], 1, now), "█");
    }

    #[test]
    fn activity_graph_ignores_positive_viewer_clock_skew() {
        let snapshot_at = SystemTime::UNIX_EPOCH + Duration::from_secs(10_000);
        let viewer_now = snapshot_at + Duration::from_secs(3_600);
        let samples = [(snapshot_at, 4_000)];
        let monitor = MonitorHandle::new(10);
        monitor.request_started(
            "request-1",
            Some("session-1".into()),
            Some(1),
            EndpointKind::Messages,
        );
        monitor.request_completed("request-1", 200, Some(10), Some(4_000));
        let mut snapshot: MonitorSnapshot = monitor.snapshot().into();
        snapshot.snapshot_at = snapshot_at;
        snapshot.sessions[0].output_token_samples = samples.into();

        assert_eq!(token_sparkline(&samples, 4, viewer_now), "    ");
        let rendered = draw(90, 8, |frame| {
            render_sessions(
                frame,
                frame.area(),
                &snapshot.sessions,
                0,
                true,
                snapshot.snapshot_at,
            )
        });
        assert!(buffer_text(&rendered).contains('█'));
    }

    #[test]
    fn activity_graph_ignores_negative_viewer_clock_skew() {
        let snapshot_at = SystemTime::UNIX_EPOCH + Duration::from_secs(10_000);
        let viewer_now = snapshot_at - Duration::from_secs(3_600);
        let samples = [(snapshot_at, 4_000)];
        let monitor = MonitorHandle::new(10);
        monitor.request_started(
            "request-1",
            Some("session-1".into()),
            Some(1),
            EndpointKind::Messages,
        );
        monitor.request_completed("request-1", 200, Some(10), Some(4_000));
        let mut snapshot: MonitorSnapshot = monitor.snapshot().into();
        snapshot.snapshot_at = snapshot_at;
        snapshot.sessions[0].output_token_samples = samples.into();

        assert_eq!(token_sparkline(&samples, 4, viewer_now), "    ");
        let rendered = draw(90, 8, |frame| {
            render_sessions(
                frame,
                frame.area(),
                &snapshot.sessions,
                0,
                true,
                snapshot.snapshot_at,
            )
        });
        assert!(buffer_text(&rendered).contains('█'));
    }

    #[test]
    fn token_sparkline_dims_the_current_bucket() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
        let samples = [
            (SystemTime::UNIX_EPOCH + Duration::from_secs(95), 2_000),
            (now, 4_000),
        ];

        let line = token_sparkline_line(&samples, 2, now);

        assert_eq!(line.spans[0].content, "▄");
        assert_eq!(line.spans[0].style.fg, Some(BLUE));
        assert_eq!(line.spans[1].content, "█");
        assert_eq!(line.spans[1].style.fg, Some(DIM));
    }

    #[test]
    fn session_sparkline_appears_at_medium_width_and_expands() {
        let monitor = MonitorHandle::new(10);
        for (index, tokens) in [1_000, 2_000, 4_000].into_iter().enumerate() {
            let request_id = format!("request-{index}");
            monitor.request_started(
                &request_id,
                Some("sess-1".to_string()),
                Some(index as u64 + 1),
                EndpointKind::Messages,
            );
            monitor.provider_selected(&request_id, "codex", "gpt-5.6-sol", None);
            monitor.request_completed(&request_id, 200, Some(100), Some(tokens));
        }
        let state: MonitorSnapshot = monitor.snapshot().into();
        let render_at = |width| {
            let buffer = draw(width, 8, |frame| {
                render_sessions(
                    frame,
                    frame.area(),
                    &state.sessions,
                    0,
                    true,
                    state.snapshot_at,
                )
            });
            buffer_text(&buffer)
        };
        let spark_chars = |text: &str| {
            text.chars()
                .filter(|ch| matches!(ch, '▁' | '▂' | '▃' | '▄' | '▅' | '▆' | '▇' | '█'))
                .count()
        };

        let emergency = render_at(77);
        assert!(!emergency.contains("Trend"), "{emergency}");
        assert_eq!(spark_chars(&emergency), 0, "{emergency}");

        let narrow = render_at(78);
        assert!(narrow.contains("Trend"), "{narrow}");
        assert!(spark_chars(&narrow) > 0, "{narrow}");

        let medium = render_at(90);
        assert!(medium.contains("Tok/10s"), "{medium}");
        assert!(spark_chars(&medium) > 0, "{medium}");

        let expanded = render_at(120);
        assert!(expanded.contains("Tokens/10s"), "{expanded}");
        assert!(spark_chars(&expanded) > 0, "{expanded}");

        let wide = render_at(SESSION_SPARKLINE_MIN_WIDTH);
        assert!(wide.contains("Tokens/10s · 4k"), "{wide}");
        assert!(spark_chars(&wide) > 0, "{wide}");
    }

    #[test]
    fn subscription_usage_responsively_preserves_quota_meaning() {
        let state: MonitorSnapshot = mock_state().into();
        let quota = state.provider_quotas.get("codex").unwrap();
        let render_at = |width| {
            let buffer = draw(width, 3, |frame| {
                render_subscription_usage(
                    frame,
                    frame.area(),
                    quota,
                    state.provider_reset_credits.get("codex"),
                )
            });
            buffer_text(&buffer)
        };

        let emergency = render_at(77);
        assert!(emergency.contains("Subscription usage"), "{emergency}");
        assert!(emergency.contains("Week 41% left"), "{emergency}");
        assert!(!emergency.contains("5h"), "{emergency}");

        let narrow = render_at(78);
        assert!(narrow.contains("5h 72%"), "{narrow}");
        assert!(narrow.contains("Week 41%"), "{narrow}");
        assert!(!narrow.contains('█'), "{narrow}");

        let medium = render_at(90);
        assert!(medium.contains("5h 72% left"), "{medium}");
        assert!(medium.contains("reset"), "{medium}");

        let expanded = render_at(120);
        assert!(expanded.contains('█'), "{expanded}");
        assert!(expanded.contains("extra credits available"), "{expanded}");
        assert!(expanded.contains("resets 2"), "{expanded}");
        assert!(!expanded.contains("earliest expires"), "{expanded}");

        let minimum_wide = render_at(154);
        assert!(minimum_wide.contains("resets 2"), "{minimum_wide}");
        assert!(minimum_wide.contains("updated 3s ago"), "{minimum_wide}");

        let compact_expiry = render_at(180);
        assert!(compact_expiry.contains("72% left"), "{compact_expiry}");
        assert!(compact_expiry.contains("41% left"), "{compact_expiry}");
        assert!(compact_expiry.contains("resets 2"), "{compact_expiry}");
        assert!(compact_expiry.contains("exp "), "{compact_expiry}");
        assert!(!compact_expiry.contains("full resets"), "{compact_expiry}");
        assert!(
            compact_expiry.contains("updated 3s ago"),
            "{compact_expiry}"
        );

        let wide = render_at(190);
        assert!(wide.contains("full resets 2"), "{wide}");
        assert!(wide.contains("earliest expires"), "{wide}");
        assert!(wide.contains("updated 3s ago"), "{wide}");
    }

    #[test]
    fn subscription_usage_compact_expiry_preserves_dynamic_status_at_180_columns() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_798_588_800);
        let mut state: MonitorSnapshot = mock_state().into();
        let quota = state.provider_quotas.get_mut("codex").unwrap();
        quota.updated_at = now - Duration::from_secs(99);
        quota.windows[0].resets_at = Some(now + Duration::from_secs(6_180));
        quota.windows[1].resets_at = Some(now + Duration::from_secs(507_600));
        let reset_credits = ProviderResetCredits {
            available_count: 10,
            earliest_expires_at: Some(now + Duration::from_secs(86_400)),
        };

        let rendered = draw(180, 3, |frame| {
            let line = quota_line(quota, Some(&reset_credits), LayoutTier::Wide, 180, now);
            frame.render_widget(Paragraph::new(line), Rect::new(1, 1, 178, 1));
        });
        let rendered = buffer_text(&rendered);

        assert!(rendered.contains("resets 10 · exp 12/31"), "{rendered}");
        assert!(rendered.contains("updated 1m39s ago"), "{rendered}");
    }

    #[test]
    fn subscription_usage_shows_zero_resets_without_an_expiry() {
        let state: MonitorSnapshot = mock_state().into();
        let quota = state.provider_quotas.get("codex").unwrap();
        let reset_credits = ProviderResetCredits {
            available_count: 0,
            earliest_expires_at: Some(SystemTime::now() + Duration::from_secs(86_400)),
        };

        let line = quota_line(
            quota,
            Some(&reset_credits),
            LayoutTier::Wide,
            190,
            SystemTime::now(),
        )
        .to_string();

        assert!(line.contains("full resets 0"), "{line}");
        assert!(!line.contains("expires"), "{line}");
    }

    #[test]
    fn subscription_usage_expands_a_single_week_window() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let mut quota = ProviderQuota {
            windows: vec![ProviderQuotaWindow {
                used_percent: 74.0,
                window_minutes: 10_080,
                resets_at: Some(now + Duration::from_secs(90_061)),
            }],
            limit_reached: false,
            credits: ProviderCredits {
                has_credits: Some(false),
                unlimited: Some(false),
                balance: None,
            },
            updated_at: now - Duration::from_secs(9),
        };
        let wide = quota_line(&quota, None, LayoutTier::Wide, 180, now).to_string();
        let expanded = quota_line(&quota, None, LayoutTier::Expanded, 120, now).to_string();

        for line in [&wide, &expanded] {
            assert!(line.contains("Week"), "{line}");
            assert!(line.contains("26% left"), "{line}");
            assert!(line.contains("reset 1d01h01m01s"), "{line}");
            assert!(line.contains("extra credits unavailable"), "{line}");
            assert!(line.contains("9s ago"), "{line}");
            assert!(!line.contains("5h"), "{line}");
            assert!(!line.contains("5h   unavailable"), "{line}");
        }
        assert_eq!(
            wide.chars().filter(|ch| *ch == '█' || *ch == '░').count(),
            30
        );
        assert_eq!(
            expanded
                .chars()
                .filter(|ch| *ch == '█' || *ch == '░')
                .count(),
            18
        );

        let rendered = draw(120, 3, |frame| {
            let line = quota_line(&quota, None, LayoutTier::Expanded, 120, now);
            frame.render_widget(Paragraph::new(line), frame.area());
        });
        let rendered = buffer_text(&rendered);
        assert!(rendered.contains("extra credits unavailable"), "{rendered}");
        assert!(rendered.contains("9s ago"), "{rendered}");

        quota.windows[0].window_minutes = 300;
        let five_hour = quota_line(&quota, None, LayoutTier::Expanded, 120, now).to_string();
        assert!(five_hour.contains("5h"), "{five_hour}");
        assert!(!five_hour.contains("Week"), "{five_hour}");
        assert!(!five_hour.contains("Week unavailable"), "{five_hour}");
    }

    #[test]
    fn monitor_hides_subscription_panel_until_a_quota_snapshot_arrives() {
        let state: MonitorSnapshot = MonitorHandle::new(10).snapshot().into();
        let mut app = MonitorApp {
            listen_url: "mock://tui-demo".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: None,
        };

        let screen = draw(120, 30, |frame| render(frame, &mut app, &state));
        assert!(!buffer_text(&screen).contains("Subscription usage"));
    }

    #[test]
    fn monitor_places_subscription_usage_directly_below_the_header() {
        let state: MonitorSnapshot = mock_state().into();
        let mut app = MonitorApp {
            listen_url: "mock://tui-demo".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: None,
        };

        let screen = draw(120, 30, |frame| render(frame, &mut app, &state));
        let text = buffer_text(&screen);
        let lines = text.lines().map(str::trim_end).collect::<Vec<_>>();
        assert!(lines[0].contains("claude-code-proxy"), "{}", lines[0]);
        assert!(lines[1].contains("Subscription usage"), "{}", lines[1]);
    }

    #[test]
    fn quota_values_are_clamped_and_reset_countdown_never_goes_negative() {
        let low = ProviderQuotaWindow {
            used_percent: 150.0,
            window_minutes: 300,
            resets_at: Some(SystemTime::UNIX_EPOCH),
        };
        let high = ProviderQuotaWindow {
            used_percent: -25.0,
            window_minutes: 10_080,
            resets_at: None,
        };

        assert_eq!(quota_remaining_percent(&low), 0.0);
        assert_eq!(quota_remaining_percent(&high), 100.0);
        assert_eq!(
            quota_reset_label(&low, SystemTime::now(), false).as_deref(),
            Some("0m")
        );
    }

    #[test]
    fn empty_tables_hide_columns_and_center_placeholders() {
        let sessions = draw(40, 9, |frame| {
            render_sessions(frame, frame.area(), &[], 0, true, SystemTime::now())
        });
        let sessions_text = buffer_text(&sessions);
        assert_centered(&sessions, "No sessions", 4);
        assert!(!sessions_text.contains("provider"));
        assert!(sessions_text.contains("No sessions"));

        let provider_egress = HashMap::new();
        let active = draw(27, 6, |frame| {
            render_active(frame, frame.area(), &[], &provider_egress, 0)
        });
        let active_text = buffer_text(&active);
        assert_centered(&active, "No active requests", 2);
        assert!(!active_text.contains("started"));
        assert!(active_text.contains("No active requests"));

        let recent = draw(40, 9, |frame| {
            render_recent(frame, frame.area(), &[], 0, false)
        });
        let recent_text = buffer_text(&recent);
        assert_centered(&recent, "No recent requests", 4);
        assert!(!recent_text.contains("finished"));
        assert!(recent_text.contains("No recent requests"));

        let events = draw(40, 9, |frame| render_events(frame, frame.area(), &[]));
        let events_text = buffer_text(&events);
        assert_centered(&events, "No events", 4);
        assert!(!events_text.contains("time"));
        assert!(events_text.contains("No events"));
    }

    #[test]
    fn active_status_keeps_full_label_at_narrow_width() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.upstream_started("request-1");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let active = draw(88, 6, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        });

        let active_text = buffer_text(&active);
        assert!(active_text.contains("⠋ upstream"), "{active_text}");
    }

    #[test]
    fn active_compacting_status_is_distinct_at_narrow_width() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.compaction_started("request-1");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let active = draw(88, 6, |frame| {
            render_active(
                frame,
                frame.area(),
                &state.active,
                &state.provider_egress,
                0,
            )
        });

        let active_text = buffer_text(&active);
        assert!(active_text.contains("⠋compacting"), "{active_text}");
        assert_eq!(status_color("compacting"), PURPLE);
    }

    #[test]
    fn populated_tables_render_rows_without_placeholders() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started(
            "request-1",
            Some("sess-1".to_string()),
            Some(1),
            EndpointKind::Messages,
        );
        monitor.project_resolved("request-1", "example-project");
        monitor.provider_selected(
            "request-1",
            "codex",
            "gpt-5.6-sol",
            Some("high".to_string()),
        );
        let active_state: MonitorSnapshot = monitor.snapshot().into();

        let sessions = draw(170, 8, |frame| {
            render_sessions(
                frame,
                frame.area(),
                &active_state.sessions,
                0,
                true,
                active_state.snapshot_at,
            )
        });
        let sessions_text = buffer_text(&sessions);
        assert!(sessions_text.contains("Provider"));
        assert!(sessions_text.contains("Project"));
        assert!(sessions_text.contains("example-project"));
        assert!(sessions_text.contains("sess-1"));
        assert!(!sessions_text.contains("No sessions"));

        let active = draw(120, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &active_state.active,
                &active_state.provider_egress,
                0,
            )
        });
        let active_text = buffer_text(&active);
        assert!(active_text.contains("Started"));
        assert!(active_text.contains("gpt-5.6-sol"));
        assert!(!active_text.contains("No active requests"));

        monitor.request_completed("request-1", 200, Some(100), Some(25));
        let completed_state: MonitorSnapshot = monitor.snapshot().into();
        let recent = draw(140, 8, |frame| {
            render_recent(frame, frame.area(), &completed_state.recent, 0, false)
        });
        let recent_text = buffer_text(&recent);
        assert!(recent_text.contains("Finished"));
        assert!(recent_text.contains("200"));
        assert!(!recent_text.contains("No recent requests"));

        let events = draw(100, 8, |frame| {
            render_events(frame, frame.area(), &completed_state.recent)
        });
        assert!(buffer_text(&events).contains("No events"));
    }

    #[test]
    fn request_tables_share_response_model_mapping() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.provider_selected("request-1", "codex", "a", None);
        monitor.model_resolved("request-1", "b");
        monitor.response_model("request-1", "c");
        let active_state: MonitorSnapshot = monitor.snapshot().into();

        let active = draw(180, 8, |frame| {
            render_active(
                frame,
                frame.area(),
                &active_state.active,
                &active_state.provider_egress,
                0,
            )
        });
        assert!(buffer_text(&active).contains("a → b ← c"));

        monitor.request_failed("request-1", Some(502), "upstream rejected");
        let completed_state: MonitorSnapshot = monitor.snapshot().into();
        let recent = draw(180, 8, |frame| {
            render_recent(frame, frame.area(), &completed_state.recent, 0, false)
        });
        assert!(buffer_text(&recent).contains("a → b ← c"));

        let events = draw(180, 8, |frame| {
            render_events(frame, frame.area(), &completed_state.recent)
        });
        assert!(buffer_text(&events).contains("a → b ← c"));
    }

    #[test]
    fn selected_rows_scroll_into_table_viewports() {
        let state: MonitorSnapshot = mock_state().into();
        let sessions = (0..12)
            .map(|index| {
                let mut session = state.sessions[0].clone();
                session.session_id = Some(format!("row-{index:04}"));
                session
            })
            .collect::<Vec<_>>();
        let session_buffer = draw(120, 6, |frame| {
            render_sessions(frame, frame.area(), &sessions, 11, true, state.snapshot_at)
        });
        let session_text = buffer_text(&session_buffer);
        assert!(session_text.contains("row-0011"), "{session_text}");
        assert!(!session_text.contains("row-0000"), "{session_text}");

        let recent = (0..12)
            .map(|index| {
                let mut request = state.recent[0].clone();
                request.project = Some(format!("row-{index:04}"));
                request
            })
            .collect::<Vec<_>>();
        let recent_buffer = draw(120, 6, |frame| {
            render_recent(frame, frame.area(), &recent, 11, true)
        });
        let recent_text = buffer_text(&recent_buffer);
        assert!(recent_text.contains("row-0011"), "{recent_text}");
        assert!(!recent_text.contains("row-0000"), "{recent_text}");
    }

    #[test]
    fn mock_state_renders_representative_panes_at_wide_width() {
        let state: MonitorSnapshot = mock_state().into();
        let mut app = MonitorApp {
            listen_url: "mock://tui-demo".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: None,
        };

        let buffer = draw(180, 48, |frame| render(frame, &mut app, &state));
        let text = buffer_text(&buffer);

        assert!(text.contains("mock://tui-demo"), "{text}");
        assert!(text.contains("claude-code-proxy"), "{text}");
        assert!(text.contains("streaming"), "{text}");
        assert!(text.contains("gpt-5.6-terra"), "{text}");
        assert!(text.contains("upstream connection closed"), "{text}");
    }

    #[test]
    fn mock_request_detail_exposes_error_and_capture_fields() {
        let state: MonitorSnapshot = mock_state().into();
        let failed = state
            .recent
            .iter()
            .position(|request| request.request_id == "req-failed-kimi")
            .unwrap();

        let detail = draw(140, 22, |frame| {
            render_request_detail(frame, frame.area(), &state, failed)
        });
        let text = buffer_text(&detail);

        assert!(text.contains("req-failed-kimi"), "{text}");
        assert!(text.contains("upstream connection closed"), "{text}");
        assert!(text.contains("req-failed-kimi.json"), "{text}");
    }

    #[test]
    fn request_detail_uses_two_columns_at_expanded_width() {
        let state: MonitorSnapshot = mock_state().into();
        let completed = state
            .recent
            .iter()
            .position(|request| request.request_id == "req-complete-codex")
            .unwrap();

        let wide = draw(140, 13, |frame| {
            render_request_detail(frame, frame.area(), &state, completed)
        });
        let wide_text = buffer_text(&wide);
        let (wide_request_x, _) = placeholder_position(&wide, "request").unwrap();
        let (wide_ttfb_x, _) = placeholder_position(&wide, "ttfb").unwrap();
        let (wide_capture_x, _) = placeholder_position(&wide, "capture").unwrap();

        assert!(wide_ttfb_x > wide_request_x);
        assert_eq!(wide_capture_x, wide_request_x);
        assert!(wide_text.contains("1.25s"), "{wide_text}");
        assert!(wide_text.contains("4.82s"), "{wide_text}");
        assert!(wide_text.contains("stream chunks"), "{wide_text}");
        assert!(wide_text.contains("req-complete-codex"), "{wide_text}");

        let narrow = draw(119, 22, |frame| {
            render_request_detail(frame, frame.area(), &state, completed)
        });
        let (narrow_request_x, _) = placeholder_position(&narrow, "request").unwrap();
        let (narrow_ttfb_x, _) = placeholder_position(&narrow, "ttfb").unwrap();
        assert_eq!(narrow_ttfb_x, narrow_request_x);
    }

    #[test]
    fn recent_table_uses_error_indicator_at_medium_width() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.provider_selected("request-1", "codex", "gpt-5.6-sol", None);
        monitor.request_failed("request-1", Some(502), "upstream unavailable");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let recent = draw(110, 8, |frame| {
            render_recent(frame, frame.area(), &state.recent, 0, true)
        });
        let recent_text = buffer_text(&recent);

        assert!(recent_text.contains("!"), "{recent_text}");
        assert!(!recent_text.contains("Details"), "{recent_text}");
        assert!(
            !recent_text.contains("upstream unavailable"),
            "{recent_text}"
        );
    }

    #[test]
    fn recent_table_keeps_detail_text_at_wide_width() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.provider_selected("request-1", "codex", "gpt-5.6-sol", None);
        monitor.request_failed("request-1", Some(502), "upstream unavailable");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let recent = draw(180, 8, |frame| {
            render_recent(frame, frame.area(), &state.recent, 0, false)
        });
        let recent_text = buffer_text(&recent);

        assert!(recent_text.contains("Details"), "{recent_text}");
        assert!(
            recent_text.contains("upstream unavailable"),
            "{recent_text}"
        );
    }

    #[test]
    fn request_detail_renders_full_error_text() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started(
            "request-1",
            Some("sess-1".to_string()),
            Some(7),
            EndpointKind::Messages,
        );
        monitor.provider_selected(
            "request-1",
            "codex",
            "gpt-5.6-sol",
            Some("high".to_string()),
        );
        monitor.request_failed("request-1", Some(502), "upstream unavailable");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let detail = draw(120, 21, |frame| {
            render_request_detail(frame, frame.area(), &state, 0)
        });
        let detail_text = buffer_text(&detail);

        assert!(detail_text.contains("Request detail"), "{detail_text}");
        assert!(detail_text.contains("request-1"), "{detail_text}");
        assert!(detail_text.contains("sess-1"), "{detail_text}");
        assert!(detail_text.contains("ttfb"), "{detail_text}");
        assert!(detail_text.contains("latency"), "{detail_text}");
        assert!(
            detail_text.contains("upstream unavailable"),
            "{detail_text}"
        );
    }

    #[test]
    fn events_render_matching_request_rows_without_a_placeholder() {
        let monitor = MonitorHandle::new(10);
        monitor.request_started("request-1", None, None, EndpointKind::Messages);
        monitor.request_failed("request-1", Some(502), "upstream unavailable");
        let state: MonitorSnapshot = monitor.snapshot().into();

        let events = draw(100, 8, |frame| {
            render_events(frame, frame.area(), &state.recent)
        });
        let events_text = buffer_text(&events);
        assert!(events_text.contains("Time"));
        assert!(events_text.contains("502"));
        assert!(events_text.contains("upstream unavailable"));
        assert!(!events_text.contains("No events"));
    }

    #[test]
    fn shutdown_confirmation_can_be_cancelled_before_signalling_server() {
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
        let mut app = MonitorApp {
            listen_url: "http://127.0.0.1:3000".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: Some(shutdown_tx),
            shutdown_complete: Some(mpsc::channel().1),
        };

        app.request_shutdown_confirmation();
        assert_eq!(app.phase, MonitorPhase::ConfirmingShutdown);
        assert!(matches!(
            shutdown_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        let state: MonitorSnapshot = MonitorHandle::default().snapshot().into();
        let screen = draw(80, 24, |frame| render(frame, &mut app, &state));
        let text = buffer_text(&screen);
        assert!(text.contains("Shut down proxy?"), "{text}");
        assert!(text.contains("y confirm"), "{text}");
        assert!(text.contains("n/Esc/q cancel"), "{text}");

        app.cancel_shutdown_confirmation();
        assert_eq!(app.phase, MonitorPhase::Running);
        assert!(matches!(
            shutdown_rx.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));

        app.request_shutdown_confirmation();
        app.begin_shutdown();
        assert_eq!(app.phase, MonitorPhase::ShuttingDown);
        assert_eq!(shutdown_rx.try_recv(), Ok(()));
    }

    #[test]
    fn ctrl_c_starts_shutdown_then_requests_force_quit() {
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
        let (_shutdown_complete_tx, shutdown_complete_rx) = mpsc::channel();
        let mut app = MonitorApp {
            listen_url: "http://127.0.0.1:3000".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: Some(shutdown_tx),
            shutdown_complete: Some(shutdown_complete_rx),
        };

        assert!(!app.handle_ctrl_c());
        assert!(app.handle_ctrl_c());

        assert_eq!(app.phase, MonitorPhase::ShuttingDown);
        assert_eq!(shutdown_rx.try_recv(), Ok(()));
        let state: MonitorSnapshot = MonitorHandle::default().snapshot().into();
        let screen = draw(80, 24, |frame| render(frame, &mut app, &state));
        let text = buffer_text(&screen);
        assert!(text.contains("Shutting down..."));
        assert!(text.contains("Press Ctrl-C to force quit"));
    }

    #[test]
    fn shutdown_completion_accepts_notification_and_sender_drop() {
        let (complete_tx, complete_rx) = mpsc::channel();
        let app = MonitorApp {
            listen_url: String::new(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: Some(complete_rx),
        };

        assert!(!app.shutdown_is_complete());
        complete_tx.send(()).unwrap();
        assert!(app.shutdown_is_complete());

        let (complete_tx, complete_rx) = mpsc::channel();
        let mut app = app;
        app.shutdown_complete = Some(complete_rx);
        drop(complete_tx);
        assert!(app.shutdown_is_complete());
    }

    #[test]
    fn header_renders_configured_listen_url() {
        let app = MonitorApp {
            listen_url: "http://[::]:18765".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 0,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: Some(mpsc::channel().1),
        };
        let state: MonitorSnapshot = MonitorHandle::default().snapshot().into();

        let header = draw(100, 1, |frame| {
            render_header(frame, frame.area(), &app, &state)
        });

        assert!(buffer_text(&header).contains("http://[::]:18765"));
    }

    #[test]
    fn clamp_selection_caps_to_available_sessions() {
        let mut app = MonitorApp {
            listen_url: "http://127.0.0.1:3000".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 10,
            recent_selected: 10,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: Some(mpsc::channel().1),
        };

        app.clamp_selection(3, 4);
        assert_eq!(app.selected, 2);
        assert_eq!(app.recent_selected, 3);

        app.clamp_selection(0, 0);
        assert_eq!(app.selected, 0);
        assert_eq!(app.recent_selected, 0);
    }

    #[test]
    fn arrow_navigation_moves_between_focus_panes_at_edges() {
        let mut app = MonitorApp {
            listen_url: "http://127.0.0.1:3000".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 1,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: Some(mpsc::channel().1),
        };

        app.move_down(2, 3, true);
        assert_eq!(app.focus, FocusPane::Recent);
        assert_eq!(app.recent_selected, 0);

        app.move_up(2, 3, true);
        assert_eq!(app.focus, FocusPane::Sessions);
        assert_eq!(app.selected, 1);
    }

    #[test]
    fn vim_navigation_stays_within_focused_pane() {
        let mut app = MonitorApp {
            listen_url: "http://127.0.0.1:3000".to_string(),
            setup_text: String::new(),
            show_setup: false,
            show_help: false,
            detail: None,
            focus: FocusPane::Sessions,
            selected: 1,
            recent_selected: 0,
            tick: 0,
            phase: MonitorPhase::Running,
            shutdown: None,
            shutdown_complete: Some(mpsc::channel().1),
        };

        app.move_down(2, 3, false);
        assert_eq!(app.focus, FocusPane::Sessions);
        assert_eq!(app.selected, 1);

        app.focus = FocusPane::Recent;
        app.move_up(2, 3, false);
        assert_eq!(app.focus, FocusPane::Recent);
        assert_eq!(app.recent_selected, 0);
    }
}
