#![forbid(unsafe_code)]

mod app;
mod clipboard;
mod config;
mod selection;
mod ui;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Parser;
use crossterm::event::{DisableMouseCapture, EnableMouseCapture, Event, EventStream};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::{Backend, CrosstermBackend};

use agent_core::engine::{AgentEngine, EngineConfig};
use agent_core::policy::{DEFAULT_SHELL_ALLOW_PREFIXES, PolicyConfig, PolicyEngine};
use agent_core::provider::openai_compat::OpenAiCompatProvider;
use agent_core::schema::ModelProfile;
use agent_core::session::SessionStore;
use agent_core::shell::NativeShellAdapter;
use agent_core::tools::{OutputLimiter, ToolRegistry};

use crate::app::{App, AppAction, EngineEvent};
use crate::config::AppConfig;

#[derive(Debug, Parser)]
#[command(name = "shervis", version, about = "Shervis terminal coding agent")]
pub struct Cli {
    /// Workspace root directory (defaults to current working directory)
    #[arg(long)]
    pub workspace: Option<PathBuf>,

    /// Path to config.toml (defaults to XDG / Windows standard config dir)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Model profile name defined in config.toml
    #[arg(long, short = 'm')]
    pub model: Option<String>,

    /// Session JSONL file path (loads existing history if file exists, otherwise creates new)
    #[arg(long, short = 's')]
    pub session: Option<PathBuf>,

    /// Write a commented template config.toml to the default path (if absent) and exit
    #[arg(long)]
    pub init_config: bool,

    /// Non-interactive single-turn mode: send prompt, stream output to stdout, and exit
    /// (safety: any `Ask` approval request is automatically denied in headless mode)
    #[arg(long, short = 'p')]
    pub prompt: Option<String>,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    if cli.init_config {
        let path = match cli.config.clone().or_else(config::default_config_path) {
            Some(path) => path,
            None => {
                return Err(cli_error(
                    "cannot determine the default config directory; pass --config",
                ));
            }
        };
        match config::init_config(&path) {
            Ok(()) => println!("config template written to {}", path.display()),
            Err(config::ConfigError::AlreadyExists(existing)) => {
                eprintln!(
                    "config already exists, not overwritten: {}",
                    existing.display()
                );
            }
            Err(err) => return Err(err.into()),
        }
        return Ok(());
    }

    let workspace = resolve_workspace(cli.workspace)?;
    let (config, profile) = load_profile(cli.config.as_deref(), cli.model.as_deref())?;

    let provider = OpenAiCompatProvider::new()?;
    let policy = Arc::new(build_policy(&workspace, &config)?);
    let limiter = Arc::new(OutputLimiter::with_defaults(workspace.clone()));
    let registry = Arc::new(ToolRegistry::with_builtins());
    let engine = Arc::new(AgentEngine::new(
        Arc::new(provider),
        profile.clone(),
        policy,
        Arc::new(NativeShellAdapter),
        limiter,
        registry,
        EngineConfig {
            max_steps: config.max_steps,
            keep_recent_turns: config.keep_recent_turns,
        },
    ));

    let mut session = open_session(cli.session.clone(), &workspace, &profile)?;
    app::ensure_system_prompt(&mut session, &config, &workspace)?;

    if let Some(prompt) = cli.prompt {
        let mut stdout = io::stdout();
        let (_session, result) = app::run_headless_turn(engine, session, prompt, &mut stdout).await;
        println!();
        result?;
        return Ok(());
    }

    run_tui(engine, session, profile, workspace, config).await
}

fn cli_error(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(io::Error::other(message.into()))
}

fn resolve_workspace(arg: Option<PathBuf>) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let raw = match arg {
        Some(path) => path,
        None => std::env::current_dir()?,
    };
    let canonical = std::fs::canonicalize(&raw)
        .map_err(|err| cli_error(format!("cannot resolve workspace {}: {err}", raw.display())))?;
    if !canonical.is_dir() {
        return Err(cli_error(format!(
            "workspace is not a directory: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn load_profile(
    explicit_config: Option<&Path>,
    model: Option<&str>,
) -> Result<(AppConfig, ModelProfile), Box<dyn std::error::Error>> {
    let config_path = match explicit_config {
        Some(path) => Some(path.to_path_buf()),
        None => config::default_config_path().filter(|path| path.exists()),
    };

    let Some(path) = config_path else {
        let default_hint = config::default_config_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<config dir>/config.toml".to_string());
        return match config::profile_from_env() {
            Ok(profile) => Ok((AppConfig::default(), profile)),
            Err(err) => Err(cli_error(format!("{err} (looked for {default_hint})"))),
        };
    };

    let config = config::load_config(&path)?;
    let profile = config::resolve_model_profile(&config, model)?;
    Ok((config, profile))
}

fn build_policy(
    workspace: &Path,
    config: &AppConfig,
) -> Result<PolicyEngine, Box<dyn std::error::Error>> {
    let prefixes = config.shell_allow_prefixes.clone().unwrap_or_else(|| {
        DEFAULT_SHELL_ALLOW_PREFIXES
            .iter()
            .map(|prefix| prefix.to_string())
            .collect()
    });
    let engine = PolicyEngine::with_config(PolicyConfig {
        workspace_root: workspace.to_path_buf(),
        shell_allow_prefixes: prefixes,
    })?;
    Ok(engine)
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn open_session(
    explicit: Option<PathBuf>,
    workspace: &Path,
    profile: &ModelProfile,
) -> Result<SessionStore, Box<dyn std::error::Error>> {
    let now = now_unix();
    let path = match explicit {
        Some(path) => path,
        None => {
            let dir = config::default_sessions_dir().ok_or_else(|| {
                cli_error("cannot determine the default session directory; pass --session")
            })?;
            dir.join(format!("session_{now}.jsonl"))
        }
    };
    let existing = std::fs::metadata(&path)
        .map(|meta| meta.len() > 0)
        .unwrap_or(false);
    if existing {
        return Ok(SessionStore::load(&path)?);
    }
    Ok(app::create_session_file(path, workspace, &profile.model)?)
}

async fn run_tui(
    engine: Arc<AgentEngine>,
    session: SessionStore,
    profile: ModelProfile,
    workspace: PathBuf,
    config: AppConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut app = App::with_config(engine, session, profile.name.clone(), workspace, config);

    // Restore the terminal before the default panic output if anything goes wrong.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        default_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let result = tui_loop(&mut terminal, &mut app).await;

    let _ = disable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        DisableMouseCapture,
        LeaveAlternateScreen,
        crossterm::cursor::Show
    );
    let _ = terminal.show_cursor();

    result?;
    Ok(())
}

async fn tui_loop<B: Backend + io::Write>(
    terminal: &mut Terminal<B>,
    app: &mut App,
) -> io::Result<()> {
    let mut events = EventStream::new();
    loop {
        terminal.draw(|frame| ui::draw(frame, app))?;
        tokio::select! {
            terminal_event = events.next() => {
                match terminal_event {
                    Some(Ok(Event::Key(key))) => {
                        let action = app.handle_key(key);
                        if action == AppAction::Quit {
                            break;
                        }
                        apply_action(action, terminal, app)?;
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        let action = app.handle_mouse(mouse);
                        apply_action(action, terminal, app)?;
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        // Wrapped row indices from the old width are stale.
                        app.clear_selection();
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
            engine_event = app.next_engine_event() => {
                match engine_event {
                    EngineEvent::Core(event) => app.handle_core_event(event),
                    EngineEvent::Done(turn) => app.complete_turn(turn),
                }
            }
        }
        if app.should_quit {
            break;
        }
    }
    Ok(())
}

fn apply_action<B: Backend + io::Write>(
    action: AppAction,
    terminal: &mut Terminal<B>,
    app: &mut App,
) -> io::Result<()> {
    match action {
        AppAction::None | AppAction::Quit => {}
        AppAction::ToggleMouseCapture => {
            if app.mouse_capture_enabled {
                execute!(terminal.backend_mut(), EnableMouseCapture)?;
            } else {
                execute!(terminal.backend_mut(), DisableMouseCapture)?;
            }
        }
        AppAction::CopyToClipboard(text) => {
            // OSC 52 goes straight to stdout, not through the ratatui backend.
            let mut stdout = io::stdout();
            if let Ok(outcome) = clipboard::write_osc52(&mut stdout, &text) {
                app.set_copy_notice(outcome);
            }
        }
    }
    Ok(())
}
