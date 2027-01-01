//! Config file loading (TOML), XDG / Windows standard locations, template generation
//! and the restricted environment-variable fallback.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use serde::Deserialize;
use serde_json::{Map, Value};
use thiserror::Error;

use agent_core::schema::ModelProfile;

const APP_QUALIFIER: &str = "";
const APP_ORGANIZATION: &str = "";
const APP_NAME: &str = "shervis-agent";

pub fn default_model_key() -> String {
    "default".to_string()
}

pub fn default_max_steps() -> usize {
    20
}

pub fn default_keep_recent_turns() -> usize {
    3
}

pub fn default_max_context_chars() -> usize {
    120_000
}

#[derive(Debug, Clone, Deserialize)]
pub struct AppConfig {
    #[serde(default = "default_model_key")]
    pub default_model: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default = "default_keep_recent_turns")]
    pub keep_recent_turns: usize,
    #[serde(default)]
    pub shell_allow_prefixes: Option<Vec<String>>,
    #[serde(default)]
    pub models: BTreeMap<String, ModelProfileConfig>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            default_model: default_model_key(),
            system_prompt: None,
            max_steps: default_max_steps(),
            keep_recent_turns: default_keep_recent_turns(),
            shell_allow_prefixes: None,
            models: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelProfileConfig {
    pub base_url: String,
    pub api_key_env: String,
    pub model: String,
    /// `None` (the default) means the request omits `reasoning_effort` entirely.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub extra_body: Map<String, Value>,
    #[serde(default = "default_max_context_chars")]
    pub max_context_chars: usize,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse config toml: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("no model profile named `{0}` in config (available: [{1}])")]
    UnknownModel(String, String),
    #[error("config file already exists, refusing to overwrite: {0}")]
    AlreadyExists(PathBuf),
    #[error(
        "no config file found and environment fallback unavailable: {0}; run `shervis --init-config` to create a template"
    )]
    NoConfig(String),
}

/// Default config path: `<config_dir>/config.toml` under the platform's standard directory.
pub fn default_config_path() -> Option<PathBuf> {
    ProjectDirs::from(APP_QUALIFIER, APP_ORGANIZATION, APP_NAME)
        .map(|dirs| dirs.config_dir().join("config.toml"))
}

/// Default directory for auto-named session files.
pub fn default_sessions_dir() -> Option<PathBuf> {
    ProjectDirs::from(APP_QUALIFIER, APP_ORGANIZATION, APP_NAME)
        .map(|dirs| dirs.data_local_dir().join("sessions"))
}

pub fn load_config(path: &Path) -> Result<AppConfig, ConfigError> {
    let text = std::fs::read_to_string(path)?;
    let config: AppConfig = toml::from_str(&text)?;
    Ok(config)
}

/// Write the commented template to `path`. Never overwrites an existing file.
pub fn init_config(path: &Path) -> Result<(), ConfigError> {
    if path.exists() {
        return Err(ConfigError::AlreadyExists(path.to_path_buf()));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, CONFIG_TEMPLATE)?;
    Ok(())
}

pub const CONFIG_TEMPLATE: &str = r#"# Shervis configuration
# API keys are never stored here: `api_key_env` names the environment variable holding the key.

default_model = "default"
max_steps = 20
keep_recent_turns = 3
# system_prompt = "You are a careful terminal coding agent."
# shell_allow_prefixes = ["git status", "git diff", "git log", "cargo check", "pwd", "ls"]

[models.default]
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
model = "gpt-4.1"
# Optional. Leave commented out to omit the field from requests entirely.
# reasoning_effort = "high"
max_context_chars = 120000

# Optional provider-specific top-level request fields:
# [models.default.extra_body]
# temperature = 0.2
"#;

/// Pick the requested profile (or `default_model`) and convert it to a `ModelProfile`.
pub fn resolve_model_profile(
    config: &AppConfig,
    requested: Option<&str>,
) -> Result<ModelProfile, ConfigError> {
    let name = requested.unwrap_or(config.default_model.as_str());
    let Some(profile) = config.models.get(name) else {
        let available = config.models.keys().cloned().collect::<Vec<_>>().join(", ");
        return Err(ConfigError::UnknownModel(name.to_string(), available));
    };
    Ok(ModelProfile {
        name: name.to_string(),
        base_url: profile.base_url.clone(),
        api_key_env: profile.api_key_env.clone(),
        model: profile.model.clone(),
        reasoning_effort: profile.reasoning_effort.clone(),
        extra_body: profile.extra_body.clone(),
        max_context_chars: profile.max_context_chars,
    })
}

/// Build a `ModelProfile` from `SHERVIS_*` environment variables (no config file needed).
pub fn profile_from_env() -> Result<ModelProfile, ConfigError> {
    profile_from_vars(|key| std::env::var(key).ok().filter(|v| !v.is_empty()))
}

/// Testable core of `profile_from_env`: `get` returns `Some(value)` for set, non-empty variables.
pub fn profile_from_vars<F>(get: F) -> Result<ModelProfile, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(model) = get("SHERVIS_MODEL") else {
        return Err(ConfigError::NoConfig(
            "SHERVIS_MODEL is not set".to_string(),
        ));
    };
    let base_url =
        get("SHERVIS_BASE_URL").unwrap_or_else(|| "https://api.openai.com/v1".to_string());
    let api_key_env = get("SHERVIS_API_KEY_ENV").unwrap_or_else(|| "OPENAI_API_KEY".to_string());
    if get(&api_key_env).is_none() {
        return Err(ConfigError::NoConfig(format!(
            "environment variable `{api_key_env}` (the API key) is not set"
        )));
    }
    let reasoning_effort = get("SHERVIS_REASONING_EFFORT");
    let max_context_chars = get("SHERVIS_MAX_CONTEXT_CHARS")
        .and_then(|raw| raw.parse::<usize>().ok())
        .unwrap_or_else(default_max_context_chars);

    Ok(ModelProfile {
        name: "env".to_string(),
        base_url,
        api_key_env,
        model,
        reasoning_effort,
        extra_body: Map::new(),
        max_context_chars,
    })
}

/// System prompt text: configured prompt or a built-in one, always annotated with the
/// workspace root and the current OS.
pub fn system_prompt_text(config: &AppConfig, workspace_root: &Path) -> String {
    let base = config
        .system_prompt
        .clone()
        .unwrap_or_else(|| {
            "You are Shervis, a careful terminal coding agent. Use the provided tools to inspect and edit files inside the workspace, and keep tool use concise and precise.".to_string()
        });
    format!(
        "{base}\n\nWorkspace root: {}\nPlatform: {}",
        workspace_root.display(),
        std::env::consts::OS
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_config_parse_omits_reasoning_effort_and_preserves_extra_body() {
        let raw = r#"
default_model = "custom"
max_steps = 7
keep_recent_turns = 2
shell_allow_prefixes = ["git status", "pwd"]

[models.custom]
base_url = "https://example.test/v1"
api_key_env = "CUSTOM_KEY"
model = "custom-model"
max_context_chars = 50000

[models.custom.extra_body]
temperature = 0.2
nested = { top_p = 0.9, flags = [1, 2] }
"#;
        let config: AppConfig = toml::from_str(raw).unwrap();
        assert_eq!(config.default_model, "custom");
        assert_eq!(config.max_steps, 7);
        assert_eq!(config.keep_recent_turns, 2);
        assert_eq!(
            config.shell_allow_prefixes.as_deref(),
            Some(&["git status".to_string(), "pwd".to_string()][..])
        );

        let profile = resolve_model_profile(&config, None).unwrap();
        assert_eq!(profile.name, "custom");
        assert_eq!(profile.model, "custom-model");
        assert_eq!(profile.reasoning_effort, None);
        assert_eq!(profile.max_context_chars, 50_000);
        assert_eq!(profile.extra_body.get("temperature"), Some(&json!(0.2)));
        assert_eq!(
            profile
                .extra_body
                .get("nested")
                .and_then(|v| v.get("top_p")),
            Some(&json!(0.9))
        );

        // an explicit effort is carried through verbatim; absence is never defaulted
        let with_effort = raw.replace(
            "model = \"custom-model\"",
            "model = \"custom-model\"\nreasoning_effort = \"high\"",
        );
        let config: AppConfig = toml::from_str(&with_effort).unwrap();
        assert_eq!(
            resolve_model_profile(&config, Some("custom"))
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("high")
        );

        // unknown profile names list what is available
        assert!(matches!(
            resolve_model_profile(&config, Some("missing")),
            Err(ConfigError::UnknownModel(_, _))
        ));
    }

    #[test]
    fn test_init_config_creates_template_and_refuses_overwrite() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("nested/config.toml");

        init_config(&path).unwrap();
        assert!(path.exists());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("reasoning_effort"));
        assert!(!text.contains("\"minimal\""));
        // the template itself must be valid for our parser
        let parsed = load_config(&path).unwrap();
        assert_eq!(parsed.max_steps, 20);
        assert_eq!(parsed.keep_recent_turns, 3);
        let profile = resolve_model_profile(&parsed, None).unwrap();
        assert_eq!(profile.reasoning_effort, None);

        let before = std::fs::read_to_string(&path).unwrap();
        let err = init_config(&path).unwrap_err();
        assert!(matches!(err, ConfigError::AlreadyExists(_)));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    }

    #[test]
    fn test_profile_from_vars_env_fallback() {
        let no_model = |_: &str| None::<String>;
        assert!(matches!(
            profile_from_vars(no_model),
            Err(ConfigError::NoConfig(_))
        ));

        let vars = |key: &str| match key {
            "SHERVIS_MODEL" => Some("gpt-test".to_string()),
            "MY_API_KEY" => Some("sk-x".to_string()),
            "SHERVIS_API_KEY_ENV" => Some("MY_API_KEY".to_string()),
            "SHERVIS_REASONING_EFFORT" => Some("low".to_string()),
            _ => None,
        };
        let profile = profile_from_vars(vars).unwrap();
        assert_eq!(profile.model, "gpt-test");
        assert_eq!(profile.base_url, "https://api.openai.com/v1");
        assert_eq!(profile.api_key_env, "MY_API_KEY");
        assert_eq!(profile.reasoning_effort.as_deref(), Some("low"));

        // missing api key variable is reported, not silently accepted
        let missing_key = |key: &str| match key {
            "SHERVIS_MODEL" => Some("gpt-test".to_string()),
            _ => None,
        };
        assert!(matches!(
            profile_from_vars(missing_key),
            Err(ConfigError::NoConfig(_))
        ));
    }

    #[test]
    fn test_system_prompt_includes_workspace_and_os() {
        let config = AppConfig::default();
        let text = system_prompt_text(&config, Path::new("/tmp/ws"));
        assert!(text.contains("/tmp/ws"));
        assert!(text.contains(std::env::consts::OS));
    }
}
