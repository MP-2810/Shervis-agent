//! LLM provider abstraction. v1 ships a single OpenAI-compatible implementation;
//! other native protocols slot in behind the same trait later.

pub mod openai_compat;

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use serde_json::Value;
use thiserror::Error;

use crate::schema::{Message, ModelProfile};

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("http request failed: {0}")]
    Http(String),
    #[error("invalid SSE payload: {0}")]
    Parse(String),
    #[error("stream ended without finish_reason, incomplete turn was not committed")]
    IncompleteStream,
    #[error("serialization failed: {0}")]
    Serialize(String),
    #[error("invalid utf-8 in stream: {0}")]
    Utf8(String),
}

/// Incremental events surfaced while a response streams in.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name_delta: Option<String>,
        arguments_delta: Option<String>,
    },
    Finished {
        finish_reason: Option<String>,
    },
    /// Emitted once by the provider when the byte stream ends and the accumulator
    /// commits a complete assistant message. Absent if the stream was cut short.
    MessageComplete(Box<Message>),
}

pub type EventStream =
    Pin<Box<dyn Stream<Item = Result<StreamEvent, ProviderError>> + Send + 'static>>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn stream_chat(
        &self,
        profile: &ModelProfile,
        messages: &[Message],
        tools: &[Value],
    ) -> Result<EventStream, ProviderError>;
}
