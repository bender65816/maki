use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::TryStreamExt;
use maki_storage::blocking;
use maki_storage::id::{MakiId, SessionRef};
use reqwest::{Client, Request, RequestBuilder};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tracing::warn;

use maki_config::providers::Protocol;

use crate::model::{Model, ModelFamily, ModelInfo};
use crate::provider::{BoxFuture, Provider};
use crate::providers::Timeouts;
use crate::providers::aperture::GEMINI_PATH_PREFIX;
use crate::providers::openai_compat::assistant_response;
use crate::spec::{
    ApertureRoute, AuthDoc, Build, CatalogDoc, GeneratedDocs, LoginConfig, Native, ProviderSpec,
};
use crate::types::{
    google_effort_dialect, ignores_google_sampling, is_gemini_4_or_newer,
    uses_google_thinking_level,
};
use crate::{
    AgentError, ContentBlock, Message, ProviderEvent, RequestOptions, Role, StopReason,
    StreamResponse, ThinkingConfig, TokenUsage,
};

use super::{KeyHeader, KeyPool, KeyRotation, ResolvedAuth, SseBody, http_client, ok_sse, ok_text};

pub(crate) const SLUG: &str = "google";
const DISPLAY_NAME: &str = "Google";
const BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const ENV_VAR: &str = "GEMINI_API_KEY";
const DEFAULT_MODEL: &str = "google/gemini-4-neon";
const LOGIN_URL: &str = "https://aistudio.google.com/apikey";
const FEATURES: &str = "Native Gemini API with thinking support";
pub(crate) const API_KEY_HEADER: &str = "x-goog-api-key";
const FLASH_MAX_THINKING: u32 = 24_576;
const PRO_MAX_THINKING: u32 = 32_768;
const FALLBACK_MAX_OUTPUT: u32 = 65_536;
const FALLBACK_CONTEXT_WINDOW: u32 = 1_048_576;
const PROMPT_CACHE_TTL: Duration = Duration::from_secs(5 * 60);
/// Google's server holds Gemini 4 streams open for up to 20 minutes during deep
/// reasoning; shorter read/stream deadlines disconnect Carbon mid-thought.
const GEMINI_4_MIN_STREAM_TIMEOUT: Duration = Duration::from_secs(20 * 60);
const MAX_CONTINUATION_HOPS: usize = 16;
const CONTINUATION_FINISH_REASON: &str = "CONTINUATION";
const PROTO_CONTINUATION_FINISH_REASON: &str = "FINISH_REASON_CONTINUATION";
const INTERNAL_SERVER_ERROR_STATUS: u16 = 500;
const SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";
const SERVER_CALL_ID_PREFIX: &str = "gcall_";
const VIEW_IMAGE_TOOL: &str = "view_image";

/// The generic per-model max, capped by Google's documented `thinkingBudget`
/// hard limits per family.
fn max_thinking(model: &Model) -> u32 {
    let cap = if model.id.contains("flash") {
        FLASH_MAX_THINKING
    } else {
        PRO_MAX_THINKING
    };
    model.max_thinking_budget().map_or(cap, |m| m.min(cap))
}

fn sends_thinking(model: &Model, choice: ThinkingConfig) -> ThinkingConfig {
    google_effort_dialect(&model.id).map_or(choice, |dialect| dialect.sends(choice))
}

pub(crate) const SPEC: ProviderSpec = ProviderSpec {
    slug: SLUG,
    display_name: DISPLAY_NAME,
    api_key_env: ENV_VAR,
    family: ModelFamily::Gemini,
    supports_thinking: true,
    supports_deferred_tools: false,
    sends_thinking,
    thinking_fields_fallback: |_| None,
    accepts_arbitrary_models: true,
    catalog_is_authoritative: false,
    fallback_max_output: Some(FALLBACK_MAX_OUTPUT),
    fallback_context_window: FALLBACK_CONTEXT_WINDOW,
    models_toml: include_str!("../../models/google.toml"),
    pricing_schedule: None,
    build: Build::Native(Native {
        new: create,
        with_auth: create_with_auth,
    }),
    aperture: Some(ApertureRoute {
        path_prefix: GEMINI_PATH_PREFIX,
    }),
    login: Some(LoginConfig {
        protocol: Protocol::Google,
        default_base_url: BASE_URL,
        default_model: DEFAULT_MODEL,
        plans: None,
        login_url: Some(LOGIN_URL),
        needs_url: false,
    }),
    docs: GeneratedDocs {
        api_urls: &[BASE_URL],
        features: Some(FEATURES),
        auth: AuthDoc::EnvVar,
        catalog: CatalogDoc::Table,
        trailing_notes: &[],
    },
};

fn create(timeouts: Timeouts) -> Result<Box<dyn Provider>, AgentError> {
    Ok(Box::new(Google::new(timeouts)?))
}

/// Google drops the system prefix and always has. Script providers and Aperture
/// routing do hand one over, so honouring it now would change what they send.
fn create_with_auth(
    auth: Arc<Mutex<ResolvedAuth>>,
    timeouts: Timeouts,
    _system_prefix: Option<String>,
) -> Box<dyn Provider> {
    Box::new(Google::with_auth(auth, timeouts))
}

inventory::submit!(SPEC.config_row());

fn resolve_google_base_url() -> Option<String> {
    let config = maki_config::providers::ProvidersConfig::load();
    maki_config::providers::resolve_base_url(SLUG, config.get(SLUG))
}

pub(crate) fn resolve_auth_from_key(
    slug: &str,
    key: &str,
    base_url: Option<String>,
) -> Result<ResolvedAuth, AgentError> {
    Ok(
        ResolvedAuth::new(slug, vec![(API_KEY_HEADER.into(), key.to_string())])?
            .with_base_url(base_url),
    )
}

fn gemini4_timeouts(timeouts: Timeouts) -> Timeouts {
    Timeouts {
        low_speed: timeouts.low_speed.max(GEMINI_4_MIN_STREAM_TIMEOUT),
        stream: timeouts.stream.max(GEMINI_4_MIN_STREAM_TIMEOUT),
        ..timeouts
    }
}

pub struct Google {
    client: Client,
    gemini4_client: Client,
    auth: Arc<Mutex<ResolvedAuth>>,
    key_pool: Option<KeyPool>,
    slug: Cow<'static, str>,
    api_key_env: Cow<'static, str>,
    stream_timeout: Duration,
    /// Env / `providers.toml` / inventory default, resolved once at construction.
    resolved_base_url: Option<String>,
    /// Where a codec caller sends requests when its auth carries no origin.
    /// Kept out of the auth cell, because an origin there outranks the user's.
    fallback_base_url: Option<String>,
}

impl Google {
    pub fn new(timeouts: super::Timeouts) -> Result<Self, AgentError> {
        let pool = KeyPool::resolve(SLUG, ENV_VAR)?;
        let resolved_base_url = resolve_google_base_url();
        let resolved = resolve_auth_from_key(SLUG, pool.current(), resolved_base_url.clone())?;
        Ok(Self {
            client: http_client(timeouts),
            gemini4_client: http_client(gemini4_timeouts(timeouts)),
            auth: Arc::new(Mutex::new(resolved)),
            key_pool: Some(pool),
            slug: Cow::Borrowed(SLUG),
            api_key_env: Cow::Borrowed(ENV_VAR),
            stream_timeout: timeouts.stream,
            resolved_base_url,
            fallback_base_url: None,
        })
    }

    pub(crate) fn with_auth(
        auth: Arc<Mutex<super::ResolvedAuth>>,
        timeouts: super::Timeouts,
    ) -> Self {
        let resolved_base_url = auth.lock().unwrap().base_url.clone();
        Self {
            client: http_client(timeouts),
            gemini4_client: http_client(gemini4_timeouts(timeouts)),
            auth,
            key_pool: None,
            slug: Cow::Borrowed(SLUG),
            api_key_env: Cow::Borrowed(ENV_VAR),
            stream_timeout: timeouts.stream,
            resolved_base_url,
            fallback_base_url: None,
        }
    }

    pub(crate) fn with_fallback_base_url(mut self, base_url: Option<String>) -> Self {
        self.fallback_base_url = base_url;
        self
    }

    pub(crate) fn with_key_pool(
        mut self,
        slug: impl Into<Cow<'static, str>>,
        api_key_env: impl Into<Cow<'static, str>>,
        pool: KeyPool,
    ) -> Self {
        self.slug = slug.into();
        self.api_key_env = api_key_env.into();
        self.key_pool = Some(pool);
        self
    }

    fn base_url(&self) -> String {
        let auth = self.auth.lock().unwrap();
        auth.base_url
            .as_deref()
            .or(self.fallback_base_url.as_deref())
            .unwrap_or(BASE_URL)
            .to_string()
    }

    fn finish(&self, builder: RequestBuilder) -> Result<Request, AgentError> {
        self.auth.lock().unwrap().finish(builder)
    }

    fn stream_url(&self, model_id: &str) -> String {
        let base = self.base_url();
        let encoded = super::urlenc(model_id);
        format!("{base}/models/{encoded}:streamGenerateContent?alt=sse")
    }

    fn models_url(&self) -> String {
        let base = self.base_url();
        format!("{base}/models?pageSize=1000")
    }

    fn stream_client_and_timeout(&self, model: &Model) -> (&Client, Duration) {
        if is_gemini_4_or_newer(&model.id) {
            (
                &self.gemini4_client,
                self.stream_timeout.max(GEMINI_4_MIN_STREAM_TIMEOUT),
            )
        } else {
            (&self.client, self.stream_timeout)
        }
    }

    fn build_body(
        &self,
        model: &Model,
        messages: &[Message],
        system: &str,
        tools: &Value,
        thinking: ThinkingConfig,
        top_p: Option<f64>,
    ) -> Value {
        let mut body = json!({
            "contents": convert_messages(messages, model),
        });

        if !system.is_empty() {
            body["systemInstruction"] = json!({"parts": [{"text": system}]});
        }

        thinking.apply_google_thinking(&mut body, model, max_thinking(model));

        if let Some(max_output) = model.output_tokens() {
            body["generationConfig"]["maxOutputTokens"] = json!(max_output);
        }
        // Gemini 3.5 Flash-Lite, Gemini 3.6+, Gemini 4, and Helium dropped sampling params.
        if let Some(top_p) = top_p
            && !ignores_google_sampling(&model.id)
        {
            body["generationConfig"]["topP"] = json!(top_p);
        }

        let tool_decls = convert_tools(tools);
        if !tool_defs_empty(&tool_decls) {
            body["tools"] = json!([{"functionDeclarations": tool_decls}]);
        }

        body
    }

    async fn do_stream(
        &self,
        model: &Model,
        messages: &[Message],
        system: &str,
        tools: &Value,
        event_tx: &UnboundedSender<ProviderEvent>,
        thinking: ThinkingConfig,
    ) -> Result<StreamResponse, AgentError> {
        let top_p = self.auth.lock().unwrap().top_p;
        let mut body = self.build_body(model, messages, system, tools, thinking, top_p);
        let url = self.stream_url(&model.id);
        let (client, stream_timeout) = self.stream_client_and_timeout(model);

        let mut content_blocks: Vec<ContentBlock> = Vec::new();
        let mut total_usage = TokenUsage::default();
        let mut first_hop_prompt_tokens: Option<u64> = None;
        let mut stop_reason: Option<StopReason> = None;
        let mut hops_completed = 0usize;

        for hop in 0..MAX_CONTINUATION_HOPS {
            let json_body = serde_json::to_vec(&body)?;
            let request = self.finish(
                client
                    .post(&url)
                    .header("content-type", "application/json")
                    .body(json_body),
            )?;

            let outcome = ok_sse(client, request, stream_timeout, |sse| {
                parse_sse_hop(sse, event_tx, &mut content_blocks)
            })
            .await?;

            hops_completed = hop + 1;
            total_usage.input = total_usage.input.saturating_add(outcome.usage.input);
            total_usage.cache_read = total_usage
                .cache_read
                .saturating_add(outcome.usage.cache_read);
            total_usage.output = total_usage.output.saturating_add(outcome.usage.output);
            if first_hop_prompt_tokens.is_none() && outcome.prompt_tokens > 0 {
                first_hop_prompt_tokens = Some(outcome.prompt_tokens);
            }

            if outcome.is_continuation
                && let Some(token) = outcome.continuation_token.filter(|t| !t.is_empty())
            {
                if hop + 1 == MAX_CONTINUATION_HOPS {
                    stop_reason = Some(StopReason::MaxTokens);
                    break;
                }
                body["continuationToken"] = json!(token);
                continue;
            }

            stop_reason = outcome.stop_reason.or(stop_reason);
            break;
        }

        let mut response = assistant_response(content_blocks, total_usage, stop_reason);
        if hops_completed > 1 {
            response.context_input_tokens = first_hop_prompt_tokens;
        }
        Ok(response)
    }
}

impl Provider for Google {
    fn stream_message<'a>(
        &'a self,
        model: &'a Model,
        messages: &'a [Message],
        system: &'a str,
        tools: &'a Value,
        event_tx: &'a UnboundedSender<ProviderEvent>,
        opts: RequestOptions,
        _session_id: Option<&'a SessionRef>,
    ) -> BoxFuture<'a, Result<StreamResponse, AgentError>> {
        Box::pin(self.do_stream(model, messages, system, tools, event_tx, opts.thinking))
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>, AgentError>> {
        let url = self.models_url();
        let request = self.finish(self.client.get(&url));
        let client = self.client.clone();
        Box::pin(async move {
            let body_text = ok_text(&client, request?).await?;
            let models_response: ModelsListResponse = serde_json::from_str(&body_text)?;
            let mut infos: Vec<ModelInfo> = models_response
                .models
                .into_iter()
                .filter(|m| {
                    m.supported_generation_methods
                        .iter()
                        .any(|m| m == "generateContent")
                })
                .map(ApiModelInfo::into_model_info)
                .collect();
            infos.sort_by(|a, b| a.id.cmp(&b.id));
            Ok(infos)
        })
    }

    fn reload_auth(&self) -> BoxFuture<'_, Result<(), AgentError>> {
        Box::pin(async {
            // Credentials handed in through `with_auth` without a key pool
            // belong to the caller, and our vendor key must never follow them
            // to a third-party origin.
            if self.key_pool.is_none() {
                return Ok(());
            }
            let slug = self.slug.clone();
            let env = self.api_key_env.clone();
            let pool = blocking(move || KeyPool::resolve(&slug, &env)).await?;
            *self.auth.lock().unwrap() =
                resolve_auth_from_key(&self.slug, pool.current(), self.resolved_base_url.clone())?;
            Ok(())
        })
    }

    fn keys(&self) -> Option<KeyRotation<'_>> {
        KeyRotation::over(&self.key_pool, &self.auth, KeyHeader::Raw(API_KEY_HEADER))
    }

    fn prompt_cache_ttl(&self) -> Option<Duration> {
        Some(PROMPT_CACHE_TTL)
    }
}

fn server_call_id(id: &str) -> Option<&str> {
    id.strip_prefix(SERVER_CALL_ID_PREFIX)
        .filter(|raw| !raw.is_empty())
}

fn convert_messages(messages: &[Message], model: &Model) -> Vec<Value> {
    let level_model = uses_google_thinking_level(&model.id);
    let tool_names: HashMap<&str, &str> = messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|b| match b {
            ContentBlock::ToolUse { id, name, .. } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();

    let mut out: Vec<Value> = Vec::new();

    for msg in messages {
        let role = match msg.role {
            Role::User => "user",
            Role::Assistant => "model",
        };

        let mut parts: Vec<Value> = Vec::new();
        let has_tool_results = msg
            .content
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolResult { .. }));
        let mut image_parts: Vec<Value> = Vec::new();

        // Gemini 3+ enforces `thoughtSignature` on the first `functionCall` of
        // a step. When history was unbound (frame rebuild) or transferred from
        // another model, Google documents `skip_thought_signature_validator`
        // on the first call part only.
        let needs_fallback_sig = level_model
            && msg.role == Role::Assistant
            && msg.has_tool_calls()
            && !msg.content.iter().any(|b| {
                matches!(
                    b,
                    ContentBlock::ToolUse {
                        thought_signature: Some(_),
                        ..
                    }
                )
            });
        let mut fallback_sig_applied = false;

        for block in &msg.content {
            match block {
                ContentBlock::Text {
                    text,
                    thought_signature,
                } => {
                    if text.is_empty() && thought_signature.is_none() {
                        continue;
                    }
                    let mut part = json!({"text": text});
                    if let Some(sig) = thought_signature {
                        part["thoughtSignature"] = json!(sig);
                    }
                    parts.push(part);
                }
                ContentBlock::Thinking {
                    thinking,
                    signature,
                    ..
                } => {
                    if level_model && signature.is_none() {
                        continue;
                    }
                    let mut part = json!({"text": thinking, "thought": true});
                    if let Some(sig) = signature {
                        part["thoughtSignature"] = json!(sig);
                    }
                    parts.push(part);
                }
                ContentBlock::RedactedThinking { .. } | ContentBlock::Unknown(_) => {}
                ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    thought_signature,
                    ..
                } => {
                    let mut fc = json!({
                        "name": name,
                        "args": input,
                    });
                    if level_model && let Some(raw_id) = server_call_id(id) {
                        fc["id"] = json!(raw_id);
                    }
                    let mut part = json!({"functionCall": fc});
                    if let Some(sig) = thought_signature {
                        part["thoughtSignature"] = json!(sig);
                    } else if needs_fallback_sig && !fallback_sig_applied {
                        part["thoughtSignature"] = json!(SKIP_THOUGHT_SIGNATURE_VALIDATOR);
                        fallback_sig_applied = true;
                    }
                    parts.push(part);
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    ..
                } => {
                    let parsed = serde_json::from_str::<Value>(content);
                    let mut response_val = match parsed {
                        Ok(Value::Object(map)) => Value::Object(map),
                        Ok(other) => json!({"result": other}),
                        Err(_) => json!({"result": content}),
                    };
                    if *is_error {
                        response_val = json!({"error": response_val});
                    }
                    let name = tool_names
                        .get(tool_use_id.as_str())
                        .copied()
                        .unwrap_or("unknown");
                    let mut fr = json!({
                        "name": name,
                        "response": response_val,
                    });
                    if level_model && let Some(raw_id) = server_call_id(tool_use_id) {
                        fr["id"] = json!(raw_id);
                    }
                    parts.push(json!({"functionResponse": fr}));
                }
                ContentBlock::Image { source } => {
                    let part = json!({
                        "inlineData": {
                            "mimeType": source.media_type.mime(),
                            "data": source.data,
                        }
                    });
                    if has_tool_results {
                        image_parts.push(part);
                    } else {
                        parts.push(part);
                    }
                }
            }
        }

        if level_model && has_tool_results && !image_parts.is_empty() {
            attach_multimodal_tool_images(&mut parts, &mut image_parts);
        }

        if !parts.is_empty() {
            out.push(json!({"role": role, "parts": parts}));
        }
        if !image_parts.is_empty() {
            out.push(json!({"role": "user", "parts": image_parts}));
        }
    }

    out
}

/// Gemini 3+ accepts multimodal `functionResponse.parts` directly, avoiding
/// back-to-back `"user"` turns. Parallel `view_image` calls receive their
/// images 1-to-1; any other shape attaches to the trailing `functionResponse`.
fn attach_multimodal_tool_images(parts: &mut [Value], image_parts: &mut Vec<Value>) {
    let view_indices: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            (p["functionResponse"]["name"].as_str() == Some(VIEW_IMAGE_TOOL)).then_some(i)
        })
        .collect();

    if view_indices.len() == image_parts.len() {
        for (idx, img) in view_indices.into_iter().zip(image_parts.drain(..)) {
            parts[idx]["functionResponse"]["parts"] = json!([img]);
        }
        return;
    }

    if let Some(target) = parts
        .iter_mut()
        .rev()
        .find(|p| p.get("functionResponse").is_some())
    {
        target["functionResponse"]["parts"] = Value::Array(std::mem::take(image_parts));
    }
}

fn convert_tools(tools: &Value) -> Vec<Value> {
    let Some(arr) = tools.as_array() else {
        return Vec::new();
    };

    arr.iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?;
            let description = t.get("description")?.as_str().unwrap_or("");
            let mut decl = json!({
                "name": name,
                "description": description,
            });
            if let Some(parameters) = tool_parameters(t) {
                decl["parametersJsonSchema"] = parameters;
            }
            Some(decl)
        })
        .collect()
}

/// The schema goes out as `parametersJsonSchema`, which takes JSON Schema as
/// is. The older `parameters` field knows only Gemini's OpenAPI subset and 400s
/// on every other key (`additionalProperties`, `$schema`, MCP's `x-mcp-header`),
/// so MCP servers kept tripping it one key at a time.
///
/// Gemini turns down an object schema that lists no properties, while MiniMax
/// turns down a bare `{}`, so no single payload pleases both. A tool that takes
/// no arguments simply travels here without a schema.
fn tool_parameters(tool: &Value) -> Option<Value> {
    let schema = tool.get("input_schema")?;
    let has_properties = schema
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| !props.is_empty());
    has_properties.then(|| schema.clone())
}

fn tool_defs_empty(tool_decls: &[Value]) -> bool {
    tool_decls.is_empty()
}

// --- SSE response types ---

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SseCandidate {
    content: Option<SseContent>,
    finish_reason: Option<String>,
    #[serde(default)]
    continuation_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SseContent {
    parts: Option<Vec<SsePart>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SsePart {
    text: Option<String>,
    thought: Option<bool>,
    thought_signature: Option<String>,
    function_call: Option<SseFunctionCall>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SseFunctionCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    args: Option<Value>,
    #[serde(default)]
    thought_signature: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SseUsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    #[serde(default)]
    thoughts_token_count: u64,
    #[serde(default)]
    cached_content_token_count: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SseResponse {
    candidates: Option<Vec<SseCandidate>>,
    usage_metadata: Option<SseUsageMetadata>,
    #[serde(default)]
    error: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelsListResponse {
    models: Vec<ApiModelInfo>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiModelInfo {
    name: String,
    #[serde(default)]
    supported_generation_methods: Vec<String>,
    #[serde(default)]
    input_token_limit: Option<u32>,
    #[serde(default)]
    output_token_limit: Option<u32>,
    #[serde(default)]
    thinking: Option<bool>,
}

impl ApiModelInfo {
    fn into_model_info(self) -> ModelInfo {
        let id = self
            .name
            .strip_prefix("models/")
            .map(String::from)
            .unwrap_or(self.name);
        let context_window = self.input_token_limit.filter(|&n| n > 0);
        let max_output_tokens = self.output_token_limit.filter(|&n| n > 0).map(|out| {
            if is_gemini_4_or_newer(&id) {
                out.max(context_window.unwrap_or(FALLBACK_CONTEXT_WINDOW))
            } else {
                out
            }
        });
        ModelInfo {
            id,
            context_window,
            max_output_tokens,
            supports_thinking: self.thinking,
            ..ModelInfo::default()
        }
    }
}

/// Append `text` to the last block when it is an unsigned `Text` (or attach a
/// trailing empty-text `thoughtSignature` onto it), else push a new `Text`
/// block so distinct signed parts are never merged across a signature boundary.
fn push_or_extend_text(blocks: &mut Vec<ContentBlock>, text: String, signature: Option<String>) {
    if let Some(ContentBlock::Text {
        text: prev,
        thought_signature: prev_sig,
    }) = blocks.last_mut()
        && (prev_sig.is_none() || (text.is_empty() && signature.is_some()))
    {
        prev.push_str(&text);
        if signature.is_some() {
            *prev_sig = signature;
        }
    } else {
        blocks.push(ContentBlock::Text {
            text,
            thought_signature: signature,
        });
    }
}

/// Same as `push_or_extend_text` for thinking parts. The `thoughtSignature`
/// arrives on the final thinking delta, so a later signature overwrites an
/// earlier one; a `Some` on an earlier delta is preserved if the last is None.
fn push_or_extend_thinking(
    blocks: &mut Vec<ContentBlock>,
    text: String,
    signature: Option<String>,
) {
    if let Some(ContentBlock::Thinking {
        thinking: prev,
        signature: prev_sig,
        ..
    }) = blocks.last_mut()
    {
        prev.push_str(&text);
        if signature.is_some() {
            *prev_sig = signature;
        }
    } else {
        blocks.push(ContentBlock::Thinking {
            thinking: text,
            signature,
            reasoning_id: None,
            progress_update: false,
        });
    }
}

struct HopOutcome {
    usage: TokenUsage,
    prompt_tokens: u64,
    stop_reason: Option<StopReason>,
    is_continuation: bool,
    continuation_token: Option<String>,
}

async fn parse_sse_hop(
    mut events: SseBody,
    event_tx: &UnboundedSender<ProviderEvent>,
    content_blocks: &mut Vec<ContentBlock>,
) -> Result<HopOutcome, AgentError> {
    let mut usage = TokenUsage::default();
    let mut prompt_tokens = 0u64;
    let mut stop_reason: Option<StopReason> = None;
    let mut is_continuation = false;
    let mut continuation_token: Option<String> = None;

    while let Some(event) = events.try_next().await? {
        let Some(data) = event.data else {
            continue;
        };

        let chunk: SseResponse = match serde_json::from_str(&data) {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, "failed to parse Gemini SSE chunk");
                continue;
            }
        };

        if let Some(err) = chunk.error {
            let status = err
                .get("code")
                .and_then(Value::as_u64)
                .and_then(|c| u16::try_from(c).ok())
                .unwrap_or(INTERNAL_SERVER_ERROR_STATUS);
            return Err(AgentError::from_parts(status, |_| None, data));
        }

        if let Some(meta) = chunk.usage_metadata {
            if let Some(cached) = meta.cached_content_token_count {
                usage.cache_read = cached;
            }
            prompt_tokens = meta.prompt_token_count;
            // Google's prompt count includes cache hits; TokenUsage keeps them separate.
            usage.input = meta.prompt_token_count.saturating_sub(usage.cache_read);
            usage.output = meta
                .candidates_token_count
                .saturating_add(meta.thoughts_token_count);
        }

        let Some(candidates) = chunk.candidates else {
            continue;
        };

        for candidate in candidates {
            if let Some(token) = candidate.continuation_token.filter(|t| !t.is_empty()) {
                continuation_token = Some(token);
            }
            if let Some(reason) = candidate.finish_reason {
                if matches!(
                    reason.as_str(),
                    CONTINUATION_FINISH_REASON | PROTO_CONTINUATION_FINISH_REASON
                ) {
                    is_continuation = true;
                } else {
                    stop_reason = Some(StopReason::from_google(&reason)).or(stop_reason);
                }
            }

            let Some(content) = candidate.content else {
                continue;
            };
            let Some(parts) = content.parts else {
                continue;
            };

            for part in parts {
                if let Some(func_call) = part.function_call {
                    let id = match func_call.id.filter(|id| !id.is_empty()) {
                        Some(raw_id) => format!("{SERVER_CALL_ID_PREFIX}{raw_id}"),
                        None => format!("call_{}_{}", func_call.name, MakiId::generate()),
                    };
                    let input = func_call.args.unwrap_or_default();
                    let thought_signature = func_call.thought_signature.or(part.thought_signature);
                    event_tx.send(ProviderEvent::ToolUseStart {
                        id: id.clone(),
                        name: func_call.name.clone(),
                    })?;
                    content_blocks.push(ContentBlock::ToolUse {
                        id,
                        name: func_call.name,
                        input,
                        thought_signature,
                        input_error: None,
                    });
                    stop_reason = Some(StopReason::ToolUse);
                } else if part.thought.unwrap_or(false) {
                    let text = part.text.unwrap_or_default();
                    if !text.is_empty() {
                        event_tx.send(ProviderEvent::ThinkingDelta { text: text.clone() })?;
                    }
                    if !text.is_empty() || part.thought_signature.is_some() {
                        push_or_extend_thinking(content_blocks, text, part.thought_signature);
                    }
                } else if part.text.is_some() || part.thought_signature.is_some() {
                    let text = part.text.unwrap_or_default();
                    if !text.is_empty() {
                        event_tx.send(ProviderEvent::TextDelta { text: text.clone() })?;
                    }
                    if !text.is_empty() || part.thought_signature.is_some() {
                        push_or_extend_text(content_blocks, text, part.thought_signature);
                    }
                }
            }
        }
    }

    Ok(HopOutcome {
        usage,
        prompt_tokens,
        stop_reason,
        is_continuation,
        continuation_token,
    })
}

#[cfg(test)]
async fn parse_sse(
    events: SseBody,
    event_tx: &UnboundedSender<ProviderEvent>,
) -> Result<StreamResponse, AgentError> {
    let mut content_blocks = Vec::new();
    let outcome = parse_sse_hop(events, event_tx, &mut content_blocks).await?;
    Ok(assistant_response(
        content_blocks,
        outcome.usage,
        outcome.stop_reason,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorProjection;
    use crate::model::{FactSources, ModelPricing, ModelTier};
    use crate::providers::wire_fixture::{SYSTEM, tool_load_turn, tools};
    use crate::test_support::{Canned, serve, sse_body};
    use crate::types::Effort;
    use crate::{ImageMediaType, ImageSource};
    use std::sync::Arc;
    use test_case::test_case;
    use tokio::sync::mpsc::unbounded_channel;

    const GEMINI_API_KEY: &str = "test-key";
    const MALFORMED_BASE_URL: &str = "http://[";
    const TOOL_NAME: &str = "word_count";
    const TOOL_DESCRIPTION: &str = "Count words.";
    const PATH_PROP: &str = "path";
    const EMPTY_PROPERTIES_REJECTED: &str =
        "Gemini rejects a function whose parameters is an object with no properties";

    fn test_auth() -> Arc<Mutex<ResolvedAuth>> {
        Arc::new(Mutex::new(ResolvedAuth::for_test(
            None,
            vec![("x-goog-api-key".into(), GEMINI_API_KEY.into())],
        )))
    }

    fn test_timeouts() -> super::super::Timeouts {
        super::super::Timeouts {
            connect: Duration::from_secs(5),
            ..Default::default()
        }
    }

    fn test_model_with_id(id: &str) -> Model {
        Model {
            id: id.into(),
            provider: Arc::<str>::from("google"),
            tier: ModelTier::Medium,
            family: ModelFamily::Gemini,
            supports_vision_override: Some(true),
            supports_fast_override: None,
            supports_tool_examples_override: None,
            thinking_override: None,
            pricing: ModelPricing::default(),
            subsidised_by: None,
            discovered_free: false,
            max_output_tokens: Some(8192),
            turn_output_tokens: None,
            sources: FactSources::default(),
            context_window: 1_048_576,
            thinking_fields: None,
        }
    }

    fn test_model() -> Model {
        test_model_with_id("gemini-2.5-flash")
    }

    #[tokio::test]
    async fn list_models_on_a_malformed_base_url_is_a_config_error() {
        let google = Google::with_auth(test_auth(), test_timeouts())
            .with_fallback_base_url(Some(MALFORMED_BASE_URL.into()));
        let error = google.list_models().await.unwrap_err();
        assert_eq!(error.projection(), ErrorProjection::Config);
    }

    #[test]
    fn models_url_keeps_api_key_out_of_query() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        assert!(!google.models_url().contains(GEMINI_API_KEY));
    }

    #[test_case(json!({"type": "object", "properties": {}}) ; "empty_properties")]
    #[test_case(json!({"type": "object"}) ; "missing_properties")]
    fn convert_tools_omits_empty_parameters(input_schema: Value) {
        let tools = json!([{
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "input_schema": input_schema,
        }]);
        let decls = convert_tools(&tools);
        assert_eq!(decls[0]["name"], json!(TOOL_NAME));
        assert_eq!(
            decls[0].get("parametersJsonSchema"),
            None,
            "{EMPTY_PROPERTIES_REJECTED}"
        );
    }

    #[test]
    fn convert_tools_sends_input_schema_as_json_schema() {
        let input_schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                PATH_PROP: {"type": "string", "x-mcp-header": "Path"},
                "opts": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {"verbose": {"type": "boolean"}}
                }
            },
            "additionalProperties": false,
        });
        let tools = json!([{
            "name": TOOL_NAME,
            "description": TOOL_DESCRIPTION,
            "input_schema": input_schema,
        }]);
        let decls = convert_tools(&tools);
        assert_eq!(
            decls[0],
            json!({
                "name": TOOL_NAME,
                "description": TOOL_DESCRIPTION,
                "parametersJsonSchema": input_schema,
            })
        );
    }

    /// Keys are sorted, see `request_body_wire_format` in `anthropic/shared.rs`.
    #[test]
    fn request_body_wire_format() {
        let body = Google::with_auth(test_auth(), test_timeouts()).build_body(
            &test_model(),
            &tool_load_turn(),
            SYSTEM,
            &tools(),
            ThinkingConfig::Off,
            None,
        );
        insta::with_settings!({sort_maps => true}, {
            insta::assert_json_snapshot!(body);
        });
    }

    #[test]
    fn google_build_body_basic() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        let model = test_model();
        let messages = vec![Message::user("hello".into())];
        let body = google.build_body(
            &model,
            &messages,
            "be helpful",
            &json!([]),
            ThinkingConfig::Off,
            None,
        );

        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be helpful");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 8192);
        assert!(body.get("tools").is_none());
        assert!(body["generationConfig"].get("topP").is_none());
    }

    #[test_case("gemini-2.5-flash", ThinkingConfig::Off, true ; "2_5_without_thinking")]
    #[test_case("gemini-2.5-flash", ThinkingConfig::Adaptive, true ; "2_5_with_thinking")]
    #[test_case("gemini-3.5-flash-lite", ThinkingConfig::Adaptive, false ; "3_5_flash_lite_omits_top_p")]
    #[test_case("gemini-3.6-flash", ThinkingConfig::Adaptive, false ; "3_6_omits_top_p")]
    #[test_case("gemini-4-carbon", ThinkingConfig::Adaptive, false ; "4_carbon_omits_top_p")]
    #[test_case("gemini-4-neon", ThinkingConfig::Effort(Effort::High), false ; "4_neon_omits_top_p")]
    #[test_case("gemini-helium", ThinkingConfig::Adaptive, false ; "helium_omits_top_p")]
    fn google_build_body_top_p(model_id: &str, thinking: ThinkingConfig, sends_top_p: bool) {
        let google = Google::with_auth(test_auth(), test_timeouts());
        let messages = vec![Message::user("hello".into())];
        let body = google.build_body(
            &test_model_with_id(model_id),
            &messages,
            "",
            &json!([]),
            thinking,
            Some(0.8),
        );
        assert_eq!(
            body["generationConfig"].get("topP"),
            sends_top_p.then(|| json!(0.8)).as_ref()
        );
    }

    #[test]
    fn google_build_body_thinking_adaptive() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        let messages = vec![Message::user("think".into())];
        let body = google.build_body(
            &test_model(),
            &messages,
            "",
            &json!([]),
            ThinkingConfig::Adaptive,
            None,
        );

        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );
    }

    #[test]
    fn google_build_body_thinking_budget() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        let messages = vec![Message::user("think hard".into())];
        let body = google.build_body(
            &test_model(),
            &messages,
            "",
            &json!([]),
            ThinkingConfig::Budget(8192),
            None,
        );

        // Clamped to the model's max thinking budget (half of 8192 output tokens).
        assert_eq!(
            body["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": true, "thinkingBudget": 4096})
        );
    }

    #[test_case("STOP", StopReason::EndTurn ; "stop")]
    #[test_case("MAX_TOKENS", StopReason::MaxTokens ; "max_tokens")]
    #[test_case("SAFETY", StopReason::EndTurn ; "safety")]
    #[test_case("RECITATION", StopReason::EndTurn ; "recitation")]
    #[test_case("unknown", StopReason::EndTurn ; "unknown")]
    fn stop_reason_from_google(input: &str, expected: StopReason) {
        assert_eq!(StopReason::from_google(input), expected);
    }

    #[test]
    fn convert_messages_user_and_assistant() {
        let messages = vec![
            Message::user("hello".into()),
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::text("hi there")],
                ..Default::default()
            },
        ];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result.len(), 2);
        assert_eq!(result[0]["role"], "user");
        assert_eq!(result[0]["parts"][0]["text"], "hello");
        assert_eq!(result[1]["role"], "model");
        assert_eq!(result[1]["parts"][0]["text"], "hi there");
    }

    #[test]
    fn convert_messages_thinking_block() {
        let messages = vec![Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Thinking {
                thinking: "hmm".into(),
                signature: Some("sig123".into()),
                reasoning_id: None,
                progress_update: false,
            }],
            ..Default::default()
        }];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result[0]["parts"][0]["text"], "hmm");
        assert_eq!(result[0]["parts"][0]["thought"], true);
        assert_eq!(result[0]["parts"][0]["thoughtSignature"], "sig123");
    }

    #[test]
    fn convert_messages_drops_unsigned_thinking_and_adds_validator_skip_on_gemini_4() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Thinking {
                        thinking: "unbound".into(),
                        signature: None,
                        reasoning_id: None,
                        progress_update: false,
                    },
                    ContentBlock::tool_use("gcall_srv_1", "read", json!({"path": "a.rs"})),
                    ContentBlock::tool_use("call_read_legacy", "read", json!({"path": "b.rs"})),
                ],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::tool_result("gcall_srv_1", "ok1", false),
                    ContentBlock::tool_result("call_read_legacy", "ok2", false),
                ],
                ..Default::default()
            },
        ];
        let carbon = test_model_with_id("gemini-4-carbon");
        let result = convert_messages(&messages, &carbon);
        let model_parts = result[0]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 2);
        assert_eq!(model_parts[0]["functionCall"]["id"], "srv_1");
        assert_eq!(
            model_parts[0]["thoughtSignature"],
            SKIP_THOUGHT_SIGNATURE_VALIDATOR
        );
        assert!(model_parts[1]["functionCall"].get("id").is_none());
        assert!(model_parts[1].get("thoughtSignature").is_none());

        let user_parts = result[1]["parts"].as_array().unwrap();
        assert_eq!(user_parts[0]["functionResponse"]["id"], "srv_1");
        assert!(user_parts[1]["functionResponse"].get("id").is_none());
    }

    #[test]
    fn convert_messages_tool_use_and_result() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use(
                    "call_1",
                    "read_file",
                    json!({"path": "/tmp/a"}),
                )],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::tool_result("call_1", "file contents", false)],
                ..Default::default()
            },
        ];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result[0]["parts"][0]["functionCall"]["name"], "read_file");
        assert_eq!(
            result[1]["parts"][0]["functionResponse"]["name"],
            "read_file"
        );
    }

    #[test_case("not json at all", json!({"result": "not json at all"}) ; "non_json_wraps_string")]
    #[test_case(r#""a json string""#, json!({"result": "a json string"}) ; "json_scalar_wraps")]
    #[test_case("42", json!({"result": 42}) ; "json_number_wraps")]
    #[test_case(r#"{"out": "ok"}"#, json!({"out": "ok"}) ; "json_object_passes_through")]
    fn convert_messages_tool_result_response_is_always_struct(content: &str, expected: Value) {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use("call_1", "read", json!({}))],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::tool_result("call_1", content, false)],
                ..Default::default()
            },
        ];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(
            result[1]["parts"][0]["functionResponse"]["response"],
            expected
        );
    }

    #[test]
    fn convert_messages_tool_result_error_wraps_response() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::tool_use("call_1", "read", json!({}))],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![ContentBlock::tool_result("call_1", "boom", true)],
                ..Default::default()
            },
        ];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(
            result[1]["parts"][0]["functionResponse"]["response"],
            json!({"error": {"result": "boom"}})
        );
    }

    #[test]
    fn convert_messages_tool_use_preserves_thought_signature() {
        const SIG: &str = "sig-abc";
        let messages = vec![Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "call_1".into(),
                name: "read_file".into(),
                input: json!({"path": "/tmp/a"}),
                thought_signature: Some(SIG.into()),
                input_error: None,
            }],
            ..Default::default()
        }];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result[0]["parts"][0]["functionCall"]["name"], "read_file");
        assert_eq!(result[0]["parts"][0]["thoughtSignature"], SIG);
        assert!(
            result[0]["parts"][0]["functionCall"]
                .get("thoughtSignature")
                .is_none()
        );
    }

    #[test]
    fn convert_messages_tool_returned_image_gets_own_user_turn_on_gemini_2() {
        let messages = vec![Message {
            role: Role::User,
            content: vec![
                ContentBlock::tool_result("call_1", "[image: pic.png 1KB]", false),
                ContentBlock::Image {
                    source: ImageSource::new(ImageMediaType::Png, Arc::from("aGVsbG8=")),
                },
            ],
            ..Default::default()
        }];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result.len(), 2);
        assert!(result[0]["parts"][0].get("functionResponse").is_some());
        assert!(result[0]["parts"].as_array().unwrap().len() == 1);
        assert_eq!(result[1]["role"], "user");
        assert_eq!(result[1]["parts"][0]["inlineData"]["mimeType"], "image/png");
    }

    #[test]
    fn convert_messages_tool_returned_image_embeds_in_function_response_on_gemini_4() {
        let messages = vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolUse {
                    id: "gcall_srv_img_1".into(),
                    name: VIEW_IMAGE_TOOL.into(),
                    input: json!({"path": "pic.png"}),
                    thought_signature: Some("sig".into()),
                    input_error: None,
                }],
                ..Default::default()
            },
            Message {
                role: Role::User,
                content: vec![
                    ContentBlock::tool_result("gcall_srv_img_1", "[image: pic.png 1KB]", false),
                    ContentBlock::Image {
                        source: ImageSource::new(ImageMediaType::Png, Arc::from("aGVsbG8=")),
                    },
                ],
                ..Default::default()
            },
        ];
        let carbon = test_model_with_id("gemini-4-carbon");
        let result = convert_messages(&messages, &carbon);
        assert_eq!(result.len(), 2);
        let fr = &result[1]["parts"][0]["functionResponse"];
        assert_eq!(fr["id"], "srv_img_1");
        assert_eq!(fr["name"], VIEW_IMAGE_TOOL);
        assert_eq!(fr["parts"][0]["inlineData"]["mimeType"], "image/png");
    }

    #[test]
    fn convert_messages_chat_pasted_image_stays_in_same_turn() {
        // Split the turn and the question drifts apart from its picture.
        let messages = vec![Message {
            role: Role::User,
            content: vec![
                ContentBlock::text("what is this?"),
                ContentBlock::Image {
                    source: ImageSource::new(ImageMediaType::Webp, Arc::from("aGVsbG8=")),
                },
            ],
            ..Default::default()
        }];
        let result = convert_messages(&messages, &test_model());
        assert_eq!(result.len(), 1);
        let parts = result[0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "what is this?");
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/webp");
    }

    #[tokio::test]
    async fn parse_sse_plain_text() {
        let data = b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hello\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":10}}\n\n";
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(result.usage.input, 5);
        assert_eq!(result.usage.output, 10);
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Text { text, .. } if text == "hello"
        ));
    }

    #[tokio::test]
    async fn parse_sse_coalesces_text_deltas_into_one_block() {
        let event = |text: &str| {
            format!(
                "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{}\"}}]}}}}]}}\n\n",
                text
            )
        };
        let mut data = String::new();
        data.push_str(&event("Hello, "));
        data.push_str(&event("world."));
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(
            result.message.content.len(),
            1,
            "expected one coalesced text block"
        );
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Text { text, .. } if text == "Hello, world."
        ));
    }

    #[tokio::test]
    async fn parse_sse_preserves_text_thought_signature_on_trailing_empty_delta_and_replays_it() {
        const TEXT_SIG: &str = "sig-text-final";
        let data = format!(
            "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"Hello\"}}]}}}}]}}\n\n\
             data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"\",\"thoughtSignature\":\"{TEXT_SIG}\"}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
        );
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.message.content.len(), 1);
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Text { text, thought_signature }
                if text == "Hello" && thought_signature.as_deref() == Some(TEXT_SIG)
        ));

        let carbon = test_model_with_id("gemini-4-carbon");
        let wire = convert_messages(&[result.message], &carbon);
        assert_eq!(wire[0]["parts"][0]["text"], "Hello");
        assert_eq!(wire[0]["parts"][0]["thoughtSignature"], TEXT_SIG);
    }

    #[tokio::test]
    async fn parse_sse_does_not_merge_new_text_past_signed_text_part() {
        let data = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"first\",\"thoughtSignature\":\"sig-1\"},{\"text\":\"second\"}]}}]}\n\n";
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.message.content.len(), 2);
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Text { text, thought_signature: Some(s) } if text == "first" && s == "sig-1"
        ));
        assert!(matches!(
            &result.message.content[1],
            ContentBlock::Text { text, thought_signature: None } if text == "second"
        ));
    }

    #[tokio::test]
    async fn parse_sse_propagates_in_stream_error_chunk() {
        let data = "data: {\"error\":{\"code\":503,\"message\":\"Service unavailable\",\"status\":\"UNAVAILABLE\"}}\n\n";
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let err = parse_sse(response, &tx).await.unwrap_err();
        assert!(err.is_retryable());
        assert!(matches!(err, AgentError::Api { status: 503, .. }));
    }

    #[tokio::test]
    async fn do_stream_follows_continuation_token_and_preserves_first_hop_context_input() {
        const HOP1: &str = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"deep thought\",\"thought\":true,\"thoughtSignature\":\"sig-h1\"}]},\"finishReason\":\"CONTINUATION\",\"continuationToken\":\"tok-hop-1\"}],\"usageMetadata\":{\"promptTokenCount\":1000,\"candidatesTokenCount\":0,\"thoughtsTokenCount\":32768}}\n\n";
        const HOP2: &str = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Final answer.\",\"thoughtSignature\":\"sig-h2\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":33768,\"cachedContentTokenCount\":32768,\"candidatesTokenCount\":500,\"thoughtsTokenCount\":1000}}\n\n";
        const SCRIPT: &[Canned] = &[Canned::sse(HOP1), Canned::sse(HOP2)];
        let (url, recorded) = serve(SCRIPT);
        let auth = Arc::new(Mutex::new(ResolvedAuth::for_test(
            Some(url),
            vec![("x-goog-api-key".into(), GEMINI_API_KEY.into())],
        )));
        let google = Google::with_auth(auth, test_timeouts());
        let carbon = test_model_with_id("gemini-4-carbon");
        let messages = vec![Message::user("prove PNT".into())];
        let (tx, _rx) = unbounded_channel();

        let resp = google
            .do_stream(
                &carbon,
                &messages,
                "sys",
                &json!([]),
                &tx,
                ThinkingConfig::Effort(Effort::High),
            )
            .await
            .unwrap();

        assert_eq!(resp.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(resp.context_input_tokens, Some(1000));
        assert_eq!(resp.usage.input, 2000);
        assert_eq!(resp.usage.cache_read, 32768);
        assert_eq!(resp.usage.output, 32768 + 1500);
        assert_eq!(resp.message.content.len(), 2);

        let requests = recorded.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let req1 = requests[0].json();
        let req2 = requests[1].json();
        assert!(req1.get("continuationToken").is_none());
        assert_eq!(req2["continuationToken"], "tok-hop-1");
        assert_eq!(req1["contents"], req2["contents"]);
    }

    #[test]
    fn list_models_extracts_token_limits_and_upgrades_gemini_4_long_decode_output() {
        let carbon = ApiModelInfo {
            name: "models/gemini-4-carbon".into(),
            supported_generation_methods: vec!["generateContent".into()],
            input_token_limit: Some(1_048_576),
            output_token_limit: Some(65_536),
            thinking: Some(true),
        }
        .into_model_info();
        assert_eq!(carbon.id, "gemini-4-carbon");
        assert_eq!(carbon.context_window, Some(1_048_576));
        assert_eq!(carbon.max_output_tokens, Some(1_048_576));
        assert_eq!(carbon.supports_thinking, Some(true));

        let flash_3 = ApiModelInfo {
            name: "models/gemini-3.6-flash".into(),
            supported_generation_methods: vec!["generateContent".into()],
            input_token_limit: Some(1_048_576),
            output_token_limit: Some(65_536),
            thinking: Some(true),
        }
        .into_model_info();
        assert_eq!(flash_3.max_output_tokens, Some(65_536));
    }

    #[test]
    fn gemini_4_enforces_20_minute_stream_timeout_floor() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        let (_, carbon_timeout) =
            google.stream_client_and_timeout(&test_model_with_id("gemini-4-carbon"));
        let (_, flash_timeout) =
            google.stream_client_and_timeout(&test_model_with_id("gemini-2.5-flash"));
        assert_eq!(carbon_timeout, GEMINI_4_MIN_STREAM_TIMEOUT);
        assert_eq!(flash_timeout, test_timeouts().stream);
    }

    #[tokio::test]
    async fn parse_sse_coalesces_thinking_deltas_keeps_last_signature() {
        let event = |text: &str, sig: Option<&str>| match sig {
            Some(s) => format!(
                "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{}\",\"thought\":true,\"thoughtSignature\":\"{}\"}}]}}}}]}}\n\n",
                text, s
            ),
            None => format!(
                "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{}\",\"thought\":true}}]}}}}]}}\n\n",
                text
            ),
        };
        let mut data = String::new();
        data.push_str(&event("reasoning... ", None));
        data.push_str(&event("more.", Some("sig-final")));
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.message.content.len(), 1);
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Thinking { thinking, signature, .. }
                if thinking == "reasoning... more." && signature.as_deref() == Some("sig-final")
        ));
    }

    #[tokio::test]
    async fn parse_sse_parallel_same_name_tool_calls_get_unique_ids() {
        let part = r#"{"functionCall":{"name":"bash","args":{"cmd":"ls"}}}"#;
        let payload = format!(r#"{{"candidates":[{{"content":{{"parts":[{part},{part}]}}}}]}}"#,);
        let data = format!("data: {payload}\n\n");
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        let ids: Vec<&str> = result
            .message
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ids.len(), 2, "expected two tool calls");
        assert_ne!(ids[0], ids[1], "ids must be unique for parallel calls");
        assert!(ids[0].starts_with("call_bash_"));
    }

    #[tokio::test]
    async fn parse_sse_preserves_server_function_call_id() {
        let data = r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"srv_call_42","name":"bash","args":{"cmd":"ls"}}}]},"finishReason":"STOP"}]}"#;
        let response = sse_body(format!("{data}\n\n"));
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::ToolUse { id, name, .. } if id == "gcall_srv_call_42" && name == "bash"
        ));
    }

    #[tokio::test]
    async fn parse_sse_thinking_part() {
        let data = b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"thinking...\",\"thought\":true,\"thoughtSignature\":\"sig1\"}]}},{\"content\":{\"parts\":[{\"text\":\"answer\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":20,\"thoughtsTokenCount\":30}}\n\n";
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.usage.output, 50);
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::Thinking { thinking, signature, .. } if thinking == "thinking..." && signature.as_deref() == Some("sig1")
        ));
        assert!(matches!(
            &result.message.content[1],
            ContentBlock::Text { text, .. } if text == "answer"
        ));
    }

    #[tokio::test]
    async fn parse_sse_tool_call() {
        let data = b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"bash\",\"args\":{\"cmd\":\"ls\"}}}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":15}}\n\n";
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.stop_reason, Some(StopReason::ToolUse));
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::ToolUse { name, .. } if name == "bash"
        ));
    }

    #[test_case(
        r#"{"functionCall":{"name":"bash","args":{"cmd":"ls"}},"thoughtSignature":"CvcQAdHtim/pKv/c0ClPFkYA=="}"#
        ; "part_level"
    )]
    #[test_case(
        r#"{"functionCall":{"name":"bash","args":{"cmd":"ls"},"thoughtSignature":"CvcQAdHtim/pKv/c0ClPFkYA=="}}"#
        ; "nested_fallback"
    )]
    #[tokio::test]
    async fn parse_sse_tool_call_captures_thought_signature(part_json: &str) {
        const SIG: &str = "CvcQAdHtim/pKv/c0ClPFkYA==";
        let payload = format!(
            r#"{{"candidates":[{{"content":{{"parts":[{part_json}]}},"finishReason":"STOP"}}],"usageMetadata":{{"promptTokenCount":5,"candidatesTokenCount":15}}}}"#,
        );
        let data = format!("data: {payload}\n\n");
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert!(matches!(
            &result.message.content[0],
            ContentBlock::ToolUse { thought_signature: Some(s), .. } if s == SIG
        ));
    }

    #[test_case(None, 100 ; "missing_cache")]
    #[test_case(Some(0), 100 ; "zero_cache")]
    #[test_case(Some(50), 50 ; "partially_cached")]
    #[test_case(Some(100), 0 ; "fully_cached")]
    #[test_case(Some(150), 0 ; "cache_exceeds_prompt")]
    #[tokio::test]
    async fn parse_sse_cached_tokens(cached: Option<u64>, expected_input: u64) {
        let mut metadata = json!({"promptTokenCount": 100, "candidatesTokenCount": 10});
        if let Some(cached) = cached {
            metadata["cachedContentTokenCount"] = json!(cached);
        }
        let data = format!("data: {}\n\n", json!({"usageMetadata": metadata}));
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.usage.input, expected_input);
        assert_eq!(result.usage.output, 10);
        assert_eq!(result.usage.cache_read, cached.unwrap_or_default());
    }

    #[test_case(None, 50, 50 ; "missing_cache_preserves_previous")]
    #[test_case(Some(0), 100, 0 ; "zero_cache_clears_previous")]
    #[test_case(Some(25), 75, 25 ; "present_cache_replaces_previous")]
    #[tokio::test]
    async fn parse_sse_cached_tokens_across_chunks(
        cached: Option<u64>,
        expected_input: u64,
        expected_cache_read: u64,
    ) {
        let mut metadata = json!({"promptTokenCount": 100, "candidatesTokenCount": 10});
        if let Some(cached) = cached {
            metadata["cachedContentTokenCount"] = json!(cached);
        }
        let initial_metadata = json!({
            "promptTokenCount": 80,
            "candidatesTokenCount": 1,
            "cachedContentTokenCount": 50,
        });
        let data = format!(
            "data: {}\n\ndata: {}\n\n",
            json!({"usageMetadata": initial_metadata}),
            json!({"usageMetadata": metadata}),
        );
        let response = sse_body(data);
        let (tx, _rx) = unbounded_channel();
        let result = parse_sse(response, &tx).await.unwrap();
        assert_eq!(result.usage.input, expected_input);
        assert_eq!(result.usage.output, 10);
        assert_eq!(result.usage.cache_read, expected_cache_read);
    }

    #[test_case(ModelTier::Strong, "gemini-4-carbon", 4.0, 20.0, 0.2 ; "strong_carbon")]
    #[test_case(ModelTier::Medium, "gemini-4-neon", 3.0, 15.0, 0.15 ; "medium_neon")]
    #[test_case(ModelTier::Weak, "gemini-helium", 1.5, 7.5, 0.075 ; "weak_helium")]
    fn curated_google_tiers_resolve_gemini_4_family(
        tier: ModelTier,
        expected_id: &str,
        expected_in: f64,
        expected_out: f64,
        expected_cache_read: f64,
    ) {
        let model = Model::from_tier("google", tier).unwrap();
        assert_eq!(model.id, expected_id);
        assert_eq!(model.tier, tier);
        assert_eq!(model.context_window, 1_048_576);
        assert_eq!(model.max_output_tokens, Some(1_048_576));
        assert_eq!(model.max_thinking_budget(), Some(32_768));
        assert!(model.requires_thinking());
        assert_eq!(model.pricing.input, expected_in);
        assert_eq!(model.pricing.output, expected_out);
        assert_eq!(model.pricing.cache_read, expected_cache_read);
    }

    #[test_case("google/gemini-4-carbon", ThinkingConfig::Off, Effort::Low ; "carbon_off_clamps_to_low")]
    #[test_case("google/gemini-4-carbon", ThinkingConfig::Effort(Effort::XHigh), Effort::High ; "carbon_snaps_xhigh_to_high")]
    #[test_case("google/gemini-4-neon", ThinkingConfig::Effort(Effort::XHigh), Effort::XHigh ; "neon_sends_xhigh")]
    #[test_case("google/gemini-4-hydrogen", ThinkingConfig::Effort(Effort::Max), Effort::XHigh ; "hydrogen_snaps_max_to_xhigh")]
    #[test_case("google/gemini-helium", ThinkingConfig::Off, Effort::Minimal ; "helium_off_clamps_to_minimal")]
    #[test_case("google/gemini-helium", ThinkingConfig::Effort(Effort::Max), Effort::XHigh ; "helium_snaps_max_to_xhigh")]
    fn google_sends_thinking_reflects_per_model_dialect(
        spec: &str,
        asked: ThinkingConfig,
        expected: Effort,
    ) {
        let model = Model::from_spec(spec).unwrap();
        assert_eq!(asked.shown(&model), ThinkingConfig::Effort(expected));
    }

    #[test]
    fn google_advertises_five_minute_prompt_cache_ttl() {
        let google = Google::with_auth(test_auth(), test_timeouts());
        assert_eq!(google.prompt_cache_ttl(), Some(PROMPT_CACHE_TTL));
    }
}
