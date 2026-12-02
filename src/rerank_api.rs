//! Cross-encoder reranking over an HTTP gateway (DeepInfra-native schema),
//! sibling to `embed_api`.
//!
//! `POST {base_url}/inference/{model}` with `{"queries": [q], "documents": [...]}`
//! returns `{"scores": [...]}`, one score per document in input order. Backends
//! differ only by `base_url` and `model` (`https://api.deepinfra.com/v1` +
//! `Qwen/Qwen3-Reranker-0.6B`); the caller supplies base URL, key and model —
//! the client never reads the environment.
//!
//! Scores are raw model scores (often logits), the same caveat as the local
//! [`Reranker`](crate::rerank::Reranker): threshold them relatively, or
//! calibrate before treating them as absolute decisions.

use crate::limits::ConcurrencyLimits;
use crate::rerank::RerankHit;
use crate::retry::{HttpResponse, RetryPolicy};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Default documents per request.
const DEFAULT_MAX_BATCH_SIZE: usize = 200;

/// Hard per-input limit enforced by `DeepInfra`: a longer document is rejected
/// with `HTTP 422` ("The input sequence should have less than 131072 characters").
pub const MAX_DOCUMENT_CHARS: usize = 131_072;

#[derive(Serialize)]
struct RequestBody<'a> {
    queries: [&'a str; 1],
    documents: &'a [String],
}

#[derive(Deserialize)]
struct RerankResponse {
    scores: Vec<f32>,
    /// Tokens billed for this request, as counted by the provider.
    #[serde(default)]
    input_tokens: Option<usize>,
}

type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// HTTP seam; injectable so tests run fully offline.
trait Transport: Send + Sync + 'static {
    fn post<'a>(
        &'a self,
        url: &'a str,
        api_key: &'a str,
        body: &'a [u8],
    ) -> BoxFuture<'a, Result<HttpResponse>>;
}

struct HttpTransport {
    client: reqwest::Client,
}

impl Transport for HttpTransport {
    fn post<'a>(
        &'a self,
        url: &'a str,
        api_key: &'a str,
        body: &'a [u8],
    ) -> BoxFuture<'a, Result<HttpResponse>> {
        Box::pin(async move {
            let response = self
                .client
                .post(url)
                .bearer_auth(api_key)
                .header(reqwest::header::CONTENT_TYPE, "application/json")
                .body(body.to_vec())
                .send()
                .await
                .context("rerank request failed")?;
            let status = response.status().as_u16();
            let body = response.text().await.context("read rerank response body")?;
            Ok(HttpResponse { status, body })
        })
    }
}

/// Caller-supplied `score(query, doc)` for [`RerankApi::fake`].
type FakeScorer = Arc<dyn Fn(&str, &str) -> f32 + Send + Sync>;

/// Immutable per-handle configuration (everything except transport/permits).
#[derive(Clone)]
struct ApiConfig {
    base_url: String,
    api_key: String,
    model: String,
    max_batch_size: usize,
    limits: ConcurrencyLimits,
}

/// Bounded, cloneable rerank client. Cheap to clone — share one handle so the
/// concurrency cap holds. The API key is redacted in [`Debug`].
#[derive(Clone)]
pub struct RerankApi {
    config: ApiConfig,
    retry: RetryPolicy,
    permits: Arc<Semaphore>,
    mode: Mode,
}

/// Where scores come from. Exactly one of the two, never both.
#[derive(Clone)]
enum Mode {
    /// A live gateway.
    Remote(Arc<dyn Transport>),
    /// Caller-supplied scores, no request at all.
    Fake(FakeScorer),
}

impl fmt::Debug for RerankApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RerankApi")
            .field("base_url", &self.config.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.config.model)
            .field("max_batch_size", &self.config.max_batch_size)
            .field("limits", &self.config.limits)
            .field("retry", &self.retry)
            .field(
                "mode",
                &match self.mode {
                    Mode::Remote(_) => "remote",
                    Mode::Fake(_) => "fake",
                },
            )
            .finish_non_exhaustive()
    }
}

impl RerankApi {
    /// Build from a base URL, API key, model and shared limits.
    ///
    /// `base_url` is the API root without a trailing slash and without
    /// `/inference`, e.g. `"https://api.deepinfra.com/v1"`; the model is the
    /// provider's id (`"Qwen/Qwen3-Reranker-0.6B"`).
    ///
    /// # Errors
    /// If the HTTP client cannot be built.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        limits: ConcurrencyLimits,
    ) -> Result<Self> {
        let client = reqwest::Client::builder()
            .build()
            .context("build reqwest client")?;
        Ok(Self::with_transport(
            Arc::new(HttpTransport { client }),
            ApiConfig {
                base_url: base_url.into(),
                api_key: api_key.into(),
                model: model.into(),
                max_batch_size: DEFAULT_MAX_BATCH_SIZE,
                limits,
            },
        ))
    }

    /// Set documents per request (default 200); larger inputs are split.
    ///
    /// # Panics
    /// If `n == 0`.
    #[must_use]
    pub fn with_max_batch_size(mut self, n: usize) -> Self {
        assert!(n > 0, "max_batch_size must be positive");
        self.config.max_batch_size = n;
        self
    }

    /// Set the transient-failure retry policy (default 3 attempts, 250ms→2s).
    #[must_use]
    pub const fn with_retry_policy(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Deterministic fake reranker: `score(query, doc)`, no HTTP. Same seam as
    /// [`Reranker::fake`](crate::rerank::Reranker::fake) for the local backend, so a
    /// caller can test its pipeline against the real client type.
    #[must_use]
    pub fn fake(score: impl Fn(&str, &str) -> f32 + Send + Sync + 'static) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(
                ConcurrencyLimits::default().max_concurrent_calls,
            )),
            config: ApiConfig {
                base_url: "fake://rerank".to_owned(),
                api_key: String::new(),
                model: "fake".to_owned(),
                max_batch_size: DEFAULT_MAX_BATCH_SIZE,
                limits: ConcurrencyLimits::default(),
            },
            retry: RetryPolicy::default(),
            mode: Mode::Fake(Arc::new(score)),
        }
    }

    /// Test seam: build with an injected transport and explicit config.
    fn with_transport(transport: Arc<dyn Transport>, config: ApiConfig) -> Self {
        let permits = Arc::new(Semaphore::new(config.limits.max_concurrent_calls));
        Self {
            config,
            retry: RetryPolicy::default(),
            permits,
            mode: Mode::Remote(transport),
        }
    }

    /// Score every `doc` against `query`, sorted descending.
    ///
    /// Inputs larger than the batch size go out as several requests and are
    /// scored independently. Transient failures (429/5xx/timeouts) are retried
    /// with backoff, payload 4xx fail immediately.
    ///
    /// Before anything is sent, every document is checked against the provider's
    /// per-input character limit.
    ///
    /// # Errors
    /// On a document longer than that limit, a failed request, or a response whose
    /// score count does not match the input.
    pub async fn rerank<S: AsRef<str> + Sync>(
        &self,
        query: &str,
        docs: &[S],
    ) -> Result<RerankOutcome> {
        if docs.is_empty() {
            return Ok(RerankOutcome {
                hits: Vec::new(),
                input_tokens: None,
            });
        }
        check_lengths(docs)?;
        let mut hits = Vec::with_capacity(docs.len());
        let mut input_tokens = None;
        for (batch_ix, batch) in docs.chunks(self.config.max_batch_size).enumerate() {
            let owned: Vec<String> = batch.iter().map(|doc| doc.as_ref().to_owned()).collect();
            let (scores, tokens) = self.rerank_batch(query, &owned).await?;
            if let Some(tokens) = tokens {
                let billed: usize = input_tokens.unwrap_or(0);
                input_tokens = Some(billed.saturating_add(tokens));
            }
            let offset = batch_ix.saturating_mul(self.config.max_batch_size);
            hits.extend(
                scores
                    .into_iter()
                    .enumerate()
                    .map(|(position, score)| RerankHit {
                        index: offset.saturating_add(position),
                        score,
                    }),
            );
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(RerankOutcome { hits, input_tokens })
    }

    /// One request for one batch, with retries.
    async fn rerank_batch(
        &self,
        query: &str,
        docs: &[String],
    ) -> Result<(Vec<f32>, Option<usize>)> {
        let transport = match &self.mode {
            Mode::Fake(score) => {
                let scores = docs.iter().map(|doc| score(query, doc)).collect();
                let billed: usize = docs.iter().map(String::len).sum();
                return Ok((scores, Some(billed)));
            }
            Mode::Remote(transport) => Arc::clone(transport),
        };
        let _permit = self
            .permits
            .acquire()
            .await
            .context("rerank semaphore closed")?;
        let url = format!("{}/inference/{}", self.config.base_url, self.config.model);
        let body = serde_json::to_vec(&RequestBody {
            queries: [query],
            documents: docs,
        })
        .context("serialize rerank request body")?;
        let response = self
            .retry
            .run("rerank", self.config.limits.call_timeout, {
                move || {
                    let transport = Arc::clone(&transport);
                    let url = url.clone();
                    let body = body.clone();
                    async move { transport.post(&url, &self.config.api_key, &body).await }
                }
            })
            .await?;
        parse_response(&response.body, docs.len())
    }
}

/// One rerank call's result: scores plus what the provider billed for them.
#[derive(Debug, Clone, PartialEq)]
pub struct RerankOutcome {
    /// One hit per input document, sorted by score, descending.
    pub hits: Vec<RerankHit>,
    /// Input tokens billed, when the provider reports them.
    pub input_tokens: Option<usize>,
}

/// Reject a document the provider would refuse, before spending a request on it.
///
/// The limit is a character count, so it needs no tokenizer and cannot drift from
/// the provider's own check.
fn check_lengths<S: AsRef<str>>(docs: &[S]) -> Result<()> {
    let longest = docs.iter().map(|doc| doc.as_ref().len()).max().unwrap_or(0);
    ensure!(
        longest <= MAX_DOCUMENT_CHARS,
        "document exceeds the provider limit: {longest} characters > {MAX_DOCUMENT_CHARS}"
    );
    Ok(())
}

/// Parse a 2xx body into one score per document, in input order.
fn parse_response(body: &str, expected: usize) -> Result<(Vec<f32>, Option<usize>)> {
    let response: RerankResponse =
        serde_json::from_str(body).with_context(|| format!("parse rerank response: {body}"))?;
    ensure!(
        response.scores.len() == expected,
        "rerank response has {} scores, expected {expected}",
        response.scores.len()
    );
    Ok((response.scores, response.input_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::sync::Mutex;

    #[derive(Clone)]
    struct Recorded {
        url: String,
        api_key: String,
        body: Value,
    }

    struct FakeTransport {
        responses: Mutex<VecDeque<HttpResponse>>,
        requests: Mutex<Vec<Recorded>>,
    }

    impl FakeTransport {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(responses.into_iter().collect()),
                requests: Mutex::new(Vec::new()),
            })
        }

        fn rerank_calls(&self) -> usize {
            self.requests
                .lock()
                .expect("lock requests")
                .iter()
                .filter(|request| request.url.contains("/inference/"))
                .count()
        }

        fn last_request(&self) -> Recorded {
            self.requests
                .lock()
                .expect("lock requests")
                .last()
                .cloned()
                .expect("a request was recorded")
        }

        fn call_count(&self) -> usize {
            self.requests.lock().expect("lock requests").len()
        }
    }

    impl Transport for FakeTransport {
        fn post<'a>(
            &'a self,
            url: &'a str,
            api_key: &'a str,
            body: &'a [u8],
        ) -> BoxFuture<'a, Result<HttpResponse>> {
            self.requests.lock().expect("lock requests").push(Recorded {
                url: url.to_owned(),
                api_key: api_key.to_owned(),
                body: serde_json::from_slice(body).expect("request body is JSON"),
            });
            let next = self.responses.lock().expect("lock responses").pop_front();
            Box::pin(async move { next.ok_or_else(|| anyhow::anyhow!("no fake response queued")) })
        }
    }

    fn ok(body: String) -> HttpResponse {
        HttpResponse { status: 200, body }
    }

    fn failing(status: u16, body: &str) -> HttpResponse {
        HttpResponse {
            status,
            body: body.to_owned(),
        }
    }

    fn scores_body(scores: &[f32]) -> String {
        json!({"scores": scores, "input_tokens": 348}).to_string()
    }

    #[tokio::test]
    async fn fake_scores_without_http() {
        let api = RerankApi::fake(|query, doc| f32::from(u8::from(quote_contains(query, doc))));
        let outcome = api
            .rerank(
                "rust lifetimes",
                &["banana bread", "rust lifetimes explained"],
            )
            .await
            .expect("fake rerank");
        assert_eq!(
            outcome.hits.iter().map(|hit| hit.index).collect::<Vec<_>>(),
            vec![1, 0],
            "matching document first"
        );
        assert_eq!(
            outcome.input_tokens,
            Some("banana bread".len() + "rust lifetimes explained".len()),
            "fake bills document characters"
        );
    }

    fn quote_contains(query: &str, doc: &str) -> bool {
        query
            .split_whitespace()
            .any(|word| doc.split_whitespace().any(|candidate| candidate == word))
    }

    #[tokio::test]
    async fn rejects_a_document_over_the_provider_limit() {
        let transport = FakeTransport::new(vec![ok(scores_body(&[0.5]))]);
        let api = client(Arc::clone(&transport), 100);

        let oversized = "x".repeat(MAX_DOCUMENT_CHARS + 1);
        let error = api
            .rerank("q", &[oversized])
            .await
            .expect_err("document must be refused");
        assert!(
            error.to_string().contains("exceeds the provider limit"),
            "unexpected error: {error}"
        );
        assert_eq!(transport.rerank_calls(), 0, "nothing was sent");
    }

    #[tokio::test]
    async fn accepts_a_document_at_the_limit() {
        let transport = FakeTransport::new(vec![ok(scores_body(&[0.5]))]);
        let api = client(Arc::clone(&transport), 100);

        let at_limit = "x".repeat(MAX_DOCUMENT_CHARS);
        let outcome = api.rerank("q", &[at_limit]).await.expect("document fits");
        assert_eq!(outcome.hits.len(), 1, "scored");
        assert_eq!(transport.rerank_calls(), 1, "sent once");
    }

    fn client(transport: Arc<FakeTransport>, max_batch_size: usize) -> RerankApi {
        let config = ApiConfig {
            base_url: "https://example.test/v1".to_owned(),
            api_key: "secret".to_owned(),
            model: "Qwen/Qwen3-Reranker-0.6B".to_owned(),
            max_batch_size,
            limits: ConcurrencyLimits::default(),
        };
        RerankApi::with_transport(transport, config)
    }

    #[tokio::test]
    async fn posts_query_and_documents_and_orders_descending() {
        let transport = FakeTransport::new(vec![ok(scores_body(&[0.1, 0.9, 0.5]))]);
        let api = client(Arc::clone(&transport), 100);
        let outcome = api
            .rerank("rust lifetimes", &["a", "b", "c"])
            .await
            .expect("rerank");
        assert_eq!(
            outcome.hits.iter().map(|hit| hit.index).collect::<Vec<_>>(),
            vec![1, 2, 0],
            "descending by score"
        );
        assert_eq!(outcome.input_tokens, Some(348), "billed tokens reported");

        let request = transport.last_request();
        assert_eq!(
            request.url,
            "https://example.test/v1/inference/Qwen/Qwen3-Reranker-0.6B"
        );
        assert_eq!(request.api_key, "secret");
        assert_eq!(
            request.body.get("queries"),
            Some(&json!(["rust lifetimes"]))
        );
        assert_eq!(request.body.get("documents"), Some(&json!(["a", "b", "c"])));
    }

    #[tokio::test]
    async fn splits_oversized_input_and_offsets_indices() {
        let transport =
            FakeTransport::new(vec![ok(scores_body(&[0.9, 0.1])), ok(scores_body(&[0.5]))]);
        let api = client(Arc::clone(&transport), 2);
        let outcome = api.rerank("q", &["a", "b", "c"]).await.expect("rerank");
        assert_eq!(transport.rerank_calls(), 2, "two batches");
        assert_eq!(
            outcome.hits.iter().map(|hit| hit.index).collect::<Vec<_>>(),
            vec![0, 2, 1],
            "indices carry the batch offset"
        );
        assert_eq!(
            outcome.input_tokens,
            Some(696),
            "tokens summed over both batches"
        );
    }

    #[tokio::test]
    async fn empty_input_makes_no_request() {
        let transport = FakeTransport::new(Vec::new());
        let api = client(Arc::clone(&transport), 100);
        let outcome = api.rerank::<&str>("q", &[]).await.expect("rerank");
        assert!(outcome.hits.is_empty(), "no hits");
        assert_eq!(outcome.input_tokens, None, "nothing billed");
        assert_eq!(transport.call_count(), 0, "no request");
    }

    #[tokio::test]
    async fn retries_transient_failure_then_succeeds() {
        let transport =
            FakeTransport::new(vec![failing(503, "busy"), ok(scores_body(&[0.7, 0.2]))]);
        let api = client(Arc::clone(&transport), 100)
            .with_retry_policy(RetryPolicy::none())
            .with_retry_policy(RetryPolicy {
                max_attempts: 2,
                base_backoff: std::time::Duration::ZERO,
                max_backoff: std::time::Duration::ZERO,
            });
        let outcome = api.rerank("q", &["a", "b"]).await.expect("rerank");
        assert_eq!(transport.rerank_calls(), 2, "one retry");
        assert_eq!(
            outcome.hits.first().map(|hit| hit.index),
            Some(0),
            "best first"
        );
    }

    #[tokio::test]
    async fn rejects_score_count_mismatch() {
        let transport = FakeTransport::new(vec![ok(scores_body(&[0.5]))]);
        let api = client(Arc::clone(&transport), 100);
        let error = api
            .rerank("q", &["a", "b"])
            .await
            .expect_err("mismatched batch must fail");
        assert!(
            error.to_string().contains("1 scores, expected 2"),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn payload_error_is_not_retried() {
        let transport = FakeTransport::new(vec![failing(400, "bad request")]);
        let api = client(Arc::clone(&transport), 100);
        let error = api.rerank("q", &["a"]).await.expect_err("4xx must fail");
        assert!(
            error.to_string().contains("400"),
            "unexpected error: {error}"
        );
        assert_eq!(transport.rerank_calls(), 1, "no retry on 4xx");
    }
}
