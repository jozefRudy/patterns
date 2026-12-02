# patterns

Personal pattern library: reusable building blocks shared across my projects
via a pinned git dependency. One consumer-facing crate, module per pattern;
an internal `patterns-macros` proc-macro crate provides the `#[derive(Extractable)]`
and `#[derive(SystemOne)]` derives (consumers still depend on `patterns` alone).

Modules (feature-gated; `default = ["llm", "embed", "embed_api", "language", "rerank_api", "systemone"]`) — details in the linked sections:

- [`llm`](#llm-usage) — structured extraction via any OpenAI-compatible chat endpoint (`ChatLlm`)
- [`embed`](#embed-usage) — in-process fastembed embeddings (ONNX/CPU)
- [`embed_api`](#embed_api-usage) — OpenAI-compatible `/embeddings` client (`EmbeddingApi`)
- [`rerank`](#rerank-usage) — cross-encoder reranking: in-process ONNX (`Reranker`) and
  remote `RerankApi`
- [`language`](#language-usage) — English detection via lingua
- [`systemone`](#systemone-usage) — bounded client for the SystemOne (Jev) protocol (`SharedSystemOne`)
- `lance_store` — reserved

Usage (consumers pin exactly what they use — don't rely on defaults):

```toml
patterns = { git = "https://github.com/jozefRudy/patterns", rev = "<sha>", default-features = false, features = ["embed"] }
```

Deps with versions that matter are pinned exactly in this crate
(`fastembed =6.1.0`, `ort =2.0.0-rc.13` — which transitively pins a
sha256-verified ONNX Runtime binary). `patterns::ort` and `patterns::askama`
are re-exported so consumers never declare them separately; `fastembed` is
internal to `embed` — models are described by `patterns::embed::EmbeddingSpec`,
whose enum mirrors (`Pooling`, `Quantization`, `TruncatedDims`) keep fastembed
types out of the API.
`patterns-macros` is an internal workspace member (path dependency) re-exported
as `patterns::Extractable` / `patterns::SystemOne`.

## `embed` usage

Background — why the model is a spec you write rather than a name from fastembed's built-in table,
and what that buys: [A Loader on Top of fastembed](https://jozefrudy.com/fastembed-model-table/).

```rust
use patterns::embed::{Embedder, LoadOptions, EmbeddingSpec, Pooling, Prefixes, Quantization};

// a model is a spec: repo + pinned commit + artifact file + native width, plus how the
// artifact becomes a vector (its output, pooling, MRL width) and its trained prefixes.
// Load verifies the bytes against the hub's own content hashes and refuses to fall back.
let spec = EmbeddingSpec::new(
    "mixedbread-ai/mxbai-embed-large-v1",
    "b33106f585b9ce46904ad7443a3b52b7a63e231c",
    "onnx/model_quantized.onnx",
    1024,
)?
.with_pooling(Pooling::Cls)                  // 3-D graph output ⇒ declare how we reduce it
.with_quantization(Quantization::Dynamic)    // int8 artifact ⇒ never split a call (see load)
.with_prefixes(&Prefixes::new(
    "Represent this sentence for searching relevant passages: ", // query prompt
    "",                                                          // document side
));                                          // mxbai is asymmetric; symmetric models pass ("", "")

// `LoadOptions` carries only runtime policy (threads, download progress)
let embedder = Embedder::load(
    LoadOptions::new(spec).with_intra_threads(4),   // leave cores for other tasks
    &cache_dir,
).await?;

// inspect what produced a vector; store `id()` (compact, fixed-length) or its parts beside each
// vector — two runs are reuse-safe exactly when their `id()` match
let identity = embedder.identity();
identity.id();            // the key to store per vector: 32 hex, filesystem/SQL-safe
                          // Keyed only on what can change the vector — exact model, spec
                          // (output/pooling/quantization/prefixes), width, tokenizer version.
                          // Labels (revision/repo/file) and execution crates (fastembed/ort)
                          // are excluded, so their bumps do not force a re-embed.
// display (human form, NOT the key): {repo}/{file}@{revision}#d{dim}+c{spec_digest}+e{engine_digest}[/meta|/spec]

// queries: one vector, never chunked
let q = embedder.embed_query("rust jobs").await?;

// documents: always chunked — the only document API, one call per batch
let opts = embedder.default_chunk_options();   // ctx − special tokens, 64 overlap, 5 min
let rows = embedder.embed_batch_document_chunks(&texts, &opts).await?;
// single document: embed_batch_document_chunks(&[text], &opts)  (doc_ix == 0)
for r in &rows {
    // r.doc_ix -> ids[doc_ix]; r.chunk_ix; r.chunk.byte_start..byte_end; r.embedding
}
let seen: std::collections::HashSet<usize> = rows.iter().map(|r| r.doc_ix).collect();
let skipped = (0..texts.len()).filter(|ix| !seen.contains(ix));  // below min_tokens
```

Design:
- **prefixes are model config**, part of the `EmbeddingSpec`, applied by `embed_query` and the chunked
  document methods — no prefix logic at call sites
- **chunking is forced for documents**: tokenizer-exact, boundary-aware
  (paragraph → sentence → whitespace), with overlap and a no-tail-loss
  guarantee. Long-tail text is chunked, never silently truncated
- **`opts` is explicit** (transparent, per-call-site overridable);
  `default_chunk_options()` derives from the model's context window,
  `ChunkOptions::new(max_tokens)` is the manual escape hatch. Below
  `min_tokens` a document contributes no rows — the caller owns whether that
  becomes a status row, a query filter, or nothing
- **row batch**: `EmbeddedChunk { doc_ix, chunk_ix, chunk, embedding }`, ordered
  by `(doc_ix, chunk_ix)`; `doc_ix` is the index into the slice you passed, so
  ids stay positional and skipped documents are `(0..texts.len()) − seen`
- **inspection before embedding**: `token_count(text)` (full count, truncation
  off) and `model_max_tokens()` for callers that gate or size things themselves
- **storage helpers**: `packed_len`, `binarize` (1 bit/dim, LSB-first,
  hamming-ready) and `quantize_u8` (8 bits/dim). One packing contract shared by
  index build and query — see
  https://emschwartz.me/binary-vector-embeddings-are-so-cool/ (binary vectors:
  32× smaller, ~25× faster lookups, ~96% of float retrieval quality)
- inference runs on the blocking pool (`spawn_blocking`); the mutex is never
  held across `.await`. Same concurrency model as `Reranker`: one inference per
  handle (`fastembed` takes `&mut self`), `intra_threads` per session, and
  parallelism from instances — for latency-sensitive serving alongside bulk
  embedding, load **two instances** (query + bulk). That's capacity policy, so
  it stays a consumer decision
- `Embedder::fake(dim)` returns deterministic hash vectors for tests of
  embedding-adjacent logic (stores, ranking) without a model download
- **quantization** is `{None, Dynamic}` only. `Dynamic` means the artifact quantizes activations
  per run, so fastembed must embed a call in **one** ONNX run. `Static` is deliberately absent:
  fastembed treats every non-`Dynamic` mode identically (the mode never reaches the ONNX session),
  so `Static` was a no-op label, not a behaviour. Load **verifies** the spec against the artifact
  behaviourally: it embeds the probe text alone and then inside a batch; batch-variance must match
  `Dynamic`, else load fails (this is what catches a spec that forgot `.with_quantization`).
- **identity** (`embedder.identity()`): a `ModelIdentity` whose compact `id()` is keyed only on what
  can reshape the token stream — the exact model, the spec choices
  (output/pooling/quantization/prefixes), the stored width + MRL source, and the tokenizer version.
  The git revision, repo/file name, and execution crates (`fastembed`, `ort`) are **not**
  in `id()`. Identical bytes over the same pins reuse the same `id`; anything that can reshape the
  token stream yields a new `id` — the signal to re-embed. Store `id()` beside each vector.

## `rerank` usage

Cross-encoder reranking: stage 2 of hybrid search. Local ONNX ([`Reranker`](#reranker-local-onnx)) or
remote over HTTP ([`RerankApi`](#rerankapi-remote)) — same `RerankHit { index, score }` result, same
"raw score, threshold relatively" caveat.

### `Reranker` (local ONNX)

A cross-encoder: it scores a `(query, doc)` pair *together*, which neither BM25 nor a
bi-encoder embedding can do. Use it as the second stage — rerank a candidate list before a
final (more expensive) judge. Same pinned, content-verified fetch as the embedder.

```rust
use patterns::embed::{HubSpec, LoadOptions};
use patterns::rerank::{RerankHit, Reranker};

// a reranker is just its hub coordinates: repo + pinned commit + ONNX file.
let spec = HubSpec::new(
    "jinaai/jina-reranker-v1-turbo-en",
    "b8c14f4e723d9e0aab4732a7b7b93741eeeb77c2",
    "onnx/model.onnx",
)?;

let reranker = Reranker::load(
    LoadOptions::new(spec).with_intra_threads(4),
    &cache_dir,
).await?;

// rerank(query, docs, batch_size) -> Vec<RerankHit { index, score }>, sorted by score desc
let hits: Vec<RerankHit> = reranker.rerank("rust async runtime", &documents, None)?;
// hits[0].index -> documents[hits[0].index]
```

Design:
- **any cross-encoder ONNX works** — repo + pinned commit + file, standard HF layout
  (`input_ids` / `attention_mask` in, `logits` out, the four tokenizer files). No preset enum:
  `bge-reranker-*`, `jina-reranker-*`, `mxbai-rerank-*`, `gte-reranker-*`, or a fine-tune.
- **same fetch/verify as the embedder** (`hub::fetch`, keyed on `HubSpec`): revision pinned, bytes
  verified against the hub's own content hashes, never a fallback.
- **`rerank` offloads internally** — `spawn_blocking` around the ONNX run, so callers just `.await`.
  A handle runs **one inference at a time** (`fastembed`/`ort` take `&mut self`); `intra_threads`
  sets how many cores that single inference uses. Concurrent calls to the same handle only queue on
  its mutex — parallelism comes from handles, not tasks. Same model as `Embedder`.

  **One handle, 4 threads — inferences run one after another:**

  ```rust
  let reranker = Reranker::load(
      LoadOptions::new(spec).with_intra_threads(4),   // 4 cores per inference
      &cache,
  )
  .await?;

  for label in &company.labels {
      let hits = reranker.rerank(label, &docs, None).await?;   // sequential, one at a time
  }
  ```

  **Two handles, 2 threads each — two inferences at once:**

  ```rust
  let serving = Reranker::load(LoadOptions::new(spec.clone()).with_intra_threads(2), &cache).await?;
  let backfill = Reranker::load(LoadOptions::new(spec).with_intra_threads(2), &cache).await?;

  tokio::try_join!(
      async { serving.rerank(&query, &docs, None).await },
      async { backfill.rerank(&query, &bulk_docs, None).await },
  )?;
  ```

  Each handle is a full ONNX session (own arena): keep `intra_threads × handles ≈ cores`, and
  remember two handles ≈ two model copies in memory.
- **the score is raw** — a logit for `bge-reranker`, bounded for `jina` — *not* a calibrated
  probability. Bar it relative to the best (`score >= alpha * max`), or calibrate before using an
  absolute threshold.
- `Reranker::fake(|query, doc| score)` returns caller-supplied scores for tests, no download.

### `RerankApi` (remote)

The same stage over HTTP, for models too large to run in-process (Qwen3-Reranker 0.6B…8B on
DeepInfra). DeepInfra-native schema: `POST {base_url}/inference/{model}` with
`{"queries": [q], "documents": [...]}` → `{"scores": [...], "input_tokens": n}`. The caller owns
the config (base URL, key, model) — nothing is read from the environment.

```rust
use patterns::limits::ConcurrencyLimits;
use patterns::rerank_api::RerankApi;

let api = RerankApi::new(
    "https://api.deepinfra.com/v1",
    api_key,
    "Qwen/Qwen3-Reranker-0.6B",
    ConcurrencyLimits::default(),   // concurrency cap + per-call timeout
)?
.with_max_batch_size(200);          // documents per request; default 200

let outcome = api.rerank("rust async runtime", &documents).await?;
// outcome.hits         -> Vec<RerankHit { index, score }>, sorted by score desc
// outcome.input_tokens -> Some(billed tokens), summed over the batches
```

Notes:
- **batching is by document count, not text chunking** — `docs.chunks(max_batch_size)`, one request
  per slice, sequential, indices offset back into the caller's slice. A document is never split.
- **honours the provider's per-input cap** — `MAX_DOCUMENT_CHARS = 131 072`. A longer document is
  refused before any request is sent (`exceeds the provider limit`); pasted straight at the API the
  same input answers `HTTP 422` with the same number.
- **the bill comes back** — `input_tokens` is what the provider charges (measured: a 129 600-char
  document → 24 157 tokens, `$0.00024`). That count, not a char estimate, is the cost signal.
- `RerankApi::fake(|query, doc| score)` scores in-process, no HTTP — the same test seam as
  `Reranker::fake`, so a caller can test its pipeline against the real client type.
- **retries** cover 429/5xx/timeouts; other 4xx fail fast. One handle, one semaphore: clones share
  the concurrency cap, so pass one handle around.
- Only the DeepInfra-native schema is supported (model in the path, `queries`/`scores`); the
  Jina/Cohere/Voyage shape (`{model, query, documents}` → `results[]`) is out of scope.


## `embed_api` usage

Call any OpenAI-compatible `/embeddings` endpoint. The caller owns config
(base URL, key, model) — nothing is read from the environment.

```rust
use patterns::embed_api::EmbeddingApi;
use patterns::limits::ConcurrencyLimits;
use patterns::prefixes::Prefixes;

let prefixes = Prefixes::new(
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    "", // documents are embedded raw
);
// …or fetch them from the model instead (requires `.with_hf_home`):
//   .with_prefixes_from_hf("query", "document").await?

let api = EmbeddingApi::new(
    "https://api.deepinfra.com/v1/openai",
    api_key,
    "Qwen/Qwen3-Embedding-8B",
    ConcurrencyLimits::default(), // process-wide concurrency cap + per-call timeout
)?
.with_mrl_truncation(512)           // optional; default = model native dims
.with_hf_home(cache_dir)            // HF cache/auth — used by the tokenizer + prompts fetch
.with_prefixes(&prefixes)           // explicit; or `.with_prefixes_from_hf(...)` above
.with_max_tokens(32_768)            // model ctx window (card): https://huggingface.co/Qwen/Qwen3-Embedding-8B
                                    // — read "Context Length" from the card; for chunking
.with_tokenizer("Qwen/Qwen3-Embedding-8B")  // for chunking + `token_count`
.with_service_tier("flex")          // optional; omitted when unset
.with_max_batch_size(512);         // optional; default 256

// query: one vector, never chunked
let q = api.embed_query("first query").await?;

// documents: always chunked to the declared window, one batched call
let opts = api.default_chunk_options()?;   // ctx − special tokens, 64 overlap, 5 min
let rows = api.embed_documents(&["first text", "second text"], &opts).await?;
// rows: EmbeddedChunk { doc_ix, chunk_ix, chunk, embedding }, ordered by (doc_ix, chunk_ix)
```

Notes:
- `.with_mrl_truncation(n)` requests MRL truncation to `n` dims (`n >= 32`);
  without it the vector uses the model's native output dimensions. The
  `dimensions` field is omitted when unset. Truncated vectors are **not**
  renormalized — normalize downstream if you need unit length.
- Inputs are split into batches and issued with bounded concurrency; results
  come back in input order. Retries cover 429/5xx/timeouts; other 4xx fail fast.
- `embed_query` embeds **one** query (never chunked); `embed_documents` chunks
  each document to `opts`, applies the document prefix per chunk, and embeds all
  chunks across the batch in one call. Same document-always-chunked rule as the
  in-process `embed` backend.
- `.with_max_tokens(n)` declares the model's context window (read it from the
  model card: https://huggingface.co/Qwen/Qwen3-Embedding-8B → "Context Length:
  32k" — `config.json`/`tokenizer_config.json` fields like
  `max_position_embeddings`/`model_max_length` can exceed the real window).
  `.default_chunk_options()` derives `ChunkOptions` from it and errors until set.
- `.with_tokenizer(source)` enables `token_count(text).await` and is required by
  `embed_documents`. `source` is an HF repo id (only
  `tokenizer.json` is fetched; requires `.with_hf_home(path)` — cache
  `{path}/hub`, token file `{path}/token`) or a local `tokenizer.json` path
  (no `hf_home` needed). The client never reads `HF_HOME` from the environment.
  Lazy-loaded once and shared across clones; without it `token_count` errors.
- `.with_prefixes(&Prefixes)` sets the model's fixed query/document prefixes;
  `embed_query` prepends `query`, `embed_documents` prepends `document` to each
  chunk. Defaults to none (symmetric models). `Prefixes`
  lives in `patterns::prefixes` (re-exported as `patterns::embed::Prefixes`).
  For asymmetric open models this replaces a provider's native `input_type` —
  e.g. Qwen3-Embedding's `Instruct: <task>\nQuery:` query prefix.
- `.with_prefixes_from_hf(query_key, document_key).await?` fetches the two
  prompts from the model's `config_sentence_transformers.json` instead (requires
  `.with_hf_home`). Keys vary by model (`query`/`document`,
  `query`/`passage`, `retrieval.query`/`retrieval.passage`); it fails when the
  file, `prompts` map, or a key is missing — not every repo ships this file.
- Only the OpenAI-compatible schema is supported (DeepInfra, OpenAI, Together,
  SiliconFlow). Native Cohere/Voyage/Jina APIs are out of scope.

## `language` usage

```rust
use patterns::language::LanguageService;

let svc = LanguageService::new();   // all instances share one singleton detector
let is_english: anyhow::Result<bool> = svc.detect("Senior Rust developer, remote").await;
```

English with confidence > 0.5 counts as English. Examples that detect as
English: "the", "programming", "I love programming", long advert sentences
("Machine learning is a subset of artificial intelligence..."), and typos
don't derail it ("I love programing", "artificail inteligence"). Candidate languages are
narrowed to five (en, fr, de, es, pl) — a small, distinctive set keeps
detection confident on almost any input while avoiding the false-English
results of full 75-language mode; models preloaded.

Minimum text: single meaningful words already work ("the", "programming" →
English; "Bonjour", "Cześć" → not), typos don't derail detection, but a
sentence or more is the reliable zone — below ~2-3 words treat the result as
weak.

Languages verified in tests (correctly NOT detected as English): Polish,
Spanish, French, German, Italian, Dutch, Swedish, Russian, Japanese, Korean,
Hindi, Thai, Arabic, Hebrew, Turkish, Zulu.

## `llm` usage

Structured extraction over HTTP: any OpenAI-compatible endpoint
(`POST {base_url}/chat/completions`) taking the rendered prompt and returning
JSON. Entry point is `ChatLlm`: a cloneable handle holding base URL, API key,
model and a concurrency cap (`Arc<Semaphore>` — `Clone` + `Send` + `Sync`, no
locks). The cap only works if all callers share one handle. Limits are app
policy, passed at construction (env var reading stays in the consumer):

```rust
use patterns::limits::ConcurrencyLimits;
use patterns::llm::{ChatLlm, ResponseFormat};

let llm = ChatLlm::new(
    "https://api.deepseek.com/v1",         // base_url (behaviour-specific part included)
    "sk-...",                              // api_key — consumer reads the env
    "deepseek-v4-flash",                   // model id
    ConcurrencyLimits::default(),          // max_concurrent_calls + call_timeout
)
.with_max_text_len(4000)                   // prompt text cap, defaults to 4000
.with_max_tokens(1024)                     // optional answer cap
.with_response_format(ResponseFormat::JsonObject);   // default PromptOnly
```

Transient failures retry per `RetryPolicy::default()` (3 attempts, 250ms→2s);
override with `.with_retry_policy(..)`. A parse failure retries **once** with a
repair prompt before erroring.

The consumer defines the domain in one annotated struct: `#[derive(JsonSchema)]`
+ `#[schemars(description)]` for the output shape and per-field guidance, plus
`#[extract(template = "...", healthcheck = "...", healthcheck_context = "...")]`
for the prompt template, the healthcheck fixture, and the context that fixture
is rendered with.

```rust
use patterns::Extractable;

#[derive(Debug, serde::Deserialize, schemars::JsonSchema, Extractable)]
#[extract(
    template = "prompts/job_ad.md",
    healthcheck = "prompts/job_ad_healthcheck.md",
    healthcheck_context = "Backend roles at Acme; remote-friendly.",
)]
struct JobAd {
    #[schemars(description = "job title or role; if multiple listed, join them with ' + '")]
    title: String,
    #[schemars(description = "true if fully remote, false if location-restricted ('US only', 'onsite'); null if not mentioned")]
    remote: Option<bool>,
    #[schemars(description = "raw compensation snippet, e.g. '$150k-$175k' or 'EUR 80k-100k'")]
    salary: Option<String>,
    #[schemars(description = "tech/stack keywords")]
    tags: Vec<String>,
}
```

- `#[schemars(description = ...)]` per field — lands in the JSON schema rendered
  into the prompt and steers the LLM. Describe meaning, nullability rules,
  format examples. `Option<T>` fields render as nullable and serde accepts
  `null` *or* omission.
- `#[extract(template = "...")]` — the strongly typed askama template; exactly
  `{{ schema }}`, `{{ text }}`, `{{ prompt_context }}` are available (anything
  else is a compile error). `render_prompt` is generated from it.
- `#[extract(healthcheck = "...")]` — path to the markdown fixture, resolved
  by askama from the same configured dirs as `template` (no placeholders, so it
  renders to its literal content); generates `healthcheck_text`.
- `#[extract(healthcheck_context = "...")]` — required context the fixture is
  rendered with (mirrors the real call's `prompt_context`); generates
  `healthcheck_context`. Use `""` when the questions do not use the context.

`templates/prompts/job_ad.md`:

```md
You extract structured data from job postings.
Return ONLY valid JSON with no markdown and no explanation.

JSON schema:
{{ schema }}

Additional context:
{{ prompt_context }}

Post:
{{ text }}
```

The only hand-written piece is the semantic `verify` (picked up by name):

```rust
impl JobAd {
    // semantic smoke test on the known healthcheck text — proves the model
    // understands the task, not just that it emits schema-valid JSON
    fn verify(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.title.to_lowercase().contains("rust"), "bad title");
        anyhow::ensure!(self.remote == Some(true), "remote not detected");
        Ok(())
    }
}
```

Then:

```rust
let job: JobAd = llm
    .extract(&posting_text, "prefer EU-based roles".into())
    .await?;
// JobAd { title: "Senior Rust Developer", remote: Some(true),
//         salary: Some("EUR 80k-100k".into()), tags: ["rust", "backend"] }
```

Extraction is strongly typed: the LLM's raw JSON is deserialized straight
into `T` via serde — unknown/missing/wrong-typed fields fail parsing and
trigger the repair retry below. You never touch untyped JSON yourself.

## Healthcheck as a batch gate

`ChatLlm::verify::<T>()` runs the **whole pipeline** (prompt → HTTP call →
parse) on `T::healthcheck_text()` — a fixture with a known-correct answer —
and asserts `T::verify()` on the result. It validates the *system*, not the
data: prompt wording regressions, model swaps/fallbacks, JSON-mode breakage,
parse drift, auth degradation.

Call it **once per batch, before the pass** — never per item (it costs one
full LLM round-trip and proves nothing new per row). Standard consumer
pattern:

```rust
// at batch start; on failure skip the batch and retry next tick
llm.verify::<JobAd>().await?;
for item in items {
    let out: JobAd = llm.extract(&item.text, ctx).await?;
    ...
}
```

A failing healthcheck is a loud tripwire *before* a batch burns — a broken
pipeline otherwise surfaces as silent parse failures (or worse, silently
wrong rows) across every item in the run.

## `systemone` usage

One bounded HTTP client for the TypeSafe SystemOne (Jev) protocol
(`POST {base_url}/v1/systemone`). Backends differ only by base URL — direct
(`https://api.typesafe.ai`) or OpenRouter (`https://openrouter.ai/api`); the
path is fixed internally. Entry point is `SharedSystemOne`: a cloneable handle
holding the base URL, API key, model and `ConcurrencyLimits`, with a
process-wide concurrency cap and a per-call timeout. Transient failures
(429/5xx, timeouts, transport errors) are retried per a configurable
`RetryPolicy` (default 3 attempts, 250ms exponential backoff capped at 2s).
The caller supplies base URL/API key/model — the client
never reads the environment.

Same shape as `llm`: the consumer owns the domain, the questions and the
validation. The difference is the transport — instead of a prompt template and
a CLI, SystemOne takes a `state` plus a typed question set and returns one
answer per question id.

`#[derive(SystemOne)]` makes the annotated struct the source of truth — the
same role `#[derive(JsonSchema)]` + `#[schemars(description)]` play for
`llm`. Field attributes declare each question; `#[systemone(template =
"...")]` binds the input template (askama, `{{ text }}` + `{{ prompt_context }}`
only); the derive emits `questions()` + `render_state`, so the questions and
the template cannot drift apart. `#[systemone(healthcheck = "...",
healthcheck_context = "...")]` (both required) emits the batch-gate
`Evaluatable` impl: the fixture markdown plus the context it is rendered with,
so the healthcheck exercises every question (use `""` when no context is
needed).

```rust
use patterns::SystemOne;
use patterns::limits::ConcurrencyLimits;
use patterns::systemone::{Choice, Noul, Questions, Score, SharedSystemOne};

let client = SharedSystemOne::new(
    "https://api.typesafe.ai".into(),
    api_key,
    "jev-latest".into(),
    ConcurrencyLimits::default(),
);

// 1. domain: one annotated struct -> `Questions` impl + `render_state`.
#[derive(SystemOne, Debug, serde::Deserialize)]
#[systemone(
    template = "job_input.md",
    healthcheck = "job_healthcheck.md",
)]
struct JobAssessment {
    #[noul("Is the role fully remote, with no onsite or region restriction? Judge only from the job posting in the input.")]
    is_remote: Noul,

    #[choice("Which seniority level does the posting target?",
        junior  = "0-2 years, mentored work",
        mid     = "3-5 years, works independently",
        senior  = "6+ years, leads work and reviews others",
        staff   = "org-wide technical leadership",
        unknown = "not stated or genuinely ambiguous")]
    seniority: Choice,

    #[score("How strong is the match for a senior Rust/backend engineer?",
        "Poor", "Weak", "Fair", "Strong", "Excellent")]
    match_score: Score,

    #[noul("Does the posting contain a red flag (unpaid trial, vague comp, 'rockstar/ninja' culture)?")]
    red_flags: Noul,
}

// 2. evaluate: `evaluate_text` renders the state from the template declared
//    above (`{{ text }}` + `{{ prompt_context }}`) and sends it. Use
//    `evaluate` directly to pass an already-built state.
let assessment = client.evaluate_text::<JobAssessment>(&posting_text, &context).await?;
// assessment.is_remote.noul       -> P(remote), e.g. 0.94
// assessment.seniority.choice     -> "senior", .confidence
// assessment.match_score.expected() -> 3.4; .argmax_level() -> 4
// assessment.red_flags.noul       -> P(red flag)
```

`job_input.md` (resolved against your own `askama.toml` dirs):

```md
Job posting:
{{ text }}

Additional context:
{{ prompt_context }}
```

Questions are **independent and evaluated in parallel** — none sees another's
answer, so don't chain them. Each question carries free-form `instructions`
(any `serde_json::Value`: string, object or array) plus structured `criteria`
(options/levels) — criteria go over the wire as data, not baked into the
instructions text.

Answers map straight onto the response `answers` object, keyed by id:
- `noul` → `Noul { noul }` (probability of yes)
- `choice` → `Choice { choice, confidence, probabilities }` (argmax +
  confidence — **not** `P(option)`)
- `score` → `Score { confidence, probabilities }`; `expected()` gives the
  probability-weighted position, `argmax_level()` the highest-probability
  level index. The wire `score`/`legend` are derived and not stored.

Unknown response fields (`model`, `usage`, `legend`, and `score`'s derived
`score` value) are ignored; on parse failure the raw `answers` JSON is
included in the error context.

### Healthcheck as a batch gate

Same pattern as `ChatLlm::verify::<T>()`. The `healthcheck = "..."`
container attribute generates the `Evaluatable` impl; you write only the
semantic `verify` as an inherent method (picked up by name). The gate renders
the fixture through the **real** template and reuses the **real** questions —
call it **once per batch, before the pass** (never per item):

```rust
impl JobAssessment {
    // semantic smoke test on the known fixture — proves the model understands
    // the task, not just that it emits parseable JSON
    fn verify(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.is_remote.noul > 0.5, "remote not detected");
        anyhow::ensure!(self.seniority.choice == "senior", "wrong seniority");
        Ok(())
    }
}

client.verify::<JobAssessment>().await?;   // skip the batch on failure
```

License: MIT.
