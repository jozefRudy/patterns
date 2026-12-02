//! Live `DeepInfra` checks for [`patterns::rerank_api`].
//!
//! Ignored by default — run explicitly with a key in the environment:
//!
//! ```text
//! DEEPINFRA_API_KEY=... cargo test --test rerank_api -- --ignored
//! ```
//!
//! Everything here talks to the real service: ranking quality, the reported token
//! bill, and the per-document character limit the provider enforces.

use patterns::limits::ConcurrencyLimits;
use patterns::rerank::RerankHit;
use patterns::rerank_api::{MAX_DOCUMENT_CHARS, RerankApi};

const BASE_URL: &str = "https://api.deepinfra.com/v1";
const MODEL: &str = "Qwen/Qwen3-Reranker-0.6B";

fn key() -> String {
    std::env::var("DEEPINFRA_API_KEY").expect("DEEPINFRA_API_KEY must hold a DeepInfra key")
}

fn client() -> RerankApi {
    RerankApi::new(BASE_URL, key(), MODEL, ConcurrencyLimits::default())
        .expect("rerank client builds")
}

#[tokio::test]
#[ignore = "live: needs DEEPINFRA_API_KEY"]
async fn ranks_the_relevant_document_first() {
    let outcome = client()
        .rerank(
            "rust programming language",
            &["banana bread recipe with walnuts", "lifetimes in rust"],
        )
        .await
        .expect("rerank succeeds");

    let best: Option<&RerankHit> = outcome.hits.first();
    assert_eq!(
        best.map(|hit| hit.index),
        Some(1),
        "relevant document ranks first, got {:?}",
        outcome.hits
    );
    assert!(
        outcome.input_tokens.is_some_and(|tokens| tokens > 0),
        "provider reports billed tokens: {:?}",
        outcome.input_tokens
    );
}

#[tokio::test]
#[ignore = "live: needs DEEPINFRA_API_KEY"]
async fn refuses_a_document_over_the_provider_limit() {
    let oversized = "lorem ipsum ".repeat(MAX_DOCUMENT_CHARS / 4);
    assert!(
        oversized.len() > MAX_DOCUMENT_CHARS,
        "test input is oversized"
    );

    let error = client()
        .rerank("rust programming language", &[oversized])
        .await
        .expect_err("an oversized document must be refused before sending");
    assert!(
        error.to_string().contains("exceeds the provider limit"),
        "unexpected error: {error}"
    );
}
