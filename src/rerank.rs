//! Cross-encoder reranking: local ONNX ([`Reranker`], `embed` feature) and a
//! remote gateway ([`crate::rerank_api::RerankApi`]).
//!
//! Stage 2 of hybrid search: scores `(query, doc)` pairs jointly, which neither
//! BM25 nor the bi-encoder embedding can do. The score is a raw model score
//! (often a logit, remote backends included), not a calibrated probability -
//! threshold it relatively, or calibrate before using it as an absolute decision.

#[cfg(feature = "embed")]
mod local;

#[cfg(feature = "embed")]
pub use local::Reranker;

/// One `(query, doc)` relevance score. `index` refers to the input slice order;
/// results are sorted by score, descending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankHit {
    /// Position of the scored document in the caller's input slice.
    pub index: usize,
    /// Raw model score; higher is more relevant.
    pub score: f32,
}
