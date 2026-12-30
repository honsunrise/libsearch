//! Native Shell (`nshm`) multi-engine local and remote hybrid search module.
//!
//! `nsh-search` re-exports the pure-Rust [`libsearch`] library and wraps it with Native Shell
//! capability enforcement (`capabilities.fs.read`, `capabilities.fs.write`,
//! `capabilities.network`, and `capabilities.application`) plus JS/TSX bindings exported under
//! `"nsh-search"`.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(feature = "nsh")]
pub mod nsh_api;

pub use libsearch::{
    AnalyzedToken, DocumentInput, EngineInfo, FacetCount, FuseRankingsOptions, FusedCandidate, FusionConfig,
    FusionStrategy, HighlightSpan, HybridSearchOptions, IndexOptions, IndexStats,
    MULTILINGUAL_TOKENIZER_NAME, MeilisearchConfig, MeilisearchSearchOptions, QdrantConfig, QdrantPoint,
    QdrantSearchOptions, RankedItem, RemoteHealth, RemoteHybridOptions, RemoteTaskInfo, Result,
    SearchEngineKind, SearchError, SearchFilter, SearchHit, SearchIndex, SearchMode, SearchOptions,
    SearchResponse, SnippetInfo, StoredDocument, VectorConfig, VectorMetadata, VectorMetric,
    VectorSearchMode, VectorSearchOptions, VectorStore, analyze_text, engine_info, facet_matches_prefix,
    fuse_rankings, hybrid_fuse_responses, is_cjk_char, normalize_facet_path,
};
#[cfg(feature = "remote")]
pub use libsearch::{MeilisearchClient, QdrantClient, RemoteSearch, hybrid_fuse_remote};
#[cfg(feature = "tantivy")]
pub use libsearch::{
    MultilingualCjkTokenStream, MultilingualCjkTokenizer, SearchFields, build_multilingual_analyzer,
    build_schema,
};
#[cfg(all(feature = "nsh", feature = "remote"))]
pub use nsh_api::{
    MeilisearchClient as NshMeilisearchClient, QdrantClient as NshQdrantClient, authorize_network_url,
};
#[cfg(feature = "nsh")]
pub use nsh_api::{
    SearchIndex as NshSearchIndex, SearchModule, authorize_disk_path, authorize_memory_access,
};

/// Native Shell (`nshm`) entry point exporting `engineInfo`, `fuseRankings`, `SearchIndex`,
/// and (when `remote` is enabled) `MeilisearchClient` and `QdrantClient` under `"nsh-search"`.
#[cfg(feature = "nsh")]
#[nsh_core::element::native_module("nsh-search")]
fn native(registry: &mut nsh_core::element::Registry) {
    registry
        .module::<nsh_api::SearchModule>()
        .class::<nsh_api::SearchIndex>();
    #[cfg(feature = "remote")]
    {
        registry
            .class::<nsh_api::MeilisearchClient>()
            .class::<nsh_api::QdrantClient>();
    }
}
