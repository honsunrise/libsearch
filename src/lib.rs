//! Pure-Rust multi-engine embedded and remote hybrid search library.
//!
//! `libsearch` provides a unified search and hybrid fusion API across:
//! - **Embedded local full-text engines**:
//!   - `tantivy` (feature `tantivy`): Tantivy BM25 inverted index with multilingual CJK tokenization,
//!     facets, and `SnippetGenerator` highlights.
//!   - `sqliteFts5` (feature `sqlite-fts5`): Bundled SQLite FTS5 virtual tables with BM25 ranking,
//!     transactional commits, and zero external SQLite dependencies.
//!   - `memoryBm25` (always available, zero extra engine deps): Lightweight pure-Rust Okapi BM25
//!     inverted index with optional atomic JSON snapshot persistence (`memory_index.json`).
//! - **Persistent dense vector engine (`hnsw` + `exact`)**: Pure-Rust HNSW approximate and exact
//!   nearest-neighbor search (`cosine`, `dot`, `l2`) with predicate filtering and CRC32-verified
//!   atomic persistence (`vectors.bin`), paired seamlessly with all three local full-text engines.
//! - **Remote HTTP engines** (feature `remote`): Pure-Rust rustls HTTP clients for Meilisearch and
//!   Qdrant plus cross-engine RRF / weighted linear hybrid fusion (`RemoteSearch` / `hybrid_fuse_remote`).

#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod engine;
pub mod error;
pub mod fusion;
pub mod index;
#[cfg(feature = "remote")]
pub mod remote;
pub mod schema;
pub mod tokenizer;
pub mod types;
pub mod vector;

pub use crate::error::{Result, SearchError};
pub use crate::fusion::{
    FuseRankingsOptions, FusedCandidate, FusionConfig, RankedItem, fuse_rankings, hybrid_fuse_responses,
};
pub use crate::index::{SearchIndex, engine_info};
#[cfg(feature = "remote")]
pub use crate::remote::{MeilisearchClient, QdrantClient, RemoteSearch, hybrid_fuse_remote};
#[cfg(feature = "tantivy")]
pub use crate::schema::{SearchFields, build_schema};
pub use crate::schema::{facet_matches_prefix, normalize_facet_path};
pub use crate::tokenizer::{AnalyzedToken, MULTILINGUAL_TOKENIZER_NAME, analyze_text, is_cjk_char};
#[cfg(feature = "tantivy")]
pub use crate::tokenizer::{
    MultilingualCjkTokenStream, MultilingualCjkTokenizer, build_multilingual_analyzer,
};
pub use crate::types::{
    DocumentInput, EngineInfo, FacetCount, FusionStrategy, HighlightSpan, HybridSearchOptions, IndexOptions,
    IndexStats, MeilisearchConfig, MeilisearchSearchOptions, QdrantConfig, QdrantPoint, QdrantSearchOptions,
    RemoteHealth, RemoteHybridOptions, RemoteTaskInfo, SearchEngineKind, SearchFilter, SearchHit, SearchMode,
    SearchOptions, SearchResponse, SnippetInfo, StoredDocument, VectorMetric, VectorSearchMode,
    VectorSearchOptions,
};
pub use crate::vector::{VectorConfig, VectorMetadata, VectorStore};
