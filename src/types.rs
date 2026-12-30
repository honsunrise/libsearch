//! Public data models, configuration options, and search result payloads.

#![forbid(unsafe_code)]

#[cfg(feature = "nsh")]
use nsh_core::element::{JsObject, PropEnum};
use serde::{Deserialize, Serialize};

/// Embedded local full-text search engine backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[cfg_attr(feature = "nsh", derive(PropEnum))]
pub enum SearchEngineKind {
    /// Tantivy BM25 inverted index with multilingual CJK tokenization, facets, and snippets.
    Tantivy,
    /// Embedded SQLite FTS5 virtual table with BM25 ranking and transactional disk persistence.
    SqliteFts5,
    /// Zero-dependency pure-Rust in-memory Okapi BM25 inverted index with optional JSON snapshot persistence.
    MemoryBm25,
}

impl SearchEngineKind {
    /// Returns the canonical camelCase identifier matching JS/JSON serialization.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tantivy => "tantivy",
            Self::SqliteFts5 => "sqliteFts5",
            Self::MemoryBm25 => "memoryBm25",
        }
    }

    /// Returns the highest-priority local engine compiled into this build.
    pub fn default_compiled() -> Self {
        #[cfg(feature = "tantivy")]
        {
            Self::Tantivy
        }
        #[cfg(all(not(feature = "tantivy"), feature = "sqlite-fts5"))]
        {
            Self::SqliteFts5
        }
        #[cfg(all(not(feature = "tantivy"), not(feature = "sqlite-fts5")))]
        {
            Self::MemoryBm25
        }
    }
}

impl Default for SearchEngineKind {
    fn default() -> Self {
        Self::default_compiled()
    }
}

/// Similarity / distance metric used by the dense vector index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "nsh", derive(PropEnum))]
pub enum VectorMetric {
    /// Cosine similarity in `[-1.0, 1.0]` (higher is more similar).
    #[default]
    Cosine,
    /// Raw inner (dot) product (higher is more similar).
    Dot,
    /// Negative squared Euclidean distance converted to `1.0 / (1.0 + d_sq)` similarity score.
    L2,
}

impl VectorMetric {
    /// Encodes the metric as a stable binary format tag.
    pub(crate) fn to_tag(self) -> u32 {
        match self {
            Self::Cosine => 1,
            Self::Dot => 2,
            Self::L2 => 3,
        }
    }

    /// Decodes the metric from a binary format tag.
    pub(crate) fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            1 => Some(Self::Cosine),
            2 => Some(Self::Dot),
            3 => Some(Self::L2),
            _ => None,
        }
    }
}

/// Strategy used to merge lexical BM25 rankings with dense vector rankings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "nsh", derive(PropEnum))]
pub enum FusionStrategy {
    /// Reciprocal Rank Fusion (`lexicalWeight / (k + r_lex) + vectorWeight / (k + r_vec)`).
    #[default]
    Rrf,
    /// Weighted linear combination of min-max normalized lexical and vector scores.
    Linear,
}

/// Lexical full-text query mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "nsh", derive(PropEnum))]
pub enum SearchMode {
    /// Standard boolean query grammar (`+`/`-`/`AND`/`OR`, phrases, field prefixes, CJK/English).
    #[default]
    Standard,
    /// Fuzzy Levenshtein edit-distance matching across tokenized query terms.
    Fuzzy,
    /// Strict contiguous phrase matching across title and body.
    Phrase,
    /// Prefix / autocomplete matching against indexed terms.
    Prefix,
}

/// Dense vector nearest-neighbor execution strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "nsh", derive(PropEnum))]
pub enum VectorSearchMode {
    /// Automatically chooses exact flat scan for small corpora and HNSW for larger corpora.
    #[default]
    Auto,
    /// Forces HNSW approximate nearest-neighbor graph traversal.
    Hnsw,
    /// Forces exact brute-force scan over all eligible vectors.
    Exact,
}

/// Configuration options accepted when opening or creating a local search index.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct IndexOptions {
    /// Local full-text engine backend (`"tantivy"`, `"sqliteFts5"`, or `"memoryBm25"`).
    ///
    /// Defaults to `"tantivy"` when the `tantivy` feature is enabled (auto-detected when reopening
    /// an existing on-disk directory).
    pub engine: Option<SearchEngineKind>,
    /// Open an existing on-disk index in read-only mode (requires only `capabilities.fs.read`).
    pub read_only: Option<bool>,
    /// Create the directory and initialize an empty index if none exists (default `true` for writable opens).
    pub create_if_missing: Option<bool>,
    /// Tantivy `IndexWriter` heap budget in bytes (default `32 MiB`, minimum `15 MiB`).
    pub writer_heap_bytes: Option<u64>,
    /// Fixed embedding dimension enforced on vector inserts and queries (inferred from first vector if omitted).
    pub vector_dimension: Option<u32>,
    /// Dense vector similarity metric (default `"cosine"`).
    pub vector_metric: Option<VectorMetric>,
    /// Automatically L2-normalize vectors on insert and query (default `true` for cosine, `false` otherwise).
    pub normalize_vectors: Option<bool>,
    /// Maximum bidirectional neighbors per node in HNSW upper layers (default `16`).
    pub hnsw_m: Option<u32>,
    /// Dynamic candidate list size during HNSW graph construction (default `100`).
    pub hnsw_ef_construction: Option<u32>,
    /// Default dynamic candidate list size during HNSW search (default `64`).
    pub hnsw_ef_search: Option<u32>,
}

/// Document payload accepted by `upsert` and `upsertBatch`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct DocumentInput {
    /// Unique external document identifier (used for idempotent upsert and delete).
    pub id: String,
    /// Document title (indexed with multilingual CJK + English analyzer and boosted above body).
    pub title: String,
    /// Primary searchable text body (indexed with multilingual CJK + English analyzer).
    pub body: String,
    /// Exact categorical tags for filtering and retrieval.
    pub tags: Option<Vec<String>>,
    /// Hierarchical category facet path (e.g. `"/docs/rust"` or `"docs/rust"`).
    pub category: Option<String>,
    /// Unix timestamp (seconds or milliseconds, application-defined) stored as a fast indexed `i64`.
    pub timestamp: Option<i64>,
    /// Optional arbitrary JSON object/value string stored alongside the document.
    pub metadata_json: Option<String>,
    /// Optional dense embedding vector associated with this document.
    pub vector: Option<Vec<f32>>,
}

/// Stored document returned in search hits and `get(id)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct StoredDocument {
    /// Unique external document identifier.
    pub id: String,
    /// Document title.
    pub title: String,
    /// Document body.
    pub body: String,
    /// Document tags.
    pub tags: Vec<String>,
    /// Normalized hierarchical facet path (leading `'/'`), if present.
    pub category: Option<String>,
    /// Indexed `i64` timestamp, if present.
    pub timestamp: Option<i64>,
    /// Stored raw JSON metadata string, if present.
    pub metadata_json: Option<String>,
    /// Whether this document currently has an associated dense vector.
    pub has_vector: bool,
    /// Dimension of the associated dense vector, if present.
    pub vector_dimension: Option<u32>,
}

/// Structured filter applied to lexical, vector, and hybrid searches.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct SearchFilter {
    /// Require documents to contain all specified tags.
    pub tags: Option<Vec<String>>,
    /// Require documents whose category facet starts with this hierarchical prefix (e.g. `"/docs"`).
    pub category_prefix: Option<String>,
    /// Inclusive lower bound for `timestamp`.
    pub timestamp_min: Option<i64>,
    /// Inclusive upper bound for `timestamp`.
    pub timestamp_max: Option<i64>,
}

/// Highlighted range within a snippet fragment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct HighlightSpan {
    /// Start byte offset within `SnippetInfo.fragment`.
    pub start: u32,
    /// Exclusive end byte offset within `SnippetInfo.fragment`.
    pub end: u32,
    /// Matched substring extracted from `fragment[start..end]`.
    pub text: String,
}

/// Highlighted snippet generated from matching document text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct SnippetInfo {
    /// HTML-escaped snippet with `<b>...</b>` highlight tags.
    pub html: String,
    /// Plain-text snippet fragment.
    pub fragment: String,
    /// Coalesced highlight byte spans and matched text within `fragment`.
    pub highlights: Vec<HighlightSpan>,
}

/// Options accepted by full-text `search(query, options?)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct SearchOptions {
    /// Maximum hits to return (default `10`).
    pub limit: Option<u32>,
    /// Pagination offset (default `0`).
    pub offset: Option<u32>,
    /// Lexical query mode (default `"standard"`).
    pub mode: Option<SearchMode>,
    /// Maximum Levenshtein edit distance in `"fuzzy"` mode (`0..=2`, default `1`).
    pub fuzzy_distance: Option<u16>,
    /// Count adjacent character transpositions as distance 1 in `"fuzzy"` mode (default `true`).
    pub fuzzy_transposition: Option<bool>,
    /// Structured metadata, facet, tag, and timestamp filter.
    pub filter: Option<SearchFilter>,
    /// Hierarchical facet prefix to aggregate counts under (e.g. `"/"` or `"/docs"`).
    pub facet_prefix: Option<String>,
    /// Whether to compute highlighted snippets (default `true`).
    pub include_snippets: Option<bool>,
    /// Maximum snippet fragment length in characters (default `160`).
    pub snippet_max_chars: Option<u32>,
}

/// Options accepted by dense `vectorSearch(vector, options?)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct VectorSearchOptions {
    /// Maximum nearest neighbors to return (default `10`).
    pub limit: Option<u32>,
    /// Structured filter applied during vector retrieval.
    pub filter: Option<SearchFilter>,
    /// Vector search execution strategy (default `"auto"`).
    pub mode: Option<VectorSearchMode>,
    /// Dynamic search beam width for HNSW traversal (overrides index default).
    pub ef_search: Option<u32>,
}

/// Options accepted by `hybridSearch(query, vector, options?)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct HybridSearchOptions {
    /// Maximum fused hits to return (default `10`).
    pub limit: Option<u32>,
    /// Candidate pool size retrieved from each engine prior to fusion (default `max(limit * 4, 40)`).
    pub candidate_limit: Option<u32>,
    /// Fusion algorithm (`"rrf"` or `"linear"`, default `"rrf"`).
    pub fusion: Option<FusionStrategy>,
    /// RRF damping constant `k` (default `60.0`).
    pub rrf_k: Option<f64>,
    /// Weight applied to lexical BM25 contribution (default `1.0` for RRF, `0.5` for linear).
    pub lexical_weight: Option<f64>,
    /// Weight applied to dense vector contribution (default `1.0` for RRF, `0.5` for linear).
    pub vector_weight: Option<f64>,
    /// Lexical query mode (default `"standard"`).
    pub lexical_mode: Option<SearchMode>,
    /// Maximum Levenshtein edit distance when `lexicalMode` is `"fuzzy"` (`0..=2`, default `1`).
    pub fuzzy_distance: Option<u16>,
    /// Vector search execution strategy (default `"auto"`).
    pub vector_mode: Option<VectorSearchMode>,
    /// Dynamic HNSW beam width override.
    pub ef_search: Option<u32>,
    /// Structured filter applied consistently to both lexical and vector retrievals.
    pub filter: Option<SearchFilter>,
    /// Hierarchical facet prefix to aggregate counts under.
    pub facet_prefix: Option<String>,
    /// Whether to compute highlighted lexical snippets (default `true`).
    pub include_snippets: Option<bool>,
    /// Maximum snippet fragment length in characters (default `160`).
    pub snippet_max_chars: Option<u32>,
}

/// Single ranked search hit returned by local or remote lexical, vector, or hybrid search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct SearchHit {
    /// External document identifier.
    pub id: String,
    /// Unified ranking score (higher is better).
    pub score: f64,
    /// Raw lexical BM25 / ranking score when this document matched lexically.
    pub lexical_score: Option<f64>,
    /// Raw vector similarity score when this document matched densely.
    pub vector_score: Option<f64>,
    /// Highlighted snippet when lexical matching and snippets are enabled.
    pub snippet: Option<SnippetInfo>,
    /// Full stored document payload.
    pub document: StoredDocument,
}

/// Facet bucket count returned alongside search results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct FacetCount {
    /// Facet path (e.g. `"/docs/rust"`).
    pub path: String,
    /// Number of matching documents under this facet path.
    pub count: u64,
}

/// Full response returned by local and remote lexical, vector, and hybrid search calls.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct SearchResponse {
    /// Ranked search hits.
    pub hits: Vec<SearchHit>,
    /// Total number of matching documents before pagination limit.
    pub total_hits: u64,
    /// Aggregated facet counts when requested.
    pub facets: Vec<FacetCount>,
    /// Wall-clock search execution time in milliseconds.
    pub took_ms: f64,
}

/// Diagnostic and storage statistics for an open local search index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct IndexStats {
    /// Active local full-text engine backend.
    pub engine: SearchEngineKind,
    /// Total committed documents in the full-text backend.
    pub document_count: u64,
    /// Total active dense vectors stored in the vector index.
    pub vector_count: u64,
    /// Configured or inferred vector dimension, if any vectors exist or a dimension was configured.
    pub vector_dimension: Option<u32>,
    /// Active dense vector similarity metric.
    pub vector_metric: VectorMetric,
    /// Number of active index segments (or partitions).
    pub segment_count: u32,
    /// Total on-disk size in bytes across the index directory (0 for in-memory indexes).
    pub disk_bytes: u64,
    /// Whether this index is persisted to disk.
    pub is_persistent: bool,
    /// Whether this index handle was opened in read-only mode.
    pub read_only: bool,
    /// Number of HNSW graph layers currently present.
    pub hnsw_layers: u32,
}

/// Metadata describing compiled local and remote engines in `libsearch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct EngineInfo {
    /// Engine crate name (`"libsearch"`).
    pub name: String,
    /// Engine crate version.
    pub version: String,
    /// Default local full-text engine for this build.
    pub default_engine: SearchEngineKind,
    /// Compiled local full-text engines (e.g. `["tantivy", "sqliteFts5", "memoryBm25"]`).
    pub local_engines: Vec<String>,
    /// Compiled remote HTTP search/vector engines (e.g. `["meilisearch", "qdrant"]`).
    pub remote_engines: Vec<String>,
    /// Built-in default tokenizer identifier.
    pub tokenizer: String,
    /// Dense vector backend description.
    pub vector_index: String,
    /// Whether zero-dictionary multilingual CJK segmentation is built in.
    pub cjk_support: bool,
}

/// Connection configuration for a remote Meilisearch HTTP endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct MeilisearchConfig {
    /// Base HTTP(S) URL of the Meilisearch server (e.g. `"http://127.0.0.1:7700"`).
    pub base_url: String,
    /// Optional Bearer API key sent via `Authorization: Bearer <apiKey>`.
    pub api_key: Option<String>,
    /// Target Meilisearch index UID.
    pub index_uid: String,
    /// Request timeout in milliseconds (default `15000`).
    pub timeout_ms: Option<u64>,
}

/// Query options for `MeilisearchClient::search`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct MeilisearchSearchOptions {
    /// Maximum hits to return (default `10`).
    pub limit: Option<u32>,
    /// Pagination offset (default `0`).
    pub offset: Option<u32>,
    /// Meilisearch filter expression string (e.g. `category = "/docs"`).
    pub filter: Option<String>,
    /// Facet attribute names to aggregate (`facets` parameter).
    pub facets: Option<Vec<String>>,
    /// Attributes to highlight (`attributesToHighlight`).
    pub attributes_to_highlight: Option<Vec<String>>,
    /// Attributes to crop (`attributesToCrop`).
    pub attributes_to_crop: Option<Vec<String>>,
    /// Crop length in words (`cropLength`).
    pub crop_length: Option<u32>,
    /// Optional Meilisearch hybrid embedder name.
    pub hybrid_embedder: Option<String>,
    /// Optional semantic ratio in `[0.0, 1.0]` for Meilisearch hybrid search.
    pub hybrid_semantic_ratio: Option<f64>,
}

/// Connection configuration for a remote Qdrant HTTP endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct QdrantConfig {
    /// Base HTTP(S) URL of the Qdrant server (e.g. `"http://127.0.0.1:6333"`).
    pub base_url: String,
    /// Optional Qdrant API key sent via `api-key: <apiKey>`.
    pub api_key: Option<String>,
    /// Target Qdrant collection name.
    pub collection: String,
    /// Request timeout in milliseconds (default `15000`).
    pub timeout_ms: Option<u64>,
    /// Optional explicit collection distance metric (avoids probing `GET /collections/:name` on search).
    #[serde(default)]
    pub metric: Option<VectorMetric>,
}

/// Dense vector point with structured payload for Qdrant upserts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct QdrantPoint {
    /// Unique point identifier (unsigned integer string or UUID).
    pub id: String,
    /// Dense vector coordinates.
    pub vector: Vec<f32>,
    /// Optional document title stored in Qdrant payload.
    pub title: Option<String>,
    /// Optional document body stored in Qdrant payload.
    pub body: Option<String>,
    /// Optional tags stored in Qdrant payload.
    pub tags: Option<Vec<String>>,
    /// Optional hierarchical category path stored in Qdrant payload.
    pub category: Option<String>,
    /// Optional `i64` timestamp stored in Qdrant payload.
    pub timestamp: Option<i64>,
    /// Optional raw JSON metadata stored in Qdrant payload.
    pub metadata_json: Option<String>,
}

/// Query options for `QdrantClient::search`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct QdrantSearchOptions {
    /// Maximum nearest neighbors to return (default `10`).
    pub top_k: Option<u32>,
    /// Optional Qdrant filter object serialized as a JSON string.
    pub filter_json: Option<String>,
    /// Minimum similarity score threshold.
    pub score_threshold: Option<f64>,
    /// Whether to return point payloads (default `true`).
    pub with_payload: Option<bool>,
}

/// Health check result returned by remote search/vector engines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct RemoteHealth {
    /// Whether the remote engine reported healthy status.
    pub ok: bool,
    /// Engine-reported status text (e.g. `"available"`, `"ok"`).
    pub status: String,
    /// Remote engine identifier (`"meilisearch"` or `"qdrant"`).
    pub engine: String,
}

/// Acknowledgement returned by remote write operations (upsert/delete).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct RemoteTaskInfo {
    /// Whether the remote server accepted the mutation.
    pub accepted: bool,
    /// Remote task or operation identifier, if reported by the server.
    pub task_uid: Option<u64>,
    /// Server-reported status string (e.g. `"enqueued"`, `"ok"`, `"completed"`).
    pub status: String,
}

/// Options for cross-engine hybrid fusion combining remote Meilisearch + Qdrant results.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct RemoteHybridOptions {
    /// Maximum fused hits to return (default `10`).
    pub limit: Option<u32>,
    /// Candidate pool size retrieved from each remote engine prior to fusion (default `max(limit * 4, 40)`).
    pub candidate_limit: Option<u32>,
    /// Fusion algorithm (`"rrf"` or `"linear"`, default `"rrf"`).
    pub fusion: Option<FusionStrategy>,
    /// RRF damping constant `k` (default `60.0`).
    pub rrf_k: Option<f64>,
    /// Weight applied to Meilisearch lexical ranking.
    pub lexical_weight: Option<f64>,
    /// Weight applied to Qdrant vector ranking.
    pub vector_weight: Option<f64>,
    /// Optional Meilisearch filter expression.
    pub meilisearch_filter: Option<String>,
    /// Optional Qdrant JSON filter string.
    pub qdrant_filter_json: Option<String>,
    /// Optional Meilisearch facet attributes.
    pub facets: Option<Vec<String>>,
    /// Optional Qdrant minimum score threshold.
    pub score_threshold: Option<f64>,
}
