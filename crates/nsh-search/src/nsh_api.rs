//! Native Shell (`nshm`) bindings exposing `engineInfo()`, `fuseRankings()`, `SearchIndex`,
//! `MeilisearchClient`, and `QdrantClient` to TSX, enforced by NSH's `Access` capability sandbox.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
#[cfg(feature = "remote")]
use std::sync::Arc;

use libsearch::{
    DocumentInput, EngineInfo, FuseRankingsOptions, FusedCandidate, FusionConfig, HybridSearchOptions,
    IndexOptions, IndexStats, RankedItem, SearchEngineKind, SearchError, SearchOptions, SearchResponse,
    StoredDocument, VectorSearchOptions,
};
#[cfg(feature = "remote")]
use libsearch::{
    MeilisearchConfig, MeilisearchSearchOptions, QdrantConfig, QdrantPoint, QdrantSearchOptions,
    RemoteHealth, RemoteTaskInfo, VectorMetric,
};
#[cfg(feature = "remote")]
use nsh_core::access::Access;
use nsh_core::access::FileRefusal;
use nsh_core::element::{JsError, System, class, module};

/// Top-level module functions exported from `"nsh-search"`.
#[module]
#[derive(Default)]
#[non_exhaustive]
pub struct SearchModule;

#[module(flat)]
impl SearchModule {
    /// Returns metadata describing all compiled local and remote engines in `libsearch`.
    pub fn engine_info() -> EngineInfo {
        libsearch::engine_info()
    }

    /// Fuses ranked lexical and vector `(id, score)` lists via RRF or weighted linear normalization.
    pub fn fuse_rankings(
        lexical: Vec<RankedItem>,
        vector: Vec<RankedItem>,
        options: Option<FuseRankingsOptions>,
    ) -> Result<Vec<FusedCandidate>, JsError> {
        let opts = options.unwrap_or_default();
        let config = FusionConfig::from_options(&opts)?;
        let lex_pairs: Vec<(String, f64)> = lexical.into_iter().map(|i| (i.id, i.score)).collect();
        let vec_pairs: Vec<(String, f64)> = vector.into_iter().map(|i| (i.id, i.score)).collect();
        libsearch::fuse_rankings(&lex_pairs, &vec_pairs, config).map_err(Into::into)
    }
}

/// Authorizes an in-memory search index against NSH capabilities.
///
/// Permits unrestricted standalone apps and apps declaring `"application": true`.
pub fn authorize_memory_access(sys: &System, operation: &str) -> Result<(), SearchError> {
    if sys.access.is_unrestricted() || sys.access.allows_application() {
        return Ok(());
    }
    Err(SearchError::AccessDenied {
        message: format!(
            "nsh-search.{operation}() requires `\"application\": true` in capabilities for in-memory indexes"
        ),
        capability: "application".to_owned(),
        target: operation.to_owned(),
    })
}

/// Authorizes and resolves an on-disk search index path against `capabilities.fs.read` /
/// `capabilities.fs.write` using `nsh_core::access::Access::authorize_file_with_paths`.
///
/// Blocks relative escapes, `..` traversal, and symlinks resolving outside granted roots.
pub fn authorize_disk_path(sys: &System, path: &str, read_only: bool) -> Result<PathBuf, SearchError> {
    if path.is_empty() || path.contains('\0') {
        return Err(SearchError::InvalidArgument("invalid search index path".to_owned()));
    }
    if !nsh_core::access::native_files(sys.os) {
        return Err(SearchError::Unsupported(
            "on-disk search indexes are unavailable on this platform; use \":memory:\"".to_owned(),
        ));
    }

    let write = !read_only;
    let data_dir = sys.data_dir.clone().unwrap_or_default();

    // Writable index handles also read existing index files and serve `get()` / `search()`,
    // so always require `fs.read` in addition to `fs.write` for writable opens.
    let resolved_read = authorize_single_fs_cap(sys, path, &data_dir, false)?;
    let resolved = if write {
        authorize_single_fs_cap(sys, path, &data_dir, true)?
    } else {
        resolved_read
    };

    let capability = if write { "fs.write" } else { "fs.read" };
    reject_nested_symlinks(&resolved, capability)?;
    Ok(resolved)
}

fn authorize_single_fs_cap(
    sys: &System,
    path: &str,
    data_dir: &Path,
    write: bool,
) -> Result<PathBuf, SearchError> {
    let capability = if write { "fs.write" } else { "fs.read" };
    sys.access
        .authorize_file_with_paths(Path::new(path), data_dir, &sys.paths, write)
        .map_err(|refusal| match refusal {
            FileRefusal::NotGranted(msg) => SearchError::AccessDenied {
                message: format!("nsh-search {capability} access to `{path}` denied: {msg}"),
                capability: capability.to_owned(),
                target: path.to_owned(),
            },
            FileRefusal::Invalid(msg) => SearchError::AccessDenied {
                message: format!("nsh-search rejected path `{path}`: {msg}"),
                capability: capability.to_owned(),
                target: path.to_owned(),
            },
            other => SearchError::AccessDenied {
                message: format!("nsh-search {capability} access to `{path}` denied: {other}"),
                capability: capability.to_owned(),
                target: path.to_owned(),
            },
        })
}

fn reject_nested_symlinks(dir: &Path, capability: &str) -> Result<(), SearchError> {
    match std::fs::symlink_metadata(dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(SearchError::AccessDenied {
                message: format!("nsh-search {capability} refuses symlink `{}`", dir.display()),
                capability: capability.to_owned(),
                target: dir.display().to_string(),
            });
        },
        Ok(meta) if meta.is_dir() => {
            for entry in std::fs::read_dir(dir)? {
                let entry = entry?;
                reject_nested_symlinks(&entry.path(), capability)?;
            }
        },
        Ok(_) => {},
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {},
        Err(err) => return Err(SearchError::from(err)),
    }
    Ok(())
}

/// Authorizes a remote HTTP request against `capabilities.network`.
#[cfg(feature = "remote")]
pub fn authorize_network_url(access: &Access, method: &str, url: &str) -> Result<String, SearchError> {
    access
        .http_url(method, url)
        .map(std::borrow::Cow::into_owned)
        .ok_or_else(|| SearchError::AccessDenied {
            message: format!(
                "nsh-search network {method} access to `{url}` denied by `capabilities.network`"
            ),
            capability: "network".to_owned(),
            target: url.to_owned(),
        })
}

/// Hybrid full-text (`tantivy` / `sqliteFts5` / `memoryBm25`) and dense vector (HNSW) search index exposed to TSX.
#[class]
pub struct SearchIndex {
    inner: libsearch::SearchIndex,
    display_path: String,
}

#[class]
impl SearchIndex {
    /// Opens a persistent index at `path` (or an ephemeral index when `path === ":memory:"`).
    pub fn new(path: String, options: Option<IndexOptions>, sys: System) -> Result<Self, JsError> {
        Self::open(path, options, sys)
    }

    /// Opens a persistent index at `path` (or an ephemeral index when `path === ":memory:"`).
    ///
    /// On-disk paths support NSH anchors (`${dataDir}`, `${cacheDir}`, `${homeDir}`, `${pluginDir}`)
    /// and require `capabilities.fs.read` (for `readOnly: true`) or `capabilities.fs.write`
    /// (for writable opens). In-memory indexes require unrestricted access or `capabilities.application`.
    pub fn open(path: String, options: Option<IndexOptions>, sys: System) -> Result<Self, JsError> {
        let opts = options.unwrap_or_default();
        if path == ":memory:" {
            authorize_memory_access(&sys, "SearchIndex.open(:memory:)")?;
            let inner = libsearch::SearchIndex::in_memory(opts)?;
            return Ok(Self {
                inner,
                display_path: ":memory:".to_owned(),
            });
        }

        let read_only = opts.read_only.unwrap_or(false);
        let resolved = authorize_disk_path(&sys, &path, read_only)?;
        let display_path = resolved.to_string_lossy().into_owned();
        let inner = libsearch::SearchIndex::open(&resolved, opts)?;
        Ok(Self { inner, display_path })
    }

    /// Creates an ephemeral in-memory hybrid search index.
    pub fn in_memory(options: Option<IndexOptions>, sys: System) -> Result<Self, JsError> {
        authorize_memory_access(&sys, "SearchIndex.inMemory")?;
        let inner = libsearch::SearchIndex::in_memory(options.unwrap_or_default())?;
        Ok(Self {
            inner,
            display_path: ":memory:".to_owned(),
        })
    }

    /// Active local full-text engine (`"tantivy"`, `"sqliteFts5"`, or `"memoryBm25"`).
    #[getter]
    pub fn engine(&self) -> SearchEngineKind {
        self.inner.engine()
    }

    /// Whether this search index handle is currently open.
    #[getter]
    pub fn is_open(&self) -> bool {
        self.inner.is_open()
    }

    /// Resolved path of this index (or `":memory:"` for ephemeral indexes).
    #[getter]
    pub fn path(&self) -> String {
        self.display_path.clone()
    }

    /// Stages an idempotent upsert of a document (call `commit()` to publish changes).
    pub fn upsert(&mut self, doc: DocumentInput) -> Result<(), JsError> {
        self.inner.upsert(doc).map_err(Into::into)
    }

    /// Stages a batch of document upserts and returns the staged document count.
    pub fn upsert_batch(&mut self, docs: Vec<DocumentInput>) -> Result<u64, JsError> {
        self.inner.upsert_batch(docs).map_err(Into::into)
    }

    /// Stages deletion of a document and its associated vector by `id`.
    pub fn delete(&mut self, id: String) -> Result<(), JsError> {
        self.inner.delete(&id).map_err(Into::into)
    }

    /// Commits all staged lexical and vector changes atomically.
    pub fn commit(&mut self) -> Result<(), JsError> {
        self.inner.commit().map_err(Into::into)
    }

    /// Deletes all documents and vectors and commits the empty index.
    pub fn clear(&mut self) -> Result<(), JsError> {
        self.inner.clear().map_err(Into::into)
    }

    /// Fetches a committed document by exact `id`, or `null` if absent.
    pub fn get(&self, id: String) -> Result<Option<StoredDocument>, JsError> {
        self.inner.get(&id).map_err(Into::into)
    }

    /// Runs a BM25 full-text search with optional filters, facets, and highlighted snippets.
    pub fn search(&self, query: String, options: Option<SearchOptions>) -> Result<SearchResponse, JsError> {
        self.inner
            .search(&query, options.unwrap_or_default())
            .map_err(Into::into)
    }

    /// Runs a dense vector nearest-neighbor search (HNSW / exact) with optional filters.
    pub fn vector_search(
        &self,
        vector: Vec<f32>,
        options: Option<VectorSearchOptions>,
    ) -> Result<SearchResponse, JsError> {
        self.inner
            .vector_search(&vector, options.unwrap_or_default())
            .map_err(Into::into)
    }

    /// Runs hybrid BM25 + dense vector search fused via RRF or weighted linear normalization.
    pub fn hybrid_search(
        &self,
        query: String,
        vector: Vec<f32>,
        options: Option<HybridSearchOptions>,
    ) -> Result<SearchResponse, JsError> {
        self.inner
            .hybrid_search(&query, &vector, options.unwrap_or_default())
            .map_err(Into::into)
    }

    /// Returns active engine kind, document count, vector count, segment count, and on-disk storage metrics.
    pub fn stats(&self) -> Result<IndexStats, JsError> {
        self.inner.stats().map_err(Into::into)
    }

    /// Closes this index handle cleanly (idempotent).
    pub fn close(&mut self) -> Result<(), JsError> {
        self.inner.close().map_err(Into::into)
    }
}

/// Remote Meilisearch HTTP client exposed to TSX, guarded by `capabilities.network`.
#[cfg(feature = "remote")]
#[class]
pub struct MeilisearchClient {
    inner: libsearch::MeilisearchClient,
    access: Arc<Access>,
}

#[cfg(feature = "remote")]
#[class]
impl MeilisearchClient {
    /// Creates a new Meilisearch client after validating `capabilities.network`.
    pub fn new(config: MeilisearchConfig, sys: System) -> Result<Self, JsError> {
        let inner = libsearch::MeilisearchClient::new(config)?;
        if !access_allows_any_meilisearch_endpoint(&sys.access, &inner) {
            return Err(SearchError::AccessDenied {
                message: format!(
                    "nsh-search MeilisearchClient access to `{}` denied by `capabilities.network`",
                    inner.base_url()
                ),
                capability: "network".to_owned(),
                target: inner.base_url().to_owned(),
            }
            .into());
        }
        Ok(Self {
            inner,
            access: sys.access,
        })
    }

    /// Normalized Meilisearch base URL.
    #[getter]
    pub fn base_url(&self) -> String {
        self.inner.base_url().to_owned()
    }

    /// Target Meilisearch index UID.
    #[getter]
    pub fn index_uid(&self) -> String {
        self.inner.index_uid().to_owned()
    }

    /// Checks server health (`GET /health`).
    pub fn health(&self) -> Result<RemoteHealth, JsError> {
        let url = authorize_network_url(&self.access, "GET", &self.inner.health_url())?;
        self.inner.health_at_url(&url).map_err(Into::into)
    }

    /// Upserts documents (`POST /indexes/:uid/documents`).
    pub fn upsert_documents(&self, docs: Vec<DocumentInput>) -> Result<RemoteTaskInfo, JsError> {
        let url = authorize_network_url(&self.access, "POST", &self.inner.documents_url())?;
        self.inner
            .upsert_documents_at_url(&url, &docs)
            .map_err(Into::into)
    }

    /// Deletes a document by ID (`DELETE /indexes/:uid/documents/:id`).
    pub fn delete_document(&self, id: String) -> Result<RemoteTaskInfo, JsError> {
        if id.trim().is_empty() {
            return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()).into());
        }
        let url = authorize_network_url(&self.access, "DELETE", &self.inner.document_url(&id))?;
        self.inner.delete_document_at_url(&url).map_err(Into::into)
    }

    /// Executes a remote Meilisearch search (`POST /indexes/:uid/search`).
    pub fn search(
        &self,
        query: String,
        options: Option<MeilisearchSearchOptions>,
    ) -> Result<SearchResponse, JsError> {
        let url = authorize_network_url(&self.access, "POST", &self.inner.search_url())?;
        self.inner
            .search_at_url(&url, &query, options.unwrap_or_default())
            .map_err(Into::into)
    }
}

/// Remote Qdrant HTTP vector client exposed to TSX, guarded by `capabilities.network`.
#[cfg(feature = "remote")]
#[class]
pub struct QdrantClient {
    inner: libsearch::QdrantClient,
    access: Arc<Access>,
}

#[cfg(feature = "remote")]
#[class]
impl QdrantClient {
    /// Creates a new Qdrant client after validating `capabilities.network`.
    pub fn new(config: QdrantConfig, sys: System) -> Result<Self, JsError> {
        let inner = libsearch::QdrantClient::new(config)?;
        let allowed_any = sys.access.allows_http("GET", &inner.health_url())
            || sys.access.allows_http("GET", &inner.collection_url())
            || sys.access.allows_http("PUT", &inner.collection_url())
            || sys.access.allows_http("PUT", &inner.points_url())
            || sys.access.allows_http("POST", &inner.points_search_url())
            || sys.access.allows_http("POST", &inner.points_delete_url());
        if !allowed_any {
            return Err(SearchError::AccessDenied {
                message: format!(
                    "nsh-search QdrantClient access to `{}` denied by `capabilities.network`",
                    inner.base_url()
                ),
                capability: "network".to_owned(),
                target: inner.base_url().to_owned(),
            }
            .into());
        }
        Ok(Self {
            inner,
            access: sys.access,
        })
    }

    /// Normalized Qdrant base URL.
    #[getter]
    pub fn base_url(&self) -> String {
        self.inner.base_url().to_owned()
    }

    /// Target Qdrant collection name.
    #[getter]
    pub fn collection(&self) -> String {
        self.inner.collection().to_owned()
    }

    /// Checks server health (`GET /healthz`).
    pub fn health(&self) -> Result<RemoteHealth, JsError> {
        let url = authorize_network_url(&self.access, "GET", &self.inner.health_url())?;
        self.inner.health_at_url(&url).map_err(Into::into)
    }

    /// Ensures the configured Qdrant collection exists (`PUT /collections/:name`).
    pub fn ensure_collection(&self, dimension: u32, metric: Option<VectorMetric>) -> Result<bool, JsError> {
        let put_url = authorize_network_url(&self.access, "PUT", &self.inner.collection_url())?;
        let verify_get_url = authorize_network_url(&self.access, "GET", &self.inner.collection_url()).ok();
        self.inner
            .ensure_collection_at_url(
                &put_url,
                verify_get_url.as_deref(),
                dimension,
                metric.unwrap_or(VectorMetric::Cosine),
            )
            .map_err(Into::into)
    }

    /// Upserts vector points (`PUT /collections/:name/points?wait=true`).
    pub fn upsert_points(&self, points: Vec<QdrantPoint>) -> Result<RemoteTaskInfo, JsError> {
        let url = authorize_network_url(&self.access, "PUT", &self.inner.points_url())?;
        self.inner.upsert_points_at_url(&url, &points).map_err(Into::into)
    }

    /// Deletes points by ID (`POST /collections/:name/points/delete?wait=true`).
    pub fn delete_points(&self, ids: Vec<String>) -> Result<RemoteTaskInfo, JsError> {
        let url = authorize_network_url(&self.access, "POST", &self.inner.points_delete_url())?;
        self.inner.delete_points_at_url(&url, &ids).map_err(Into::into)
    }

    /// Searches nearest neighbors (`POST /collections/:name/points/search`).
    pub fn search(
        &self,
        vector: Vec<f32>,
        options: Option<QdrantSearchOptions>,
    ) -> Result<SearchResponse, JsError> {
        let search_url = authorize_network_url(&self.access, "POST", &self.inner.points_search_url())?;
        let collection_info_url =
            authorize_network_url(&self.access, "GET", &self.inner.collection_url()).ok();
        self.inner
            .search_at_url(
                &search_url,
                collection_info_url.as_deref(),
                &vector,
                options.unwrap_or_default(),
            )
            .map_err(Into::into)
    }
}

#[cfg(feature = "remote")]
fn access_allows_any_meilisearch_endpoint(access: &Access, inner: &libsearch::MeilisearchClient) -> bool {
    if access.allows_http("GET", &inner.health_url())
        || access.allows_http("POST", &inner.search_url())
        || access.allows_http("POST", &inner.documents_url())
        || access.allows_http("DELETE", &inner.document_url("_"))
    {
        return true;
    }
    // Support fine-grained exact-path DELETE grants for a specific document ID
    // (e.g. `DELETE /indexes/:uid/documents/doc-123`) while still rejecting ungranted hosts.
    let docs_url = inner.documents_url();
    let Some(docs_parts) = nsh_core::access::parse_url(&docs_url) else {
        return false;
    };
    let doc_prefix = format!("{}/", docs_parts.path.trim_end_matches('/'));
    let Some((scheme, after)) = inner.base_url().split_once("://") else {
        return false;
    };
    let authority = after.split('/').next().unwrap_or(after);
    let origin_str = format!("{scheme}://{authority}");

    let grants = access
        .declared
        .network
        .http
        .iter()
        .chain(access.granted.iter().flat_map(|g| g.network.http.iter()));
    for grant in grants {
        for p in &grant.paths {
            if p.starts_with(&doc_prefix) && access.allows_http("DELETE", &format!("{origin_str}{p}")) {
                return true;
            }
        }
        for p in &grant.path_prefixes {
            if p.starts_with(&doc_prefix) && access.allows_http("DELETE", &format!("{origin_str}{p}")) {
                return true;
            }
        }
    }
    false
}
