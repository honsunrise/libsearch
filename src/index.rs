//! Unified hybrid search index combining pluggable local full-text engines
//! (`tantivy`, `sqlite-fts5`, `memory-bm25`) with a persistent pure-Rust HNSW dense vector store.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::engine::LocalBackend;
use crate::engine::common::{
    PreparedDocument, directory_size_bytes, reject_symlink, reject_symlinks_in_dir, sync_parent_dir,
};
use crate::error::{Result, SearchError};
use crate::fusion::{FusionConfig, fuse_rankings};
use crate::schema::normalize_facet_path;
use crate::tokenizer::MULTILINGUAL_TOKENIZER_NAME;
use crate::types::{
    DocumentInput, EngineInfo, FusionStrategy, HybridSearchOptions, IndexOptions, IndexStats,
    SearchEngineKind, SearchHit, SearchOptions, SearchResponse, StoredDocument, VectorMetric,
    VectorSearchMode, VectorSearchOptions,
};
use crate::vector::{VectorConfig, VectorMetadata, VectorStore};

const VECTORS_FILENAME: &str = "vectors.bin";
const VECTORS_PENDING_FILENAME: &str = "vectors.bin.pending";
const WRITER_LOCK_FILENAME: &str = ".libsearch.lock";
const MAX_EXACT_TOKEN_BYTES: usize = 65_530;
const DEFAULT_LIMIT: usize = 10;
const DEFAULT_RRF_K: f64 = 60.0;

/// Returns static metadata describing the compiled local and remote engines in `libsearch`.
pub fn engine_info() -> EngineInfo {
    let local_engines = vec![
        #[cfg(feature = "tantivy")]
        SearchEngineKind::Tantivy.as_str().to_owned(),
        #[cfg(feature = "sqlite-fts5")]
        SearchEngineKind::SqliteFts5.as_str().to_owned(),
        SearchEngineKind::MemoryBm25.as_str().to_owned(),
    ];

    let remote_engines = vec![
        #[cfg(feature = "remote")]
        "meilisearch".to_owned(),
        #[cfg(feature = "remote")]
        "qdrant".to_owned(),
    ];

    EngineInfo {
        name: "libsearch".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        default_engine: SearchEngineKind::default_compiled(),
        local_engines,
        remote_engines,
        tokenizer: MULTILINGUAL_TOKENIZER_NAME.to_owned(),
        vector_index: "hnsw+exact-persistent".to_owned(),
        cjk_support: true,
    }
}

#[derive(Debug, Clone)]
enum PendingVectorOp {
    Upsert { vector: Vec<f32>, meta: VectorMetadata },
    Delete,
    Clear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingPublishStage {
    Rename,
    SyncAndReload,
    Reload,
}

struct PendingVectorPublish {
    generation: u64,
    vectors: Option<VectorStore>,
    stage: PendingPublishStage,
}

/// Embedded hybrid full-text (`tantivy` / `sqliteFts5` / `memoryBm25`) and dense vector (HNSW) index.
pub struct SearchIndex {
    root_dir: Option<PathBuf>,
    canonical_root_dir: Option<PathBuf>,
    #[cfg(unix)]
    root_dir_identity: Option<(u64, u64)>,
    read_only: bool,
    closed: bool,
    writer_lock: Option<File>,
    generation: u64,
    backend: LocalBackend,
    vectors: VectorStore,
    pending_vector_ops: Vec<(String, PendingVectorOp)>,
    pending_vector_publish: Option<PendingVectorPublish>,
}

impl SearchIndex {
    /// Opens or creates a persistent hybrid search index stored in `dir`.
    ///
    /// If `options.engine` is omitted when reopening an existing directory, the stored engine
    /// format is auto-detected (`meta.json` -> Tantivy, `fts5.sqlite3` -> SQLite FTS5,
    /// `memory_index.json` -> Memory BM25).
    pub fn open(dir: impl AsRef<Path>, options: IndexOptions) -> Result<Self> {
        let root_dir = dir.as_ref().to_path_buf();
        let read_only = options.read_only.unwrap_or(false);
        let create_if_missing = options.create_if_missing.unwrap_or(!read_only);
        let vector_config = resolve_vector_config(&options);
        vector_config.validate()?;

        if let Some(requested) = options.engine {
            LocalBackend::ensure_supported(requested)?;
        }

        if root_dir.exists() {
            reject_symlinks_in_dir(&root_dir)?;
        } else {
            reject_symlink(&root_dir)?;
        }

        // Acquire an exclusive index-level writer lock BEFORE detecting layout or loading snapshots
        // so a second writable handle cannot race or overwrite committed data.
        let writer_lock = if !read_only {
            let dir_exists = root_dir.is_dir();
            if dir_exists || create_if_missing {
                if !dir_exists {
                    std::fs::create_dir_all(&root_dir)?;
                }
                Some(acquire_writer_lock(&root_dir)?)
            } else {
                None
            }
        } else {
            None
        };

        let detected = LocalBackend::detect_all_on_disk(&root_dir);
        if detected.len() > 1 {
            return Err(SearchError::CorruptIndex(format!(
                "index directory `{}` contains multiple incompatible engine formats",
                root_dir.display()
            )));
        }
        let engine = match (detected.first().copied(), options.engine) {
            (Some(existing), Some(requested)) if existing != requested => {
                return Err(SearchError::InvalidArgument(format!(
                    "index directory `{}` already uses `{}`; cannot open as `{}`",
                    root_dir.display(),
                    existing.as_str(),
                    requested.as_str()
                )));
            },
            (Some(existing), _) => existing,
            (None, Some(requested)) => requested,
            (None, None) => SearchEngineKind::default(),
        };
        LocalBackend::ensure_supported(engine)?;

        let vector_path = root_dir.join(VECTORS_FILENAME);
        let pending_vector_path = root_dir.join(VECTORS_PENDING_FILENAME);

        // Retry read-only opens briefly if a concurrent writer commits between opening the
        // pinned lexical snapshot and loading the matching vector generation.
        let max_attempts = if read_only { 4 } else { 1 };
        let mut opened = None;
        let mut last_mismatch_err = None;
        for attempt in 0..max_attempts {
            let backend = LocalBackend::open(engine, &root_dir, &options, read_only, create_if_missing)?;
            let backend_gen = backend.committed_generation();
            match load_or_recover_vectors(
                &vector_path,
                &pending_vector_path,
                backend_gen,
                read_only,
                vector_config,
            ) {
                Ok(vectors) => {
                    opened = Some((backend, vectors, backend_gen));
                    break;
                },
                Err(err @ SearchError::CorruptIndex(_)) if read_only && attempt + 1 < max_attempts => {
                    last_mismatch_err = Some(err);
                    continue;
                },
                Err(err) => return Err(err),
            }
        }

        let Some((backend, vectors, backend_gen)) = opened else {
            return Err(last_mismatch_err.unwrap_or_else(|| {
                SearchError::Engine(
                    "concurrent commit prevented opening a consistent read-only snapshot".to_owned(),
                )
            }));
        };
        let generation = backend_gen;
        let canonical_root_dir = std::fs::canonicalize(&root_dir).ok();
        #[cfg(unix)]
        let root_dir_identity = {
            use std::os::unix::fs::MetadataExt;
            std::fs::symlink_metadata(&root_dir)
                .ok()
                .map(|m| (m.dev(), m.ino()))
        };

        Ok(Self {
            root_dir: Some(root_dir),
            canonical_root_dir,
            #[cfg(unix)]
            root_dir_identity,
            read_only,
            closed: false,
            writer_lock,
            generation,
            backend,
            vectors,
            pending_vector_ops: Vec::new(),
            pending_vector_publish: None,
        })
    }

    /// Creates an ephemeral in-memory hybrid search index using the selected (or default) engine.
    pub fn in_memory(options: IndexOptions) -> Result<Self> {
        let vector_config = resolve_vector_config(&options);
        vector_config.validate()?;
        let engine = options.engine.unwrap_or_default();
        let backend = LocalBackend::in_memory(engine, &options)?;
        let vectors = VectorStore::new(vector_config)?;

        Ok(Self {
            root_dir: None,
            canonical_root_dir: None,
            #[cfg(unix)]
            root_dir_identity: None,
            read_only: false,
            closed: false,
            writer_lock: None,
            generation: 0,
            backend,
            vectors,
            pending_vector_ops: Vec::new(),
            pending_vector_publish: None,
        })
    }

    /// Returns the active local full-text engine backend.
    pub fn engine(&self) -> SearchEngineKind {
        self.backend.kind()
    }

    /// Returns `true` if this index handle is open.
    pub fn is_open(&self) -> bool {
        !self.closed
    }

    /// Returns the root directory path for on-disk indexes, or `None` for in-memory indexes.
    pub fn path(&self) -> Option<&Path> {
        self.root_dir.as_deref()
    }

    /// Stages an idempotent upsert of a single document (becomes searchable after [`Self::commit`]).
    pub fn upsert(&mut self, doc: DocumentInput) -> Result<()> {
        self.ensure_writable()?;
        self.stage_document(doc)
    }

    /// Stages a batch of document upserts (becomes searchable after [`Self::commit`]).
    ///
    /// Validates all documents before staging so invalid inputs fail cleanly.
    pub fn upsert_batch(&mut self, docs: Vec<DocumentInput>) -> Result<u64> {
        self.ensure_writable()?;
        let mut expected_dim = self.effective_vector_dimension();
        for doc in &docs {
            validate_document_input(doc, &mut expected_dim)?;
        }
        let count = docs.len() as u64;
        for doc in docs {
            self.stage_document(doc)?;
        }
        Ok(count)
    }

    /// Stages deletion of a document and its associated vector by `id` (applied on [`Self::commit`]).
    pub fn delete(&mut self, id: &str) -> Result<()> {
        self.ensure_writable()?;
        if id.is_empty() {
            return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()));
        }
        self.backend.stage_delete(id)?;
        self.pending_vector_ops
            .push((id.to_owned(), PendingVectorOp::Delete));
        Ok(())
    }

    /// Commits all staged lexical and dense vector mutations atomically.
    pub fn commit(&mut self) -> Result<()> {
        self.ensure_writable_basic()?;
        self.verify_root_dir_identity("fs.write")?;

        // If a previous commit persisted the lexical generation but failed during vector publish
        // (rename, directory sync, or reader reload), resume from the exact unfinished stage.
        if self.pending_vector_publish.is_some() {
            self.finish_pending_publish()?;
            if self.pending_vector_ops.is_empty() {
                return Ok(());
            }
        }

        let next_gen = self.generation.saturating_add(1);

        // Stage and validate the next vector generation BEFORE touching the lexical backend
        // so validation or disk errors never leave lexical & vector stores out of sync.
        let mut next_vectors = self.vectors.clone();
        for (doc_id, op) in &self.pending_vector_ops {
            match op {
                PendingVectorOp::Clear => next_vectors.clear(),
                PendingVectorOp::Delete => {
                    next_vectors.delete(doc_id);
                },
                PendingVectorOp::Upsert { vector, meta } => {
                    next_vectors.upsert(doc_id.clone(), vector.clone(), meta.clone())?;
                },
            }
        }
        next_vectors.set_generation(next_gen);

        if let Some(root) = &self.root_dir {
            let pending_path = root.join(VECTORS_PENDING_FILENAME);
            next_vectors.save_atomic(&pending_path)?;
            if let Err(err) = self.backend.commit_with_generation(next_gen) {
                if self.backend.committed_generation() != next_gen {
                    let _ = std::fs::remove_file(&pending_path);
                } else {
                    // Lexical snapshot reached `next_gen` on disk (for example, rename succeeded
                    // before parent-dir sync failed); keep pending vectors for publish/recovery.
                    self.generation = next_gen;
                    self.pending_vector_ops.clear();
                    self.pending_vector_publish = Some(PendingVectorPublish {
                        generation: next_gen,
                        vectors: Some(next_vectors),
                        stage: PendingPublishStage::Rename,
                    });
                }
                return Err(err);
            }
            self.generation = next_gen;
            self.pending_vector_ops.clear();
            self.pending_vector_publish = Some(PendingVectorPublish {
                generation: next_gen,
                vectors: Some(next_vectors),
                stage: PendingPublishStage::Rename,
            });
            self.finish_pending_publish()?;
        } else {
            self.backend.commit_with_generation(next_gen)?;
            self.vectors = next_vectors;
            self.generation = next_gen;
            self.pending_vector_ops.clear();
            if let Err(err) = self.backend.reload_reader() {
                self.pending_vector_publish = Some(PendingVectorPublish {
                    generation: next_gen,
                    vectors: None,
                    stage: PendingPublishStage::Reload,
                });
                return Err(err);
            }
        }
        Ok(())
    }

    fn finish_pending_publish(&mut self) -> Result<()> {
        let Some(mut pending) = self.pending_vector_publish.take() else {
            return Ok(());
        };
        let res = (|| -> Result<()> {
            if pending.stage == PendingPublishStage::Rename {
                if let Some(root) = &self.root_dir {
                    let pending_path = root.join(VECTORS_PENDING_FILENAME);
                    let final_path = root.join(VECTORS_FILENAME);
                    std::fs::rename(&pending_path, &final_path)?;
                }
                pending.stage = PendingPublishStage::SyncAndReload;
            }
            if pending.stage == PendingPublishStage::SyncAndReload {
                if let Some(root) = &self.root_dir {
                    let final_path = root.join(VECTORS_FILENAME);
                    sync_parent_dir(&final_path)?;
                }
                if let Some(vecs) = pending.vectors.take() {
                    self.vectors = vecs;
                }
                self.generation = pending.generation;
                pending.stage = PendingPublishStage::Reload;
            }
            if pending.stage == PendingPublishStage::Reload {
                self.backend.reload_reader()?;
            }
            Ok(())
        })();
        if let Err(err) = res {
            self.pending_vector_publish = Some(pending);
            return Err(err);
        }
        Ok(())
    }

    /// Deletes all committed documents and vectors immediately and commits the empty state.
    pub fn clear(&mut self) -> Result<()> {
        self.ensure_writable()?;
        self.backend.stage_clear()?;
        self.pending_vector_ops.clear();
        self.pending_vector_ops
            .push((String::new(), PendingVectorOp::Clear));
        self.commit()
    }

    /// Retrieves a committed document by exact external `id`.
    pub fn get(&self, id: &str) -> Result<Option<StoredDocument>> {
        self.ensure_open()?;
        if id.is_empty() {
            return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()));
        }
        Ok(self.backend.get(id)?.map(|raw| {
            let dim = self.vectors.doc_vector_dimension(&raw.id).map(|d| d as u32);
            raw.into_stored(dim)
        }))
    }

    /// Runs a full-text BM25 search with optional filtering, facet counts, and snippets.
    pub fn search(&self, query_text: &str, options: SearchOptions) -> Result<SearchResponse> {
        self.ensure_open()?;
        let started = Instant::now();
        let res = self.backend.search(query_text, &options)?;

        let hits = res
            .hits
            .into_iter()
            .map(|h| {
                let dim = self.vectors.doc_vector_dimension(&h.id).map(|d| d as u32);
                let document = h.document.into_stored(dim);
                SearchHit {
                    id: h.id,
                    score: h.score,
                    lexical_score: Some(h.score),
                    vector_score: None,
                    snippet: h.snippet,
                    document,
                }
            })
            .collect();

        Ok(SearchResponse {
            hits,
            total_hits: res.total_hits,
            facets: res.facets,
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs a dense vector nearest-neighbor search with optional structured filtering.
    pub fn vector_search(&self, vector: &[f32], options: VectorSearchOptions) -> Result<SearchResponse> {
        self.ensure_open()?;
        let started = Instant::now();
        let limit = options.limit.map_or(DEFAULT_LIMIT, |n| n as usize);
        let mode = options.mode.unwrap_or(VectorSearchMode::Auto);
        let ef_search = options.ef_search.map(|v| v as usize);

        let raw_hits = self
            .vectors
            .search(vector, limit, options.filter.as_ref(), mode, ef_search)?;
        let matching_vectors = self.vectors.count_matching(options.filter.as_ref())?;
        let docs = self
            .backend
            .get_many(raw_hits.iter().map(|(id, _)| id.as_str()))?;

        let mut hits = Vec::with_capacity(raw_hits.len());
        for (id, score) in raw_hits {
            if let Some(raw_doc) = docs.get(&id) {
                let dim = self.vectors.doc_vector_dimension(&id).map(|d| d as u32);
                hits.push(SearchHit {
                    id,
                    score,
                    lexical_score: None,
                    vector_score: Some(score),
                    snippet: None,
                    document: raw_doc.clone().into_stored(dim),
                });
            }
        }
        let total_hits = (matching_vectors as u64).max(hits.len() as u64);
        Ok(SearchResponse {
            hits,
            total_hits,
            facets: Vec::new(),
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Combines full-text BM25 lexical search and dense vector ANN search via RRF or weighted linear fusion.
    pub fn hybrid_search(
        &self,
        query_text: &str,
        vector: &[f32],
        options: HybridSearchOptions,
    ) -> Result<SearchResponse> {
        self.ensure_open()?;
        let started = Instant::now();
        let limit = options.limit.map_or(DEFAULT_LIMIT, |n| n as usize);
        let candidate_limit = options
            .candidate_limit
            .map_or_else(|| limit.saturating_mul(4).max(40), |n| (n as usize).max(limit.max(1)));
        let lexical_limit = u32::try_from(candidate_limit).unwrap_or(u32::MAX);
        let strategy = options.fusion.unwrap_or(FusionStrategy::Rrf);
        let default_weight = match strategy {
            FusionStrategy::Rrf => 1.0,
            FusionStrategy::Linear => 0.5,
        };
        let fusion_config = FusionConfig {
            strategy,
            rrf_k: options.rrf_k.unwrap_or(DEFAULT_RRF_K),
            lexical_weight: options.lexical_weight.unwrap_or(default_weight),
            vector_weight: options.vector_weight.unwrap_or(default_weight),
        };
        fusion_config.validate()?;

        let lexical_response = if query_text.trim().is_empty() {
            SearchResponse::default()
        } else {
            self.search(
                query_text,
                SearchOptions {
                    limit: Some(lexical_limit),
                    offset: Some(0),
                    mode: options.lexical_mode,
                    fuzzy_distance: options.fuzzy_distance,
                    fuzzy_transposition: Some(true),
                    filter: options.filter.clone(),
                    facet_prefix: options.facet_prefix.clone(),
                    include_snippets: options.include_snippets,
                    snippet_max_chars: options.snippet_max_chars,
                },
            )?
        };

        let vector_candidates = if vector.is_empty() {
            Vec::new()
        } else {
            self.vectors.search(
                vector,
                candidate_limit,
                options.filter.as_ref(),
                options.vector_mode.unwrap_or(VectorSearchMode::Auto),
                options.ef_search.map(|v| v as usize),
            )?
        };

        let lexical_pairs: Vec<(String, f64)> = lexical_response
            .hits
            .iter()
            .map(|h| (h.id.clone(), h.score))
            .collect();

        let mut lexical_map: HashMap<String, SearchHit> = lexical_response
            .hits
            .into_iter()
            .map(|h| (h.id.clone(), h))
            .collect();

        let fused = fuse_rankings(&lexical_pairs, &vector_candidates, fusion_config)?;
        let total_hits = if vector.is_empty() && !query_text.trim().is_empty() {
            lexical_response.total_hits.max(fused.len() as u64)
        } else if query_text.trim().is_empty() && !vector.is_empty() {
            let matching_vectors = self.vectors.count_matching(options.filter.as_ref())?;
            (matching_vectors as u64).max(fused.len() as u64)
        } else {
            fused.len() as u64
        };
        let top_fused: Vec<_> = fused.into_iter().take(limit).collect();

        let missing_ids: Vec<&str> = top_fused
            .iter()
            .filter(|c| !lexical_map.contains_key(&c.id))
            .map(|c| c.id.as_str())
            .collect();
        let fetched_docs = self.backend.get_many(missing_ids.into_iter())?;

        let mut hits = Vec::with_capacity(top_fused.len());
        for cand in top_fused {
            if let Some(lex_hit) = lexical_map.remove(&cand.id) {
                hits.push(SearchHit {
                    id: cand.id,
                    score: cand.score,
                    lexical_score: cand.lexical_score,
                    vector_score: cand.vector_score,
                    snippet: lex_hit.snippet,
                    document: lex_hit.document,
                });
            } else if let Some(raw_doc) = fetched_docs.get(&cand.id) {
                let dim = self.vectors.doc_vector_dimension(&cand.id).map(|d| d as u32);
                hits.push(SearchHit {
                    id: cand.id,
                    score: cand.score,
                    lexical_score: cand.lexical_score,
                    vector_score: cand.vector_score,
                    snippet: None,
                    document: raw_doc.clone().into_stored(dim),
                });
            }
        }

        Ok(SearchResponse {
            hits,
            total_hits,
            facets: lexical_response.facets,
            took_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Returns active engine kind, document count, vector count, segment count, and disk metrics.
    pub fn stats(&self) -> Result<IndexStats> {
        self.ensure_open()?;
        self.verify_root_dir_identity("fs.read")?;
        let (document_count, segment_count) = self.backend.stats_counts();
        let disk_bytes = match &self.root_dir {
            Some(dir) => directory_size_bytes(dir)?,
            None => 0,
        };

        Ok(IndexStats {
            engine: self.backend.kind(),
            document_count,
            vector_count: self.vectors.len() as u64,
            vector_dimension: self.vectors.dimension().map(|d| d as u32),
            vector_metric: self.vectors.metric(),
            segment_count,
            disk_bytes,
            is_persistent: self.root_dir.is_some(),
            read_only: self.read_only,
            hnsw_layers: self.vectors.layer_count() as u32,
        })
    }

    /// Releases backend writer resources and marks this index handle closed (idempotent).
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.backend.close();
        self.pending_vector_ops.clear();
        self.writer_lock = None;
        self.closed = true;
        Ok(())
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed {
            return Err(SearchError::Closed);
        }
        if self.pending_vector_publish.is_some() {
            return Err(SearchError::Io(
                "previous commit left an unpublished vector snapshot; retry commit() before reading or staging"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn ensure_writable_basic(&self) -> Result<()> {
        if self.closed {
            return Err(SearchError::Closed);
        }
        if self.read_only {
            return Err(SearchError::ReadOnly("index was opened in read-only mode".to_owned()));
        }
        if self.backend.is_writer_poisoned() {
            return Err(SearchError::Engine(
                "index writer failed during a previous commit; close and reopen the index before retrying"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn ensure_writable(&self) -> Result<()> {
        self.ensure_writable_basic()?;
        if self.pending_vector_publish.is_some() {
            return Err(SearchError::Io(
                "previous commit left an unpublished vector snapshot; retry commit() before staging new changes"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn verify_root_dir_identity(&self, capability: &str) -> Result<()> {
        if let (Some(root), Some(expected)) = (&self.root_dir, &self.canonical_root_dir) {
            reject_symlinks_in_dir(root)?;
            let current = std::fs::canonicalize(root)?;
            if &current != expected {
                return Err(SearchError::AccessDenied {
                    message: format!("index directory `{}` changed identity after open", root.display()),
                    capability: capability.to_owned(),
                    target: root.display().to_string(),
                });
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if let Some(expected_id) = self.root_dir_identity {
                    let meta = std::fs::symlink_metadata(root)?;
                    if (meta.dev(), meta.ino()) != expected_id {
                        return Err(SearchError::AccessDenied {
                            message: format!("index directory `{}` was replaced after open", root.display()),
                            capability: capability.to_owned(),
                            target: root.display().to_string(),
                        });
                    }
                }
                if let Some(lock_file) = &self.writer_lock {
                    let held_meta = lock_file.metadata()?;
                    let path_meta =
                        std::fs::symlink_metadata(root.join(WRITER_LOCK_FILENAME)).map_err(|err| {
                            SearchError::Engine(format!("writer lock file missing or replaced: {err}"))
                        })?;
                    if (held_meta.dev(), held_meta.ino()) != (path_meta.dev(), path_meta.ino()) {
                        return Err(SearchError::Engine(format!(
                            "writer lock for `{}` no longer matches on-disk lock file",
                            root.display()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn effective_vector_dimension(&self) -> Option<usize> {
        let mut dim = self.vectors.dimension();
        for (_, op) in &self.pending_vector_ops {
            match op {
                PendingVectorOp::Clear => dim = self.vectors.configured_dimension(),
                PendingVectorOp::Delete => {},
                PendingVectorOp::Upsert { vector, .. } => {
                    if dim.is_none() {
                        dim = Some(vector.len());
                    }
                },
            }
        }
        dim
    }

    fn stage_document(&mut self, doc: DocumentInput) -> Result<()> {
        let mut expected_dim = self.effective_vector_dimension();
        validate_document_input(&doc, &mut expected_dim)?;

        let tags = doc.tags.unwrap_or_default();
        let normalized_category = match doc.category.as_deref() {
            Some(raw) if !raw.trim().is_empty() => Some(normalize_facet_path(raw)?),
            _ => None,
        };

        let prepared = PreparedDocument {
            id: doc.id.clone(),
            title: doc.title,
            body: doc.body,
            tags: tags.clone(),
            category: normalized_category.clone(),
            timestamp: doc.timestamp,
            metadata_json: doc.metadata_json,
        };
        self.backend.stage_upsert(&prepared)?;

        let vector_op = match doc.vector {
            Some(vector) => PendingVectorOp::Upsert {
                vector,
                meta: VectorMetadata {
                    tags,
                    category: normalized_category,
                    timestamp: doc.timestamp,
                },
            },
            None => PendingVectorOp::Delete,
        };
        self.pending_vector_ops.push((doc.id, vector_op));
        Ok(())
    }
}

fn acquire_writer_lock(root_dir: &Path) -> Result<File> {
    let lock_path = root_dir.join(WRITER_LOCK_FILENAME);
    reject_symlink(&lock_path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        // Omit FILE_SHARE_DELETE (0x4) on Windows so neither `.libsearch.lock` nor its parent
        // directory can be renamed or unlinked while a writer holds the lock.
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(0x1 | 0x2);
    }
    let file = opts.open(&lock_path)?;
    file.try_lock().map_err(|err| {
        SearchError::Engine(format!(
            "search index at `{}` is already locked by another writer: {err}",
            root_dir.display()
        ))
    })?;
    Ok(file)
}

fn load_or_recover_vectors(
    vector_path: &Path,
    pending_path: &Path,
    backend_gen: u64,
    read_only: bool,
    fallback_config: VectorConfig,
) -> Result<VectorStore> {
    if pending_path.is_file() {
        reject_symlink(pending_path)?;
        match VectorStore::load(pending_path, fallback_config) {
            Ok(pending_store) => {
                if pending_store.generation() == backend_gen && backend_gen > 0 {
                    if !read_only {
                        std::fs::rename(pending_path, vector_path)?;
                        sync_parent_dir(vector_path)?;
                    }
                    return Ok(pending_store);
                }
                // Confirmed stale generation; safe to clean up pending snapshot.
                if !read_only {
                    let _ = std::fs::remove_file(pending_path);
                }
            },
            Err(err) => {
                // During a read-only open, if a concurrent writer atomically renamed
                // `vectors.bin.pending` -> `vectors.bin` before we opened it, fall through to
                // `vectors.bin` so a generation mismatch triggers the read-only snapshot retry.
                if read_only && !pending_path.exists() {
                    // Fall through to `vector_path` check below.
                } else {
                    // Only discard an unreadable pending file when `vectors.bin` already holds the
                    // matching committed generation; otherwise preserve `vectors.bin.pending` so
                    // reopening with the right options (e.g. matching `vector_dimension`) can recover.
                    let final_matches = vector_path.is_file()
                        && VectorStore::load(vector_path, fallback_config)
                            .is_ok_and(|s| s.generation() == backend_gen);
                    if final_matches {
                        if !read_only {
                            let _ = std::fs::remove_file(pending_path);
                        }
                    } else {
                        return Err(err);
                    }
                }
            },
        }
    }
    if vector_path.is_file() {
        let store = VectorStore::load(vector_path, fallback_config)?;
        if store.generation() != backend_gen {
            return Err(SearchError::CorruptIndex(format!(
                "vector store generation {} does not match lexical index generation {}",
                store.generation(),
                backend_gen
            )));
        }
        Ok(store)
    } else if backend_gen > 0 {
        Err(SearchError::CorruptIndex(format!(
            "missing vector store `{}` for committed lexical generation {}",
            vector_path.display(),
            backend_gen
        )))
    } else {
        VectorStore::new(fallback_config)
    }
}

fn resolve_vector_config(options: &IndexOptions) -> VectorConfig {
    let metric = options.vector_metric.unwrap_or(VectorMetric::Cosine);
    let normalize = options
        .normalize_vectors
        .unwrap_or(metric == VectorMetric::Cosine);
    let hnsw_m = options.hnsw_m.map_or(16, |v| v as usize);
    VectorConfig {
        dimension: options.vector_dimension.map(|v| v as usize),
        metric,
        normalize,
        hnsw_m,
        ef_construction: options.hnsw_ef_construction.map_or(100, |v| v as usize),
        ef_search: options.hnsw_ef_search.map_or(64, |v| v as usize),
    }
}

fn validate_document_input(doc: &DocumentInput, expected_dim: &mut Option<usize>) -> Result<()> {
    if doc.id.trim().is_empty() {
        return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()));
    }
    if doc.id.len() > MAX_EXACT_TOKEN_BYTES {
        return Err(SearchError::InvalidArgument(format!(
            "document id exceeds maximum length of {MAX_EXACT_TOKEN_BYTES} bytes"
        )));
    }
    if let Some(tags) = &doc.tags {
        for tag in tags {
            if tag.len() > MAX_EXACT_TOKEN_BYTES {
                return Err(SearchError::InvalidArgument(format!(
                    "document tag exceeds maximum length of {MAX_EXACT_TOKEN_BYTES} bytes"
                )));
            }
        }
    }
    if let Some(meta) = &doc.metadata_json {
        serde_json::from_str::<serde_json::Value>(meta)
            .map_err(|err| SearchError::InvalidArgument(format!("metadata_json is not valid JSON: {err}")))?;
    }
    if let Some(cat) = &doc.category
        && !cat.trim().is_empty()
    {
        normalize_facet_path(cat)?;
    }
    if let Some(vec) = &doc.vector {
        if vec.is_empty() {
            return Err(SearchError::InvalidArgument("vector cannot be empty".to_owned()));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(SearchError::InvalidArgument(
                "vector contains NaN or infinite values".to_owned(),
            ));
        }
        match *expected_dim {
            Some(dim) if dim != vec.len() => {
                return Err(SearchError::DimensionMismatch {
                    expected: dim,
                    actual: vec.len(),
                });
            },
            None => *expected_dim = Some(vec.len()),
            _ => {},
        }
    }
    Ok(())
}
