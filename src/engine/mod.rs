//! Local full-text search engine backends (`tantivy`, `sqlite-fts5`, and `memory-bm25`).

#![forbid(unsafe_code)]

pub(crate) mod common;
pub(crate) mod memory_bm25;
#[cfg(feature = "sqlite-fts5")]
pub(crate) mod sqlite_fts5;
#[cfg(feature = "tantivy")]
pub(crate) mod tantivy_engine;

use std::collections::HashMap;
use std::path::Path;

use crate::engine::common::{LexicalSearchResult, PreparedDocument, RawStoredDocument};
use crate::engine::memory_bm25::{MEMORY_INDEX_FILENAME, MemoryBm25Backend};
#[cfg(feature = "sqlite-fts5")]
use crate::engine::sqlite_fts5::SqliteFts5Backend;
#[cfg(feature = "tantivy")]
use crate::engine::tantivy_engine::TantivyBackend;
use crate::error::Result;
use crate::types::{IndexOptions, SearchEngineKind, SearchOptions};

/// Unified dispatch over all compiled embedded full-text engines.
pub(crate) enum LocalBackend {
    #[cfg(feature = "tantivy")]
    Tantivy(TantivyBackend),
    #[cfg(feature = "sqlite-fts5")]
    SqliteFts5(SqliteFts5Backend),
    MemoryBm25(MemoryBm25Backend),
}

impl LocalBackend {
    /// Verifies that the requested engine backend is compiled into this build.
    pub fn ensure_supported(kind: SearchEngineKind) -> Result<()> {
        match kind {
            SearchEngineKind::Tantivy => {
                #[cfg(feature = "tantivy")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "tantivy"))]
                {
                    Err(crate::error::SearchError::Unsupported(
                        "tantivy engine is not enabled (compile libsearch with feature `tantivy`)".to_owned(),
                    ))
                }
            },
            SearchEngineKind::SqliteFts5 => {
                #[cfg(feature = "sqlite-fts5")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "sqlite-fts5"))]
                {
                    Err(crate::error::SearchError::Unsupported(
                        "sqlite-fts5 engine is not enabled (compile libsearch with feature `sqlite-fts5`)"
                            .to_owned(),
                    ))
                }
            },
            SearchEngineKind::MemoryBm25 => Ok(()),
        }
    }

    /// Detects all existing engine layouts present inside `dir`.
    pub fn detect_all_on_disk(dir: &Path) -> Vec<SearchEngineKind> {
        let mut found = Vec::new();
        if dir.join("meta.json").is_file() {
            found.push(SearchEngineKind::Tantivy);
        }
        if dir.join("fts5.sqlite3").is_file() {
            found.push(SearchEngineKind::SqliteFts5);
        }
        if dir.join(MEMORY_INDEX_FILENAME).is_file() {
            found.push(SearchEngineKind::MemoryBm25);
        }
        found
    }

    pub fn open(
        kind: SearchEngineKind,
        dir: &Path,
        options: &IndexOptions,
        read_only: bool,
        create_if_missing: bool,
    ) -> Result<Self> {
        match kind {
            SearchEngineKind::Tantivy => {
                #[cfg(feature = "tantivy")]
                {
                    Ok(Self::Tantivy(TantivyBackend::open(dir, options, read_only, create_if_missing)?))
                }
                #[cfg(not(feature = "tantivy"))]
                {
                    let _ = (dir, options, read_only, create_if_missing);
                    Err(crate::error::SearchError::Unsupported(
                        "tantivy engine is not enabled (compile libsearch with feature `tantivy`)".to_owned(),
                    ))
                }
            },
            SearchEngineKind::SqliteFts5 => {
                #[cfg(feature = "sqlite-fts5")]
                {
                    let _ = options;
                    Ok(Self::SqliteFts5(SqliteFts5Backend::open(dir, read_only, create_if_missing)?))
                }
                #[cfg(not(feature = "sqlite-fts5"))]
                {
                    let _ = (dir, options, read_only, create_if_missing);
                    Err(crate::error::SearchError::Unsupported(
                        "sqlite-fts5 engine is not enabled (compile libsearch with feature `sqlite-fts5`)"
                            .to_owned(),
                    ))
                }
            },
            SearchEngineKind::MemoryBm25 => {
                let _ = options;
                Ok(Self::MemoryBm25(MemoryBm25Backend::open(dir, read_only, create_if_missing)?))
            },
        }
    }

    pub fn in_memory(kind: SearchEngineKind, options: &IndexOptions) -> Result<Self> {
        match kind {
            SearchEngineKind::Tantivy => {
                #[cfg(feature = "tantivy")]
                {
                    Ok(Self::Tantivy(TantivyBackend::in_memory(options)?))
                }
                #[cfg(not(feature = "tantivy"))]
                {
                    let _ = options;
                    Err(crate::error::SearchError::Unsupported(
                        "tantivy engine is not enabled (compile libsearch with feature `tantivy`)".to_owned(),
                    ))
                }
            },
            SearchEngineKind::SqliteFts5 => {
                #[cfg(feature = "sqlite-fts5")]
                {
                    let _ = options;
                    Ok(Self::SqliteFts5(SqliteFts5Backend::in_memory()?))
                }
                #[cfg(not(feature = "sqlite-fts5"))]
                {
                    let _ = options;
                    Err(crate::error::SearchError::Unsupported(
                        "sqlite-fts5 engine is not enabled (compile libsearch with feature `sqlite-fts5`)"
                            .to_owned(),
                    ))
                }
            },
            SearchEngineKind::MemoryBm25 => {
                let _ = options;
                Ok(Self::MemoryBm25(MemoryBm25Backend::in_memory()))
            },
        }
    }

    pub fn kind(&self) -> SearchEngineKind {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(_) => SearchEngineKind::Tantivy,
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(_) => SearchEngineKind::SqliteFts5,
            Self::MemoryBm25(_) => SearchEngineKind::MemoryBm25,
        }
    }

    pub fn stage_upsert(&mut self, doc: &PreparedDocument) -> Result<()> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.stage_upsert(doc),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.stage_upsert(doc),
            Self::MemoryBm25(b) => b.stage_upsert(doc),
        }
    }

    pub fn stage_delete(&mut self, id: &str) -> Result<()> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.stage_delete(id),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.stage_delete(id),
            Self::MemoryBm25(b) => b.stage_delete(id),
        }
    }

    pub fn stage_clear(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.stage_clear(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.stage_clear(),
            Self::MemoryBm25(b) => b.stage_clear(),
        }
    }

    pub fn committed_generation(&self) -> u64 {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.committed_generation(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.committed_generation(),
            Self::MemoryBm25(b) => b.committed_generation(),
        }
    }

    pub fn commit_with_generation(&mut self, generation: u64) -> Result<()> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.commit_with_generation(generation),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.commit_with_generation(generation),
            Self::MemoryBm25(b) => b.commit_with_generation(generation),
        }
    }

    pub fn reload_reader(&self) -> Result<()> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.reload_reader(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(_) => Ok(()),
            Self::MemoryBm25(_) => Ok(()),
        }
    }

    pub fn is_writer_poisoned(&self) -> bool {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.is_writer_poisoned(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(_) => false,
            Self::MemoryBm25(_) => false,
        }
    }

    pub fn get(&self, id: &str) -> Result<Option<RawStoredDocument>> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.get(id),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.get(id),
            Self::MemoryBm25(b) => b.get(id),
        }
    }

    pub fn get_many<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
    ) -> Result<HashMap<String, RawStoredDocument>> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.get_many(ids),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.get_many(ids),
            Self::MemoryBm25(b) => b.get_many(ids),
        }
    }

    pub fn search(&self, query_text: &str, options: &SearchOptions) -> Result<LexicalSearchResult> {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.search(query_text, options),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.search(query_text, options),
            Self::MemoryBm25(b) => b.search(query_text, options),
        }
    }

    pub fn stats_counts(&self) -> (u64, u32) {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.stats_counts(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.stats_counts(),
            Self::MemoryBm25(b) => b.stats_counts(),
        }
    }

    pub fn close(&mut self) {
        match self {
            #[cfg(feature = "tantivy")]
            Self::Tantivy(b) => b.close(),
            #[cfg(feature = "sqlite-fts5")]
            Self::SqliteFts5(b) => b.close(),
            Self::MemoryBm25(b) => b.close(),
        }
    }
}
