//! Tantivy BM25 local full-text search backend.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tantivy::collector::{Count, FacetCollector, TopDocs};
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, MmapDirectory, WatchCallback, WatchHandle, WritePtr,
};
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, EmptyQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, QueryParser,
    RangeQuery, RegexQuery, TermQuery,
};
use tantivy::schema::{Facet, IndexRecordOption, OwnedValue, Schema, TantivyDocument, Term, Value};
use tantivy::snippet::SnippetGenerator;
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy};

use crate::engine::common::{
    ClauseKind, FieldScope, LexicalHit, LexicalSearchResult, ParsedQuery, PreparedDocument, QueryClause,
    QueryExpr, RawStoredDocument, build_clauses_snippet, build_phrase_snippet, build_scoped_analyzed_snippet,
    build_single_cjk_snippet, edit_distance, parse_standard_query_with, reject_symlinks_in_dir,
    resolve_snippet_max_chars, window_snippet,
};
use crate::error::{Result, SearchError};
use crate::schema::{SearchFields, build_schema, normalize_facet_path, resolve_fields};
use crate::tokenizer::{
    AnalyzedSlots, AnalyzedToken, CJK_GAP_TOKEN, MAX_TOKEN_BYTES, MULTILINGUAL_TOKENIZER_NAME,
    build_multilingual_analyzer, segment_raw_with_gaps,
};
use crate::types::{FacetCount, IndexOptions, SearchFilter, SearchMode, SearchOptions, SnippetInfo};

const DEFAULT_WRITER_HEAP_BYTES: usize = 32 * 1024 * 1024;
const MIN_WRITER_HEAP_BYTES: usize = 15 * 1024 * 1024;
const DEFAULT_LIMIT: usize = 10;
const DEFAULT_SNIPPET_MAX_CHARS: usize = 160;

fn is_safe_single_filename(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(
        (comps.next(), comps.next()),
        (Some(std::path::Component::Normal(name)), None) if !name.is_empty()
    )
}

/// Returns `true` only for Tantivy-owned segment component files (`<32-hex>.{idx,pos,term,store,fast,fieldnorm}`
/// or `<32-hex>.<opstamp>.del`), ensuring Tantivy GC can never delete `vectors.bin`,
/// `vectors.bin.pending`, `.libsearch.lock`, or any non-segment file.
fn is_tantivy_segment_component_file(path: &Path) -> bool {
    if !is_safe_single_filename(path) {
        return false;
    }
    let Some(name) = path.to_str() else {
        return false;
    };
    let Some((stem, rest)) = name.split_once('.') else {
        return false;
    };
    if stem.len() != 32
        || !stem
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return false;
    }
    if matches!(rest, "idx" | "pos" | "term" | "store" | "fast" | "fieldnorm") {
        return true;
    }
    if let Some((opstamp, ext)) = rest.split_once('.')
        && ext == "del"
        && !opstamp.is_empty()
        && opstamp.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    false
}

fn validate_managed_json(root_dir: &Path) -> Result<()> {
    let managed_path = root_dir.join(".managed.json");
    if !managed_path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read_to_string(&managed_path)?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        SearchError::CorruptIndex(format!("invalid tantivy `.managed.json` manifest: {err}"))
    })?;
    let Some(entries) = parsed.as_array() else {
        return Err(SearchError::CorruptIndex(
            "invalid tantivy `.managed.json` manifest: expected JSON array".to_owned(),
        ));
    };
    for entry in entries {
        let Some(rel) = entry.as_str() else {
            return Err(SearchError::CorruptIndex(
                "invalid tantivy `.managed.json` entry: expected path string".to_owned(),
            ));
        };
        if rel != "meta.json" && !is_tantivy_segment_component_file(Path::new(rel)) {
            return Err(SearchError::AccessDenied {
                message: format!("refusing non-segment or out-of-root entry `{rel}` in `.managed.json`"),
                capability: "fs.write".to_owned(),
                target: rel.to_owned(),
            });
        }
    }
    Ok(())
}

/// Confined `Directory` wrapper around `MmapDirectory` that:
/// 1. Rejects any path outside the index root (such as `..`, absolute, or nested paths).
/// 2. Restricts `delete()` strictly to Tantivy segment component files so GC cannot delete
///    `vectors.bin`, `vectors.bin.pending`, or `.libsearch.lock`.
/// 3. Verifies the bound root directory identity before every write, delete, sync, or lock so
///    background indexing/merging threads cannot touch a replaced directory at the same path.
/// 4. Blocks all writes and `.tantivy-meta.lock` creation when `read_only = true`.
#[derive(Debug, Clone)]
struct SafeMmapDirectory {
    inner: MmapDirectory,
    root_dir: PathBuf,
    canonical_root: PathBuf,
    #[cfg(unix)]
    root_identity: (u64, u64),
    read_only: bool,
}

impl SafeMmapDirectory {
    fn new(inner: MmapDirectory, root_dir: &Path, read_only: bool) -> Result<Self> {
        let canonical_root = std::fs::canonicalize(root_dir)?;
        #[cfg(unix)]
        let root_identity = {
            use std::os::unix::fs::MetadataExt;
            let meta = std::fs::symlink_metadata(root_dir)?;
            (meta.dev(), meta.ino())
        };
        Ok(Self {
            inner,
            root_dir: root_dir.to_path_buf(),
            canonical_root,
            #[cfg(unix)]
            root_identity,
            read_only,
        })
    }

    fn verify_root_identity(&self) -> std::io::Result<()> {
        let meta = std::fs::symlink_metadata(&self.root_dir)?;
        if meta.file_type().is_symlink() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "tantivy index root replaced by symlink",
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != self.root_identity {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "tantivy index root directory was replaced after open",
                ));
            }
        }
        let current = std::fs::canonicalize(&self.root_dir)?;
        if current != self.canonical_root {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "tantivy index root canonical path changed after open",
            ));
        }
        Ok(())
    }
}

impl Directory for SafeMmapDirectory {
    fn get_file_handle(&self, path: &Path) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        if !is_safe_single_filename(path) {
            return Err(OpenReadError::IoError {
                io_error: Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "path escapes tantivy index root",
                )),
                filepath: path.to_path_buf(),
            });
        }
        self.inner.get_file_handle(path)
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        if self.read_only || !is_tantivy_segment_component_file(path) {
            return Err(DeleteError::IoError {
                io_error: Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    if self.read_only {
                        "directory opened read-only"
                    } else {
                        "refusing to delete non-segment or out-of-root file from tantivy directory"
                    },
                )),
                filepath: path.to_path_buf(),
            });
        }
        if let Err(err) = self.verify_root_identity() {
            return Err(DeleteError::IoError {
                io_error: Arc::new(err),
                filepath: path.to_path_buf(),
            });
        }
        self.inner.delete(path)
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        if !is_safe_single_filename(path) {
            return Err(OpenReadError::IoError {
                io_error: Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "path escapes tantivy index root",
                )),
                filepath: path.to_path_buf(),
            });
        }
        self.inner.exists(path)
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        if self.read_only || !is_safe_single_filename(path) {
            return Err(OpenWriteError::IoError {
                io_error: Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    if self.read_only {
                        "directory opened read-only"
                    } else {
                        "refusing to write path outside tantivy index root"
                    },
                )),
                filepath: path.to_path_buf(),
            });
        }
        if let Err(err) = self.verify_root_identity() {
            return Err(OpenWriteError::IoError {
                io_error: Arc::new(err),
                filepath: path.to_path_buf(),
            });
        }
        self.inner.open_write(path)
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        if !is_safe_single_filename(path) {
            return Err(OpenReadError::IoError {
                io_error: Arc::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "path escapes tantivy index root",
                )),
                filepath: path.to_path_buf(),
            });
        }
        self.inner.atomic_read(path)
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> std::io::Result<()> {
        if self.read_only || !is_safe_single_filename(path) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                if self.read_only {
                    "directory opened read-only"
                } else {
                    "refusing to write path outside tantivy index root"
                },
            ));
        }
        self.verify_root_identity()?;
        self.inner.atomic_write(path, data)
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        if self.read_only {
            Ok(())
        } else {
            self.verify_root_identity()?;
            self.inner.sync_directory()
        }
    }

    fn acquire_lock(&self, lock: &Lock) -> std::result::Result<DirectoryLock, LockError> {
        if self.read_only {
            Ok(DirectoryLock::from(Box::new(())))
        } else {
            if let Err(err) = self.verify_root_identity() {
                return Err(LockError::IoError(Arc::new(err)));
            }
            self.inner.acquire_lock(lock)
        }
    }

    fn watch(&self, watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        if self.read_only {
            Ok(WatchHandle::empty())
        } else {
            self.inner.watch(watch_callback)
        }
    }
}

pub(crate) struct TantivyBackend {
    _schema: Schema,
    fields: SearchFields,
    index: Index,
    reader: IndexReader,
    pinned_generation: Option<u64>,
    writer: Option<IndexWriter>,
    writer_poisoned: bool,
}

impl TantivyBackend {
    pub fn open(
        root_dir: &Path,
        options: &IndexOptions,
        read_only: bool,
        create_if_missing: bool,
    ) -> Result<Self> {
        if root_dir.exists() {
            reject_symlinks_in_dir(root_dir)?;
        }
        let exists = root_dir.join("meta.json").is_file();
        if !exists && !create_if_missing {
            return Err(SearchError::NotFound(format!(
                "search index does not exist at `{}`",
                root_dir.display()
            )));
        }

        let (index, schema, fields) = if exists {
            validate_managed_json(root_dir)?;
            let mmap = MmapDirectory::open(root_dir).map_err(|err| SearchError::Io(err.to_string()))?;
            let index = Index::open(SafeMmapDirectory::new(mmap, root_dir, read_only)?)?;
            let schema = index.schema();
            let fields = resolve_fields(&schema)?;
            (index, schema, fields)
        } else {
            if read_only {
                return Err(SearchError::ReadOnly(
                    "cannot create a new search index in read-only mode".to_owned(),
                ));
            }
            std::fs::create_dir_all(root_dir)?;
            let (schema, fields) = build_schema();
            let directory = MmapDirectory::open(root_dir).map_err(|err| SearchError::Io(err.to_string()))?;
            let index = Index::create(
                SafeMmapDirectory::new(directory, root_dir, false)?,
                schema.clone(),
                tantivy::IndexSettings::default(),
            )?;
            (index, schema, fields)
        };

        index
            .tokenizers()
            .register(MULTILINGUAL_TOKENIZER_NAME, build_multilingual_analyzer());

        let (reader, pinned_generation) = if read_only {
            // Bind `reader` to an exact committed snapshot (generation, opstamp, and segment set),
            // retrying if a concurrent writer commits or garbage-collects merged segments mid-open.
            let mut pinned = None;
            let mut last_err: Option<SearchError> = None;
            for _ in 0..6 {
                let before = read_tantivy_snapshot_id(&index)?;
                match index
                    .reader_builder()
                    .reload_policy(ReloadPolicy::Manual)
                    .try_into()
                {
                    Ok(candidate) => {
                        let after = read_tantivy_snapshot_id(&index)?;
                        if before == after {
                            pinned = Some((candidate, before.0));
                            break;
                        }
                    },
                    Err(err) => {
                        let is_missing_seg = matches!(
                            &err,
                            tantivy::TantivyError::OpenReadError(OpenReadError::FileDoesNotExist(_))
                        ) || matches!(
                            &err,
                            tantivy::TantivyError::IoError(io_err)
                                if io_err.kind() == std::io::ErrorKind::NotFound
                        );
                        if is_missing_seg
                            && let Ok(after) = read_tantivy_snapshot_id(&index)
                            && after != before
                        {
                            last_err = Some(SearchError::from(err));
                            continue;
                        }
                        return Err(SearchError::from(err));
                    },
                }
            }
            let Some((r, g)) = pinned else {
                return Err(last_err.unwrap_or_else(|| {
                    SearchError::Engine(
                        "concurrent commit prevented opening a consistent read-only tantivy snapshot"
                            .to_owned(),
                    )
                }));
            };
            (r, Some(g))
        } else {
            let r = index
                .reader_builder()
                .reload_policy(ReloadPolicy::Manual)
                .try_into()?;
            (r, None)
        };

        let writer = if read_only {
            None
        } else {
            let heap = resolve_writer_heap(options.writer_heap_bytes);
            Some(index.writer(heap)?)
        };

        Ok(Self {
            _schema: schema,
            fields,
            index,
            reader,
            pinned_generation,
            writer,
            writer_poisoned: false,
        })
    }

    pub fn in_memory(options: &IndexOptions) -> Result<Self> {
        let (schema, fields) = build_schema();
        let index = Index::create_in_ram(schema.clone());
        index
            .tokenizers()
            .register(MULTILINGUAL_TOKENIZER_NAME, build_multilingual_analyzer());

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        let heap = resolve_writer_heap(options.writer_heap_bytes);
        let writer = index.writer(heap)?;

        Ok(Self {
            _schema: schema,
            fields,
            index,
            reader,
            pinned_generation: None,
            writer: Some(writer),
            writer_poisoned: false,
        })
    }

    pub fn is_writer_poisoned(&self) -> bool {
        self.writer_poisoned
    }

    pub fn committed_generation(&self) -> u64 {
        if let Some(pinned) = self.pinned_generation {
            return pinned;
        }
        read_tantivy_generation(&self.index).unwrap_or(0)
    }

    pub fn stage_upsert(&mut self, doc: &PreparedDocument) -> Result<()> {
        self.ensure_writer_healthy()?;
        let mut tantivy_doc = TantivyDocument::default();
        tantivy_doc.add_text(self.fields.id, &doc.id);
        tantivy_doc.add_text(self.fields.title, &doc.title);
        tantivy_doc.add_text(self.fields.body, &doc.body);
        for tag in &doc.tags {
            tantivy_doc.add_text(self.fields.tags, tag);
        }
        if let Some(cat) = &doc.category {
            let facet = Facet::from_text(cat).map_err(|err| {
                SearchError::InvalidArgument(format!("invalid category facet `{cat}`: {err}"))
            })?;
            tantivy_doc.add_facet(self.fields.category, facet);
        }
        if let Some(ts) = doc.timestamp {
            tantivy_doc.add_i64(self.fields.timestamp, ts);
        }
        if let Some(meta_json) = &doc.metadata_json {
            tantivy_doc.add_text(self.fields.metadata_json, meta_json);
        }

        let id_term = Term::from_field_text(self.fields.id, &doc.id);
        if let Some(writer) = self.writer.as_mut() {
            writer.delete_term(id_term);
            writer.add_document(tantivy_doc)?;
        }
        Ok(())
    }

    pub fn stage_delete(&mut self, id: &str) -> Result<()> {
        self.ensure_writer_healthy()?;
        let id_term = Term::from_field_text(self.fields.id, id);
        if let Some(writer) = self.writer.as_mut() {
            writer.delete_term(id_term);
        }
        Ok(())
    }

    pub fn stage_clear(&mut self) -> Result<()> {
        self.ensure_writer_healthy()?;
        if let Some(writer) = self.writer.as_mut() {
            // Roll back any buffered uncommitted ops so they cannot be flushed after delete_all_documents.
            // If `rollback()` fails after releasing the directory lock, poison & drop the writer so a
            // subsequent `rollback()` cannot panic inside Tantivy.
            if let Err(err) = writer.rollback() {
                self.writer_poisoned = true;
                self.writer = None;
                return Err(SearchError::from(err));
            }
            writer.delete_all_documents()?;
        }
        Ok(())
    }

    pub fn commit_with_generation(&mut self, generation: u64) -> Result<()> {
        self.ensure_writer_healthy()?;
        if let Some(writer) = self.writer.as_mut() {
            let commit_res = (|| -> tantivy::Result<()> {
                let mut prepared = writer.prepare_commit()?;
                prepared.set_payload(&generation.to_string());
                prepared.commit()?;
                Ok(())
            })();
            if let Err(err) = commit_res {
                // Tantivy's `prepare_commit` consumes indexing worker state; if it fails before
                // committing `generation`, poison the writer so a retry cannot commit an empty
                // lexical batch alongside staged vectors.
                if self.committed_generation() != generation {
                    self.writer_poisoned = true;
                    self.writer = None;
                }
                return Err(SearchError::from(err));
            }
        }
        Ok(())
    }

    fn ensure_writer_healthy(&self) -> Result<()> {
        if self.writer_poisoned {
            return Err(SearchError::Engine(
                "tantivy writer failed during a previous commit; close and reopen the index before retrying"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    pub fn reload_reader(&self) -> Result<()> {
        self.reader.reload()?;
        Ok(())
    }

    pub fn get(&self, id: &str) -> Result<Option<RawStoredDocument>> {
        let searcher = self.reader.searcher();
        let query = TermQuery::new(Term::from_field_text(self.fields.id, id), IndexRecordOption::Basic);
        let top = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
        let Some((_, addr)) = top.into_iter().next() else {
            return Ok(None);
        };
        let doc = searcher.doc::<TantivyDocument>(addr)?;
        Ok(Some(self.decode_document(&doc)))
    }

    pub fn get_many<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
    ) -> Result<HashMap<String, RawStoredDocument>> {
        let unique: HashSet<&str> = ids.collect();
        if unique.is_empty() {
            return Ok(HashMap::new());
        }
        let searcher = self.reader.searcher();
        let mut map = HashMap::with_capacity(unique.len());
        for id in unique {
            let query = TermQuery::new(Term::from_field_text(self.fields.id, id), IndexRecordOption::Basic);
            let top = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
            if let Some((_, addr)) = top.into_iter().next() {
                let raw = searcher.doc::<TantivyDocument>(addr)?;
                let doc = self.decode_document(&raw);
                map.insert(doc.id.clone(), doc);
            }
        }
        Ok(map)
    }

    pub fn search(&self, query_text: &str, options: &SearchOptions) -> Result<LexicalSearchResult> {
        let limit = options.limit.map_or(DEFAULT_LIMIT, |n| n as usize);
        let offset = options.offset.unwrap_or(0) as usize;
        let mode = options.mode.unwrap_or(SearchMode::Standard);
        let include_snippets = options.include_snippets.unwrap_or(true);
        let snippet_max_chars =
            resolve_snippet_max_chars(options.snippet_max_chars, DEFAULT_SNIPPET_MAX_CHARS)?;
        let fuzzy_distance = options.fuzzy_distance.unwrap_or(1);
        let fuzzy_transposition = options.fuzzy_transposition.unwrap_or(true);

        let lexical_query =
            self.build_lexical_query(query_text, mode, fuzzy_distance, fuzzy_transposition)?;
        let combined_query = self.apply_filter(lexical_query, options.filter.as_ref())?;

        let searcher = self.reader.searcher();
        let num_docs = usize::try_from(searcher.num_docs()).unwrap_or(usize::MAX);
        // Cap TopDocs allocation to live document count so extreme `limit` / `offset` values
        // cannot allocate gigabytes inside Tantivy's TopDocs collector.
        let effective_limit = if offset >= num_docs {
            0
        } else {
            limit.min(num_docs - offset)
        };
        let normalized_facet_prefix = match options.facet_prefix.as_deref() {
            Some(raw) => Some(normalize_facet_path(raw)?),
            None => None,
        };

        let (top_docs, total_hits, facets) = if let Some(prefix) = &normalized_facet_prefix {
            let mut facet_collector = FacetCollector::for_field("category");
            facet_collector.add_facet(prefix.as_str());
            if effective_limit == 0 {
                let (count, facet_counts) = searcher.search(&combined_query, &(Count, facet_collector))?;
                (Vec::new(), count as u64, collect_facets(&facet_counts, prefix))
            } else {
                let (top, count, facet_counts) = searcher.search(
                    &combined_query,
                    &(
                        TopDocs::with_limit(effective_limit)
                            .and_offset(offset)
                            .order_by_score(),
                        Count,
                        facet_collector,
                    ),
                )?;
                (top, count as u64, collect_facets(&facet_counts, prefix))
            }
        } else if effective_limit == 0 {
            let count = searcher.search(&combined_query, &Count)?;
            (Vec::new(), count as u64, Vec::new())
        } else {
            let (top, count) = searcher.search(
                &combined_query,
                &(
                    TopDocs::with_limit(effective_limit)
                        .and_offset(offset)
                        .order_by_score(),
                    Count,
                ),
            )?;
            (top, count as u64, Vec::new())
        };

        let trimmed = query_text.trim();
        let parsed_standard = if mode == SearchMode::Standard && !trimmed.is_empty() {
            parse_standard_query_with(trimmed, &analyze_tantivy_detailed).ok()
        } else {
            None
        };
        let parsed_custom_standard = parsed_standard.and_then(|p| {
            let needs_custom = p
                .all_clauses()
                .iter()
                .any(|c| matches!(c.kind, ClauseKind::SingleCjk(_) | ClauseKind::Phrase(_)));
            needs_custom.then_some(p)
        });
        let single_cjk = parsed_custom_standard
            .as_ref()
            .and_then(ParsedQuery::sole_single_cjk);

        // Use our exact token/phrase/CJK snippet builder whenever Tantivy's `SnippetGenerator`
        // would miss expanded terms (Fuzzy/Prefix/RegexQuery) or highlight non-phrase word matches.
        let use_custom_snippet = parsed_custom_standard.is_some()
            || matches!(mode, SearchMode::Fuzzy | SearchMode::Prefix | SearchMode::Phrase);
        let phrase_snippet_terms: Vec<(usize, String)> =
            if mode == SearchMode::Phrase && include_snippets && !trimmed.is_empty() {
                let slots = analyze_tantivy_detailed(trimmed);
                if !slots.filtered_positions.is_empty() {
                    Vec::new()
                } else if let Some(first) = slots.tokens.first() {
                    let base = first.position;
                    slots
                        .tokens
                        .into_iter()
                        .map(|t| (t.position - base, t.text))
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
        let custom_tokens: Vec<String> = if matches!(mode, SearchMode::Fuzzy | SearchMode::Prefix)
            && include_snippets
            && !trimmed.is_empty()
        {
            analyze_tantivy_terms(trimmed)
                .into_iter()
                .map(|(_, t)| t)
                .collect()
        } else {
            Vec::new()
        };

        let snippet_generators =
            if include_snippets && !trimmed.is_empty() && !top_docs.is_empty() && !use_custom_snippet {
                // Ask Tantivy for a generous fragment window and apply exact char-based windowing afterwards.
                let generator_budget = snippet_max_chars.saturating_mul(4).max(160);
                let mut body_gen = SnippetGenerator::create(&searcher, &*combined_query, self.fields.body)?;
                body_gen.set_max_num_chars(generator_budget);
                let mut title_gen = SnippetGenerator::create(&searcher, &*combined_query, self.fields.title)?;
                title_gen.set_max_num_chars(generator_budget);
                Some((body_gen, title_gen))
            } else {
                None
            };

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, addr) in top_docs {
            if !score.is_finite() {
                return Err(SearchError::InvalidArgument(
                    "query produced a non-finite relevance score".to_owned(),
                ));
            }
            let raw_doc = searcher.doc::<TantivyDocument>(addr)?;
            let document = self.decode_document(&raw_doc);
            let snippet = if !include_snippets || trimmed.is_empty() {
                None
            } else if let Some((field, ch)) = single_cjk {
                build_single_cjk_snippet(&document.title, &document.body, field, ch, snippet_max_chars)
            } else if let Some(ref parsed) = parsed_custom_standard {
                let positive: Vec<QueryClause> = parsed.positive_clauses().into_iter().cloned().collect();
                build_clauses_snippet(
                    &document.title,
                    &document.body,
                    &analyze_tantivy_detailed,
                    &positive,
                    snippet_max_chars,
                )
            } else if use_custom_snippet {
                match mode {
                    SearchMode::Phrase => build_phrase_snippet(
                        &document.title,
                        &document.body,
                        &analyze_tantivy_detailed,
                        &phrase_snippet_terms,
                        snippet_max_chars,
                    ),
                    SearchMode::Prefix => build_scoped_analyzed_snippet(
                        &document.title,
                        &document.body,
                        &analyze_tantivy_tokens,
                        &|_, tok| custom_tokens.iter().any(|p| tok.starts_with(p)),
                        snippet_max_chars,
                    ),
                    SearchMode::Fuzzy => {
                        let max_d = fuzzy_distance as usize;
                        build_scoped_analyzed_snippet(
                            &document.title,
                            &document.body,
                            &analyze_tantivy_tokens,
                            &|_, tok| {
                                custom_tokens
                                    .iter()
                                    .any(|qt| edit_distance(qt, tok, max_d, fuzzy_transposition).is_some())
                            },
                            snippet_max_chars,
                        )
                    },
                    _ => None,
                }
            } else {
                snippet_generators.as_ref().and_then(|(body_gen, title_gen)| {
                    build_snippet_info(body_gen, title_gen, &raw_doc, snippet_max_chars)
                })
            };
            hits.push(LexicalHit {
                id: document.id.clone(),
                score: f64::from(score),
                snippet,
                document,
            });
        }

        Ok(LexicalSearchResult {
            hits,
            total_hits,
            facets,
        })
    }

    pub fn stats_counts(&self) -> (u64, u32) {
        let searcher = self.reader.searcher();
        let segment_readers = searcher.segment_readers();
        let document_count: u64 = segment_readers.iter().map(|r| u64::from(r.num_docs())).sum();
        let segment_count = segment_readers.len() as u32;
        (document_count, segment_count)
    }

    pub fn close(&mut self) {
        self.writer = None;
    }

    fn build_lexical_query(
        &self,
        query_text: &str,
        mode: SearchMode,
        fuzzy_distance: u16,
        fuzzy_transposition: bool,
    ) -> Result<Box<dyn Query>> {
        let trimmed = query_text.trim();
        if trimmed.is_empty() {
            return Ok(Box::new(AllQuery));
        }
        match mode {
            SearchMode::Standard => {
                validate_query_boosts(trimmed)?;
                // Parse with our parenthesized AST using Tantivy's own Snowball analyzer so
                // single-CJK clauses (including `京 AND (alpha OR beta)` and `title:(京 OR alpha)`),
                // boosts, inner negations, unsatisfiable terms, and dropped conjunctions work accurately.
                let parsed = parse_standard_query_with(trimmed, &analyze_tantivy_detailed)?;
                if parsed.unsatisfiable && trimmed != "*" {
                    return Ok(Box::new(EmptyQuery));
                }
                let has_single_cjk = parsed
                    .all_clauses()
                    .iter()
                    .any(|c| matches!(c.kind, ClauseKind::SingleCjk(_)));
                let needs_ast = has_single_cjk
                    || parsed.needs_ast_eval()
                    || (parsed.had_dropped_conjunction && !trimmed.contains(['[', ']', '{', '}']));
                if needs_ast {
                    return self.build_parsed_tantivy_query(&parsed);
                }
                let mut parser =
                    QueryParser::for_index(&self.index, vec![self.fields.title, self.fields.body]);
                parser.set_field_boost(self.fields.title, 2.0);
                parser.set_field_boost(self.fields.body, 1.0);
                Ok(parser.parse_query(trimmed)?)
            },
            SearchMode::Fuzzy => {
                if fuzzy_distance > 2 {
                    return Err(SearchError::InvalidArgument("fuzzy_distance must be 0, 1, or 2".to_owned()));
                }
                let distance = fuzzy_distance as u8;
                let tokens = analyze_tantivy_terms(trimmed);
                if tokens.is_empty() {
                    return Ok(Box::new(EmptyQuery));
                }
                let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(tokens.len() * 2);
                for (_, text) in tokens {
                    let title_q: Box<dyn Query> = Box::new(BoostQuery::new(
                        Box::new(FuzzyTermQuery::new(
                            Term::from_field_text(self.fields.title, &text),
                            distance,
                            fuzzy_transposition,
                        )),
                        2.0,
                    ));
                    let body_q: Box<dyn Query> = Box::new(FuzzyTermQuery::new(
                        Term::from_field_text(self.fields.body, &text),
                        distance,
                        fuzzy_transposition,
                    ));
                    clauses.push((Occur::Should, title_q));
                    clauses.push((Occur::Should, body_q));
                }
                Ok(Box::new(BooleanQuery::new(clauses)))
            },
            SearchMode::Phrase => {
                let detailed = analyze_tantivy_detailed(trimmed);
                if detailed.tokens.is_empty() || !detailed.filtered_positions.is_empty() {
                    return Ok(Box::new(EmptyQuery));
                }
                let tokens = analyze_tantivy_terms_with_gaps(trimmed);
                if tokens.is_empty() {
                    return Ok(Box::new(EmptyQuery));
                }
                let title_q = build_field_phrase_query(self.fields.title, &tokens, 2.0);
                let body_q = build_field_phrase_query(self.fields.body, &tokens, 1.0);
                Ok(Box::new(BooleanQuery::new(vec![
                    (Occur::Should, title_q),
                    (Occur::Should, body_q),
                ])))
            },
            SearchMode::Prefix => {
                let tokens = analyze_tantivy_terms(trimmed);
                if tokens.is_empty() {
                    return Ok(Box::new(EmptyQuery));
                }
                let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(tokens.len());
                for (_, text) in tokens {
                    let title_q: Box<dyn Query> = Box::new(BoostQuery::new(
                        Box::new(FuzzyTermQuery::new_prefix(
                            Term::from_field_text(self.fields.title, &text),
                            0,
                            false,
                        )),
                        2.0,
                    ));
                    let body_q: Box<dyn Query> = Box::new(FuzzyTermQuery::new_prefix(
                        Term::from_field_text(self.fields.body, &text),
                        0,
                        false,
                    ));
                    clauses.push((
                        Occur::Must,
                        Box::new(BooleanQuery::new(vec![(Occur::Should, title_q), (Occur::Should, body_q)])),
                    ));
                }
                Ok(Box::new(BooleanQuery::new(clauses)))
            },
        }
    }

    fn build_parsed_tantivy_query(&self, parsed: &ParsedQuery) -> Result<Box<dyn Query>> {
        if parsed.unsatisfiable {
            return Ok(Box::new(EmptyQuery));
        }
        if parsed.is_match_all {
            return Ok(Box::new(AllQuery));
        }
        let mut top_clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        for expr in &parsed.must {
            top_clauses.push((Occur::Must, self.expr_to_tantivy(expr)?));
        }
        for expr in &parsed.must_not {
            top_clauses.push((Occur::MustNot, self.expr_to_tantivy(expr)?));
        }
        if !parsed.should.is_empty() {
            let mut should_queries: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(parsed.should.len());
            for expr in &parsed.should {
                should_queries.push((Occur::Should, self.expr_to_tantivy(expr)?));
            }
            let should_union: Box<dyn Query> = if should_queries.len() == 1 {
                should_queries.pop().expect("single should").1
            } else {
                Box::new(BooleanQuery::new(should_queries))
            };
            let occur = if parsed.must.is_empty() {
                Occur::Must
            } else {
                Occur::Should
            };
            top_clauses.push((occur, should_union));
        } else if parsed.must.is_empty() {
            top_clauses.push((Occur::Must, Box::new(AllQuery)));
        }
        Ok(Box::new(BooleanQuery::new(top_clauses)))
    }

    fn expr_to_tantivy(&self, expr: &QueryExpr) -> Result<Box<dyn Query>> {
        match expr {
            QueryExpr::Clause(c) => self.clause_to_tantivy(c),
            QueryExpr::MatchAll => Ok(Box::new(AllQuery)),
            QueryExpr::And(children) => {
                if children.len() == 1 {
                    return self.expr_to_tantivy(&children[0]);
                }
                let mut clauses = Vec::with_capacity(children.len() + 1);
                let mut has_positive = false;
                for child in children {
                    if let QueryExpr::Not(inner) = child {
                        clauses.push((Occur::MustNot, self.expr_to_tantivy(inner)?));
                    } else {
                        has_positive = true;
                        clauses.push((Occur::Must, self.expr_to_tantivy(child)?));
                    }
                }
                if !has_positive {
                    clauses.push((Occur::Must, Box::new(AllQuery)));
                }
                Ok(Box::new(BooleanQuery::new(clauses)))
            },
            QueryExpr::Or(children) => {
                if children.len() == 1 {
                    return self.expr_to_tantivy(&children[0]);
                }
                let mut clauses = Vec::with_capacity(children.len());
                for child in children {
                    clauses.push((Occur::Should, self.expr_to_tantivy(child)?));
                }
                Ok(Box::new(BooleanQuery::new(clauses)))
            },
            QueryExpr::Not(inner) => Ok(Box::new(BooleanQuery::new(vec![
                (Occur::Must, Box::new(AllQuery)),
                (Occur::MustNot, self.expr_to_tantivy(inner)?),
            ]))),
        }
    }

    fn clause_to_tantivy(&self, clause: &QueryClause) -> Result<Box<dyn Query>> {
        let user_boost = clause.boost.unwrap_or(1.0);
        let for_field = |f: tantivy::schema::Field, field_boost: f32| -> Result<Box<dyn Query>> {
            let boost = field_boost * user_boost;
            let base: Box<dyn Query> = match &clause.kind {
                ClauseKind::Term(t) => {
                    Box::new(TermQuery::new(Term::from_field_text(f, t), IndexRecordOption::WithFreqs))
                },
                ClauseKind::Phrase(terms) => {
                    let expanded = expand_phrase_gaps(terms);
                    return Ok(build_field_phrase_query(f, &expanded, boost));
                },
                ClauseKind::Prefix(p) => {
                    Box::new(FuzzyTermQuery::new_prefix(Term::from_field_text(f, p), 0, false))
                },
                ClauseKind::SingleCjk(ch) => {
                    let pattern = format!(".?{ch}.?");
                    Box::new(RegexQuery::from_pattern(&pattern, f)?)
                },
            };
            if (boost - 1.0).abs() < f32::EPSILON {
                Ok(base)
            } else {
                Ok(Box::new(BoostQuery::new(base, boost)))
            }
        };

        match clause.field {
            FieldScope::Title => for_field(self.fields.title, 2.0),
            FieldScope::Body => for_field(self.fields.body, 1.0),
            FieldScope::Both => Ok(Box::new(BooleanQuery::new(vec![
                (Occur::Should, for_field(self.fields.title, 2.0)?),
                (Occur::Should, for_field(self.fields.body, 1.0)?),
            ]))),
        }
    }

    fn apply_filter(&self, base: Box<dyn Query>, filter: Option<&SearchFilter>) -> Result<Box<dyn Query>> {
        let Some(filter) = filter else {
            return Ok(base);
        };
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = vec![(Occur::Must, base)];

        if let Some(tags) = &filter.tags {
            for tag in tags {
                let q =
                    TermQuery::new(Term::from_field_text(self.fields.tags, tag), IndexRecordOption::Basic);
                clauses.push((Occur::Must, Box::new(q)));
            }
        }
        if let Some(cat_prefix) = &filter.category_prefix {
            let normalized = normalize_facet_path(cat_prefix)?;
            if normalized != "/" {
                let facet = Facet::from_text(&normalized).map_err(|err| {
                    SearchError::InvalidArgument(format!("invalid category_prefix `{cat_prefix}`: {err}"))
                })?;
                let q =
                    TermQuery::new(Term::from_facet(self.fields.category, &facet), IndexRecordOption::Basic);
                clauses.push((Occur::Must, Box::new(q)));
            }
        }
        if filter.timestamp_min.is_some() || filter.timestamp_max.is_some() {
            if let (Some(min), Some(max)) = (filter.timestamp_min, filter.timestamp_max)
                && min > max
            {
                return Err(SearchError::InvalidArgument(
                    "timestamp_min cannot be greater than timestamp_max".to_owned(),
                ));
            }
            let lower = filter.timestamp_min.map_or(Bound::Unbounded, |v| {
                Bound::Included(Term::from_field_i64(self.fields.timestamp, v))
            });
            let upper = filter.timestamp_max.map_or(Bound::Unbounded, |v| {
                Bound::Included(Term::from_field_i64(self.fields.timestamp, v))
            });
            clauses.push((Occur::Must, Box::new(RangeQuery::new(lower, upper))));
        }

        if clauses.len() == 1 {
            Ok(clauses.pop().expect("single clause").1)
        } else {
            Ok(Box::new(BooleanQuery::new(clauses)))
        }
    }

    fn decode_document(&self, doc: &TantivyDocument) -> RawStoredDocument {
        let id = first_text(doc, self.fields.id).unwrap_or_default();
        let title = first_text(doc, self.fields.title).unwrap_or_default();
        let body = first_text(doc, self.fields.body).unwrap_or_default();
        let tags = doc
            .get_all(self.fields.tags)
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let category = doc
            .get_first(self.fields.category)
            .and_then(|v| match OwnedValue::from(v) {
                OwnedValue::Facet(facet) => Some(facet.to_string()),
                _ => None,
            });
        let timestamp = doc.get_first(self.fields.timestamp).and_then(|v| v.as_i64());
        let metadata_json = first_text(doc, self.fields.metadata_json);

        RawStoredDocument {
            id,
            title,
            body,
            tags,
            category,
            timestamp,
            metadata_json,
        }
    }
}

fn read_tantivy_snapshot_id(index: &Index) -> Result<(u64, u64, Vec<String>)> {
    let metas = index.load_metas()?;
    let generation = match metas.payload {
        None => 0,
        Some(p) => p.parse::<u64>().map_err(|err| {
            SearchError::CorruptIndex(format!("invalid tantivy generation payload `{p}`: {err}"))
        })?,
    };
    let mut segs: Vec<String> = metas.segments.iter().map(|s| s.id().uuid_string()).collect();
    segs.sort();
    Ok((generation, metas.opstamp, segs))
}

fn read_tantivy_generation(index: &Index) -> Result<u64> {
    Ok(read_tantivy_snapshot_id(index)?.0)
}

fn validate_query_boosts(query: &str) -> Result<()> {
    let mut in_quotes = false;
    let bytes = query.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
            i += 1;
            continue;
        }
        if !in_quotes && bytes[i] == b'^' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && !bytes[end].is_ascii_whitespace() && !matches!(bytes[end], b'(' | b')')
            {
                end += 1;
            }
            if end > start {
                let raw = &query[start..end];
                if let Ok(val) = raw.parse::<f64>()
                    && (!val.is_finite() || val < 0.0 || val > 1e18)
                {
                    return Err(SearchError::InvalidArgument(format!(
                        "query boost `^{raw}` must be a finite non-negative number <= 1e18"
                    )));
                }
            }
            i = end;
            continue;
        }
        i += 1;
    }
    Ok(())
}

fn expand_phrase_gaps(terms: &[(usize, String)]) -> Vec<(usize, String)> {
    let mut out = Vec::with_capacity(terms.len());
    let mut prev_pos: Option<usize> = None;
    for (pos, text) in terms {
        if let Some(prev) = prev_pos
            && *pos > prev + 1
        {
            for gap_pos in (prev + 1)..*pos {
                out.push((gap_pos, CJK_GAP_TOKEN.to_owned()));
            }
        }
        out.push((*pos, text.clone()));
        prev_pos = Some(*pos);
    }
    out
}

fn first_text(doc: &TantivyDocument, field: tantivy::schema::Field) -> Option<String> {
    doc.get_first(field).and_then(|v| v.as_str()).map(str::to_owned)
}

fn resolve_writer_heap(requested: Option<u64>) -> usize {
    requested
        .and_then(|v| usize::try_from(v).ok())
        .map_or(DEFAULT_WRITER_HEAP_BYTES, |v| v.max(MIN_WRITER_HEAP_BYTES))
}

fn analyze_tantivy_detailed(text: &str) -> AnalyzedSlots {
    let (raw, cjk_gap_positions) = segment_raw_with_gaps(text);
    let filtered_positions: Vec<usize> = raw
        .iter()
        .filter(|t| t.text.len() > MAX_TOKEN_BYTES)
        .map(|t| t.position)
        .collect();
    let tokens = analyze_tantivy_tokens(text);
    AnalyzedSlots {
        tokens,
        cjk_gap_positions,
        filtered_positions,
    }
}

fn analyze_tantivy_tokens(text: &str) -> Vec<AnalyzedToken> {
    let mut analyzer = build_multilingual_analyzer();
    let mut stream = analyzer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        let tok = stream.token();
        if tok.text == CJK_GAP_TOKEN {
            continue;
        }
        out.push(AnalyzedToken {
            text: tok.text.clone(),
            position: tok.position,
            offset_from: tok.offset_from,
            offset_to: tok.offset_to,
        });
    }
    out
}

fn analyze_tantivy_terms(text: &str) -> Vec<(usize, String)> {
    analyze_tantivy_tokens(text)
        .into_iter()
        .map(|t| (t.position, t.text))
        .collect()
}

fn analyze_tantivy_terms_with_gaps(text: &str) -> Vec<(usize, String)> {
    let mut analyzer = build_multilingual_analyzer();
    let mut stream = analyzer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        let tok = stream.token();
        out.push((tok.position, tok.text.clone()));
    }
    out
}

fn build_field_phrase_query(
    field: tantivy::schema::Field,
    tokens: &[(usize, String)],
    boost: f32,
) -> Box<dyn Query> {
    let base: Box<dyn Query> = if tokens.len() == 1 {
        Box::new(TermQuery::new(
            Term::from_field_text(field, &tokens[0].1),
            IndexRecordOption::WithFreqs,
        ))
    } else {
        let terms: Vec<(usize, Term)> = tokens
            .iter()
            .map(|(pos, text)| (*pos, Term::from_field_text(field, text)))
            .collect();
        Box::new(PhraseQuery::new_with_offset(terms))
    };
    if (boost - 1.0).abs() < f32::EPSILON {
        base
    } else {
        Box::new(BoostQuery::new(base, boost))
    }
}

fn collect_facets(counts: &tantivy::collector::FacetCounts, prefix: &str) -> Vec<FacetCount> {
    let mut out: Vec<FacetCount> = counts
        .get(prefix)
        .map(|(facet, count)| FacetCount {
            path: facet.to_string(),
            count,
        })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.path.cmp(&b.path)));
    out
}

fn build_snippet_info(
    body_gen: &SnippetGenerator,
    title_gen: &SnippetGenerator,
    doc: &TantivyDocument,
    max_chars: usize,
) -> Option<SnippetInfo> {
    let body_snip = body_gen.snippet_from_doc(doc);
    let title_snip = title_gen.snippet_from_doc(doc);
    let snippet = if !body_snip.highlighted().is_empty() {
        body_snip
    } else if !title_snip.highlighted().is_empty() {
        title_snip
    } else if !body_snip.fragment().is_empty() {
        body_snip
    } else if !title_snip.fragment().is_empty() {
        title_snip
    } else {
        return None;
    };

    Some(window_snippet(snippet.fragment(), snippet.highlighted(), max_chars))
}
