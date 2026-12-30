//! Embedded SQLite FTS5 local full-text search backend (powered by bundled `rusqlite`).

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, params};

use crate::engine::common::{
    ClauseKind, FieldScope, LexicalHit, LexicalSearchResult, PreparedDocument, QueryClause, QueryExpr,
    RawStoredDocument, build_clauses_snippet, build_phrase_snippet, build_scoped_text_snippet,
    build_single_cjk_snippet, compute_facets, doc_matches_filter, edit_distance, parse_standard_query,
    reject_symlink, resolve_snippet_max_chars, validate_filter,
};
use crate::error::{Result, SearchError};
use crate::schema::normalize_facet_path;
use crate::tokenizer::{analyze_text, analyze_text_detailed};
use crate::types::{SearchMode, SearchOptions};

/// Filename used when persisting a SQLite FTS5 index inside an index directory.
pub(crate) const SQLITE_FILENAME: &str = "fts5.sqlite3";

const DEFAULT_LIMIT: usize = 10;
const DEFAULT_SNIPPET_MAX_CHARS: usize = 160;
/// Disjoint ASCII hex encoding in SQLite FTS5:
/// - Real user tokens: `t` + lowercase UTF-8 hex bytes (immune to `unicode61` symbol stripping,
///   preserving exact UTF-8 prefix order).
/// - True CJK separator gaps: bare `g`.
/// - Overlong tokens dropped by `MAX_TOKEN_BYTES`: bare `x` (preserves position spacing without
///   ever matching `g`).
const TOKEN_PREFIX: char = 't';
const CJK_GAP_SENTINEL: &str = "g";
const FILTERED_TOKEN_SENTINEL: &str = "x";
const TOKEN_ENCODING_KEY: &str = "token_encoding";
const TOKEN_ENCODING_VERSION: &str = "hex2";
const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_millis(5_000);

enum SqliteSnippetPlan {
    None,
    SingleCjk(FieldScope, char),
    Clauses(Vec<QueryClause>),
    Phrase(Vec<(usize, String)>),
    TokenMatcher(Box<dyn Fn(FieldScope, &str) -> bool>),
}

type ScoredMatch = (Vec<(RawStoredDocument, f64)>, SqliteSnippetPlan);

#[derive(Debug, Clone)]
enum PendingSqlOp {
    Upsert(PreparedDocument),
    Delete(String),
    Clear,
}

pub(crate) struct SqliteFts5Backend {
    conn: Option<Connection>,
    pending: Vec<PendingSqlOp>,
}

impl SqliteFts5Backend {
    pub fn open(root_dir: &Path, read_only: bool, create_if_missing: bool) -> Result<Self> {
        let db_path = root_dir.join(SQLITE_FILENAME);
        reject_symlink(&db_path)?;
        let exists = db_path.is_file();
        if !exists && !create_if_missing {
            return Err(SearchError::NotFound(format!(
                "sqlite-fts5 index does not exist at `{}`",
                root_dir.display()
            )));
        }

        // Convert to an absolute path and omit `SQLITE_OPEN_URI` so relative directory names
        // starting with `file:` are always opened as literal filesystem paths, never SQLite URIs.
        let abs_db_path = absolute_path(&db_path)?;

        let conn = if read_only {
            if !exists {
                return Err(SearchError::ReadOnly(
                    "cannot create a new sqlite-fts5 index in read-only mode".to_owned(),
                ));
            }
            // Copy one consistent snapshot inside a brief read transaction into a private
            // in-memory SQLite database and release the file lock immediately so long-lived
            // read-only handles never block concurrent writers or create -wal/-shm sidecars.
            snapshot_readonly_db(&abs_db_path)?
        } else {
            std::fs::create_dir_all(root_dir)?;
            let conn = Connection::open_with_flags(
                &abs_db_path,
                OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            conn.busy_timeout(SQLITE_BUSY_TIMEOUT)?;
            init_schema(&conn)?;
            ensure_token_encoding_migrated(&conn)?;
            conn
        };

        Ok(Self {
            conn: Some(conn),
            pending: Vec::new(),
        })
    }

    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        init_schema(&conn)?;
        ensure_token_encoding_migrated(&conn)?;
        Ok(Self {
            conn: Some(conn),
            pending: Vec::new(),
        })
    }

    fn conn(&self) -> Result<&Connection> {
        self.conn.as_ref().ok_or(SearchError::Closed)
    }

    fn conn_mut(&mut self) -> Result<&mut Connection> {
        self.conn.as_mut().ok_or(SearchError::Closed)
    }

    pub fn committed_generation(&self) -> u64 {
        self.conn
            .as_ref()
            .and_then(|conn| {
                conn.query_row("SELECT value FROM index_meta WHERE key = 'generation'", [], |row| {
                    row.get::<_, String>(0)
                })
                .ok()
            })
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
    }

    pub fn stage_upsert(&mut self, doc: &PreparedDocument) -> Result<()> {
        self.pending.push(PendingSqlOp::Upsert(doc.clone()));
        Ok(())
    }

    pub fn stage_delete(&mut self, id: &str) -> Result<()> {
        self.pending.push(PendingSqlOp::Delete(id.to_owned()));
        Ok(())
    }

    pub fn stage_clear(&mut self) -> Result<()> {
        self.pending.clear();
        self.pending.push(PendingSqlOp::Clear);
        Ok(())
    }

    pub fn commit_with_generation(&mut self, generation: u64) -> Result<()> {
        let pending = self.pending.clone();
        let tx = self.conn_mut()?.transaction()?;
        for op in &pending {
            match op {
                PendingSqlOp::Clear => {
                    tx.execute("DELETE FROM documents", [])?;
                    tx.execute("DELETE FROM documents_fts", [])?;
                    tx.execute("DELETE FROM doc_tags", [])?;
                },
                PendingSqlOp::Delete(id) => {
                    tx.execute("DELETE FROM documents WHERE id = ?1", params![id])?;
                    tx.execute("DELETE FROM documents_fts WHERE doc_id = ?1", params![id])?;
                    tx.execute("DELETE FROM doc_tags WHERE doc_id = ?1", params![id])?;
                },
                PendingSqlOp::Upsert(doc) => {
                    let title_tokens = join_analyzed_tokens(&doc.title);
                    let body_tokens = join_analyzed_tokens(&doc.body);
                    let tags_json = serde_json::to_string(&doc.tags)
                        .map_err(|err| SearchError::Engine(err.to_string()))?;

                    tx.execute("DELETE FROM documents WHERE id = ?1", params![doc.id])?;
                    tx.execute("DELETE FROM documents_fts WHERE doc_id = ?1", params![doc.id])?;
                    tx.execute("DELETE FROM doc_tags WHERE doc_id = ?1", params![doc.id])?;

                    tx.execute(
                        "INSERT INTO documents (id, title, body, tags_json, category, timestamp, metadata_json, title_tokens, body_tokens) \
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                        params![
                            doc.id,
                            doc.title,
                            doc.body,
                            tags_json,
                            doc.category,
                            doc.timestamp,
                            doc.metadata_json,
                            title_tokens,
                            body_tokens
                        ],
                    )?;
                    tx.execute(
                        "INSERT INTO documents_fts (doc_id, title_tokens, body_tokens) VALUES (?1, ?2, ?3)",
                        params![doc.id, title_tokens, body_tokens],
                    )?;
                    for tag in &doc.tags {
                        tx.execute(
                            "INSERT OR IGNORE INTO doc_tags (doc_id, tag) VALUES (?1, ?2)",
                            params![doc.id, tag],
                        )?;
                    }
                },
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES ('generation', ?1)",
            params![generation.to_string()],
        )?;
        tx.commit()?;
        self.pending.clear();
        Ok(())
    }

    pub fn get(&self, id: &str) -> Result<Option<RawStoredDocument>> {
        let mut stmt = self.conn()?.prepare(
            "SELECT id, title, body, tags_json, category, timestamp, metadata_json FROM documents WHERE id = ?1",
        )?;
        let mut rows = stmt.query(params![id])?;
        if let Some(row) = rows.next()? {
            Ok(Some(decode_row(row)?))
        } else {
            Ok(None)
        }
    }

    pub fn get_many<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
    ) -> Result<HashMap<String, RawStoredDocument>> {
        let unique: HashSet<&str> = ids.collect();
        let mut map = HashMap::with_capacity(unique.len());
        for id in unique {
            if let Some(doc) = self.get(id)? {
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

        let normalized_filter_prefix = match options.filter.as_ref() {
            Some(f) => validate_filter(f)?,
            None => None,
        };
        let normalized_facet_prefix = match options.facet_prefix.as_deref() {
            Some(raw) => Some(normalize_facet_path(raw)?),
            None => None,
        };

        let trimmed = query_text.trim();
        let (scored_docs, snippet_plan): ScoredMatch = if trimmed.is_empty() {
            (
                self.fetch_all_filtered(options.filter.as_ref(), normalized_filter_prefix.as_deref())?,
                SqliteSnippetPlan::None,
            )
        } else {
            match mode {
                SearchMode::Standard => self.search_standard(
                    trimmed,
                    options.filter.as_ref(),
                    normalized_filter_prefix.as_deref(),
                )?,
                SearchMode::Phrase => {
                    self.search_phrase(trimmed, options.filter.as_ref(), normalized_filter_prefix.as_deref())?
                },
                SearchMode::Prefix => {
                    self.search_prefix(trimmed, options.filter.as_ref(), normalized_filter_prefix.as_deref())?
                },
                SearchMode::Fuzzy => {
                    let dist = options.fuzzy_distance.unwrap_or(1);
                    if dist > 2 {
                        return Err(SearchError::InvalidArgument(
                            "fuzzy_distance must be 0, 1, or 2".to_owned(),
                        ));
                    }
                    self.search_fuzzy(
                        trimmed,
                        dist as usize,
                        options.fuzzy_transposition.unwrap_or(true),
                        options.filter.as_ref(),
                        normalized_filter_prefix.as_deref(),
                    )?
                },
            }
        };

        let total_hits = scored_docs.len() as u64;
        let facets = match normalized_facet_prefix.as_deref() {
            Some(prefix) => compute_facets(scored_docs.iter().map(|(d, _)| d.category.as_deref()), prefix),
            None => Vec::new(),
        };

        let mut hits = Vec::new();
        if limit > 0 {
            for (doc, score) in scored_docs.into_iter().skip(offset).take(limit) {
                let snippet = if include_snippets && !trimmed.is_empty() {
                    match &snippet_plan {
                        SqliteSnippetPlan::None => None,
                        SqliteSnippetPlan::SingleCjk(field, ch) => {
                            build_single_cjk_snippet(&doc.title, &doc.body, *field, *ch, snippet_max_chars)
                        },
                        SqliteSnippetPlan::Clauses(clauses) => build_clauses_snippet(
                            &doc.title,
                            &doc.body,
                            &analyze_text_detailed,
                            clauses,
                            snippet_max_chars,
                        ),
                        SqliteSnippetPlan::Phrase(terms) => build_phrase_snippet(
                            &doc.title,
                            &doc.body,
                            &analyze_text_detailed,
                            terms,
                            snippet_max_chars,
                        ),
                        SqliteSnippetPlan::TokenMatcher(matcher) => {
                            build_scoped_text_snippet(&doc.title, &doc.body, &**matcher, snippet_max_chars)
                        },
                    }
                } else {
                    None
                };
                hits.push(LexicalHit {
                    id: doc.id.clone(),
                    score,
                    snippet,
                    document: doc,
                });
            }
        }

        Ok(LexicalSearchResult {
            hits,
            total_hits,
            facets,
        })
    }

    pub fn stats_counts(&self) -> (u64, u32) {
        let count: i64 = self
            .conn
            .as_ref()
            .and_then(|conn| {
                conn.query_row("SELECT COUNT(*) FROM documents", [], |row| row.get(0))
                    .ok()
            })
            .unwrap_or(0);
        let docs = count.max(0) as u64;
        let segments = u32::from(docs > 0);
        (docs, segments)
    }

    pub fn close(&mut self) {
        self.pending.clear();
        // Drop the SQLite connection immediately so OS file handles are released on close()
        // (essential on Windows before deleting the index directory).
        self.conn = None;
    }

    fn fetch_all_filtered(
        &self,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<Vec<(RawStoredDocument, f64)>> {
        let mut stmt = self.conn()?.prepare(
            "SELECT id, title, body, tags_json, category, timestamp, metadata_json FROM documents ORDER BY id ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let doc = decode_row(row)?;
            if filter.is_none_or(|f| {
                doc_matches_filter(&doc.tags, doc.category.as_deref(), doc.timestamp, f, normalized_prefix)
            }) {
                out.push((doc, 1.0));
            }
        }
        Ok(out)
    }

    fn query_fts5_match(
        &self,
        fts_expr: &str,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<Vec<(RawStoredDocument, f64)>> {
        let mut stmt = self.conn()?.prepare(
            "SELECT d.id, d.title, d.body, d.tags_json, d.category, d.timestamp, d.metadata_json, \
                    -bm25(documents_fts, 0.0, 2.0, 1.0) AS score \
             FROM documents_fts \
             JOIN documents d ON d.id = documents_fts.doc_id \
             WHERE documents_fts MATCH ?1 \
             ORDER BY score DESC, d.id ASC",
        )?;
        let mut rows = stmt.query(params![fts_expr])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let doc = decode_row(row)?;
            let raw_score: f64 = row.get(7)?;
            if filter.is_none_or(|f| {
                doc_matches_filter(&doc.tags, doc.category.as_deref(), doc.timestamp, f, normalized_prefix)
            }) {
                // FTS5 bm25() can return 0.0 or very small negative values on 1-doc corpora; ensure positive score.
                let score = if raw_score.is_finite() {
                    raw_score.max(1e-6)
                } else {
                    1e-6
                };
                out.push((doc, score));
            }
        }
        Ok(out)
    }

    fn search_standard(
        &self,
        trimmed: &str,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<ScoredMatch> {
        let parsed = parse_standard_query(trimmed)?;
        if parsed.is_match_all {
            return Ok((self.fetch_all_filtered(filter, normalized_prefix)?, SqliteSnippetPlan::None));
        }
        if parsed.unsatisfiable {
            return Ok((Vec::new(), SqliteSnippetPlan::None));
        }

        let plan = if let Some((field, ch)) = parsed.sole_single_cjk() {
            SqliteSnippetPlan::SingleCjk(field, ch)
        } else {
            let positive: Vec<QueryClause> = parsed.positive_clauses().into_iter().cloned().collect();
            SqliteSnippetPlan::Clauses(positive)
        };

        // When the query uses explicit `^boost` weights or disjunctive negations (`alpha OR -beta`)
        // that SQLite FTS5 cannot express in a single MATCH clause, evaluate per-clause FTS5 BM25
        // scores over the parsed AST so boosts and nested negations behave identically to other engines.
        if parsed.has_any_boost() || parsed.needs_ast_eval() {
            let docs = self.search_standard_ast(&parsed, filter, normalized_prefix)?;
            return Ok((docs, plan));
        }

        let mut must_parts: Vec<String> = Vec::new();
        for expr in &parsed.must {
            match self.expr_to_fts5(expr)? {
                Some(fts) => must_parts.push(fts),
                None => return Ok((Vec::new(), SqliteSnippetPlan::None)),
            }
        }

        let mut must_not_parts: Vec<String> = Vec::new();
        for expr in &parsed.must_not {
            if let Some(fts) = self.expr_to_fts5(expr)? {
                must_not_parts.push(fts);
            }
        }

        let mut should_parts: Vec<String> = Vec::new();
        for expr in &parsed.should {
            if let Some(fts) = self.expr_to_fts5(expr)? {
                should_parts.push(fts);
            }
        }

        let saw_any_should = !parsed.should.is_empty();
        let positive_expr = match (must_parts.is_empty(), should_parts.is_empty()) {
            (false, true) => must_parts.join(" AND "),
            (true, false) => should_parts.join(" OR "),
            (false, false) => {
                // Keep `Should` expressions optional boosters when `Must` expressions are present.
                let must_expr = must_parts.join(" AND ");
                format!("({must_expr}) OR (({must_expr}) AND ({}))", should_parts.join(" OR "))
            },
            (true, true) => {
                if saw_any_should {
                    return Ok((Vec::new(), SqliteSnippetPlan::None));
                }
                // Only MustNot clauses: start from all docs and exclude matching IDs.
                let mut all = self.fetch_all_filtered(filter, normalized_prefix)?;
                let excluded = self.excluded_ids(&must_not_parts)?;
                all.retain(|(d, _)| !excluded.contains(&d.id));
                return Ok((all, SqliteSnippetPlan::None));
            },
        };

        let full_expr = if must_not_parts.is_empty() {
            positive_expr
        } else {
            format!("({positive_expr}) NOT ({})", must_not_parts.join(" OR "))
        };

        let docs = self.query_fts5_match(&full_expr, filter, normalized_prefix)?;
        Ok((docs, plan))
    }

    fn search_standard_ast(
        &self,
        parsed: &crate::engine::common::ParsedQuery,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<Vec<(RawStoredDocument, f64)>> {
        let all_filtered = self.fetch_all_filtered(filter, normalized_prefix)?;
        if all_filtered.is_empty() {
            return Ok(Vec::new());
        }
        let all_ids: HashSet<String> = all_filtered.iter().map(|(d, _)| d.id.clone()).collect();
        let mut docs_by_id: HashMap<String, RawStoredDocument> =
            all_filtered.into_iter().map(|(d, _)| (d.id.clone(), d)).collect();

        let mut excluded: HashSet<String> = HashSet::new();
        for expr in &parsed.must_not {
            let matched = self.eval_expr_scores(expr, &all_ids)?;
            excluded.extend(matched.into_keys());
        }

        let mut scores: HashMap<String, f64> = if !parsed.must.is_empty() {
            let mut acc = self.eval_expr_scores(&parsed.must[0], &all_ids)?;
            for expr in &parsed.must[1..] {
                let next = self.eval_expr_scores(expr, &all_ids)?;
                acc.retain(|id, s| match next.get(id) {
                    Some(ns) => {
                        *s += *ns;
                        true
                    },
                    None => false,
                });
            }
            // Add optional `should` boosters without dropping `must` matches.
            for expr in &parsed.should {
                let boost_map = self.eval_expr_scores(expr, &all_ids)?;
                for (id, bs) in boost_map {
                    if let Some(s) = acc.get_mut(&id) {
                        *s += bs;
                    }
                }
            }
            acc
        } else if !parsed.should.is_empty() {
            let mut acc: HashMap<String, f64> = HashMap::new();
            for expr in &parsed.should {
                for (id, s) in self.eval_expr_scores(expr, &all_ids)? {
                    *acc.entry(id).or_insert(0.0) += s;
                }
            }
            acc
        } else {
            all_ids.iter().map(|id| (id.clone(), 1.0)).collect()
        };

        scores.retain(|id, _| !excluded.contains(id));

        let mut out: Vec<(RawStoredDocument, f64)> = scores
            .into_iter()
            .filter_map(|(id, score)| {
                docs_by_id.remove(&id).map(|doc| {
                    let clamped = if score.is_finite() { score.max(1e-6) } else { 1e-6 };
                    (doc, clamped)
                })
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        Ok(out)
    }

    fn eval_expr_scores(&self, expr: &QueryExpr, all_ids: &HashSet<String>) -> Result<HashMap<String, f64>> {
        match expr {
            QueryExpr::Clause(c) => {
                let Some(fts) = self.clause_to_fts5(c.field, &c.kind)? else {
                    return Ok(HashMap::new());
                };
                let raw = self.query_fts5_id_scores(&fts)?;
                let boost = f64::from(c.boost.unwrap_or(1.0));
                Ok(raw
                    .into_iter()
                    .filter(|(id, _)| all_ids.contains(id))
                    .map(|(id, s)| (id, s * boost))
                    .collect())
            },
            QueryExpr::MatchAll => Ok(all_ids.iter().map(|id| (id.clone(), 0.0)).collect()),
            QueryExpr::And(children) => {
                let mut pos_maps: Vec<HashMap<String, f64>> = Vec::new();
                let mut neg_ids: HashSet<String> = HashSet::new();
                for child in children {
                    if let QueryExpr::Not(inner) = child {
                        neg_ids.extend(self.eval_expr_scores(inner, all_ids)?.into_keys());
                    } else {
                        pos_maps.push(self.eval_expr_scores(child, all_ids)?);
                    }
                }
                let mut acc: HashMap<String, f64> = if let Some(first) = pos_maps.first() {
                    let mut m = first.clone();
                    for other in &pos_maps[1..] {
                        m.retain(|id, s| match other.get(id) {
                            Some(os) => {
                                *s += *os;
                                true
                            },
                            None => false,
                        });
                    }
                    m
                } else {
                    all_ids.iter().map(|id| (id.clone(), 0.0)).collect()
                };
                acc.retain(|id, _| !neg_ids.contains(id));
                Ok(acc)
            },
            QueryExpr::Or(children) => {
                let mut acc: HashMap<String, f64> = HashMap::new();
                for child in children {
                    for (id, s) in self.eval_expr_scores(child, all_ids)? {
                        *acc.entry(id).or_insert(0.0) += s;
                    }
                }
                Ok(acc)
            },
            QueryExpr::Not(inner) => {
                let excluded = self.eval_expr_scores(inner, all_ids)?;
                Ok(all_ids
                    .iter()
                    .filter(|id| !excluded.contains_key(*id))
                    .map(|id| (id.clone(), 0.0))
                    .collect())
            },
        }
    }

    fn query_fts5_id_scores(&self, fts_expr: &str) -> Result<HashMap<String, f64>> {
        let mut stmt = self.conn()?.prepare(
            "SELECT doc_id, -bm25(documents_fts, 0.0, 2.0, 1.0) AS score \
             FROM documents_fts WHERE documents_fts MATCH ?1",
        )?;
        let mut rows = stmt.query(params![fts_expr])?;
        let mut out = HashMap::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let raw_score: f64 = row.get(1)?;
            let score = if raw_score.is_finite() {
                raw_score.max(1e-6)
            } else {
                1e-6
            };
            out.insert(id, score);
        }
        Ok(out)
    }

    fn expr_to_fts5(&self, expr: &QueryExpr) -> Result<Option<String>> {
        match expr {
            QueryExpr::Clause(c) => self.clause_to_fts5(c.field, &c.kind),
            QueryExpr::And(children) => {
                let mut pos_parts = Vec::with_capacity(children.len());
                let mut neg_parts = Vec::new();
                for child in children {
                    if let QueryExpr::Not(inner) = child {
                        if let Some(fts) = self.expr_to_fts5(inner)? {
                            neg_parts.push(fts);
                        }
                    } else {
                        match self.expr_to_fts5(child)? {
                            Some(fts) => pos_parts.push(fts),
                            None => return Ok(None),
                        }
                    }
                }
                if pos_parts.is_empty() {
                    return Ok(None);
                }
                let pos_expr = if pos_parts.len() == 1 {
                    pos_parts.pop().expect("single")
                } else {
                    format!("({})", pos_parts.join(" AND "))
                };
                if neg_parts.is_empty() {
                    Ok(Some(pos_expr))
                } else {
                    Ok(Some(format!("({pos_expr} NOT ({}))", neg_parts.join(" OR "))))
                }
            },
            QueryExpr::Or(children) => {
                let mut parts = Vec::with_capacity(children.len());
                for child in children {
                    if let Some(fts) = self.expr_to_fts5(child)? {
                        parts.push(fts);
                    }
                }
                if parts.is_empty() {
                    Ok(None)
                } else if parts.len() == 1 {
                    Ok(parts.pop())
                } else {
                    Ok(Some(format!("({})", parts.join(" OR "))))
                }
            },
            QueryExpr::Not(_) | QueryExpr::MatchAll => Ok(None),
        }
    }

    fn clause_to_fts5(&self, field: FieldScope, kind: &ClauseKind) -> Result<Option<String>> {
        match kind {
            ClauseKind::Term(t) => Ok(Some(term_to_fts5(field, t))),
            ClauseKind::Phrase(terms) => Ok(Some(phrase_to_fts5(field, terms))),
            ClauseKind::Prefix(p) => Ok(Some(prefix_to_fts5(field, p))),
            ClauseKind::SingleCjk(ch) => {
                let matching = self.collect_tokens_containing_char(*ch)?;
                if matching.is_empty() {
                    Ok(None)
                } else {
                    let parts: Vec<String> = matching.iter().map(|t| term_to_fts5(field, t)).collect();
                    Ok(Some(format!("({})", parts.join(" OR "))))
                }
            },
        }
    }

    fn collect_tokens_containing_char(&self, ch: char) -> Result<Vec<String>> {
        let mut stmt = self
            .conn()?
            .prepare("SELECT title_tokens, body_tokens FROM documents")?;
        let mut rows = stmt.query([])?;
        let mut found: HashSet<String> = HashSet::new();
        while let Some(row) = rows.next()? {
            let title_toks: String = row.get(0)?;
            let body_toks: String = row.get(1)?;
            for raw in title_toks.split_whitespace().chain(body_toks.split_whitespace()) {
                if let Some(tok) = decode_indexed_token(raw)
                    && tok.contains(ch)
                {
                    found.insert(tok);
                }
            }
        }
        let mut out: Vec<String> = found.into_iter().collect();
        out.sort();
        Ok(out)
    }

    fn excluded_ids(&self, must_not_parts: &[String]) -> Result<HashSet<String>> {
        if must_not_parts.is_empty() {
            return Ok(HashSet::new());
        }
        let expr = must_not_parts.join(" OR ");
        let mut stmt = self
            .conn()?
            .prepare("SELECT doc_id FROM documents_fts WHERE documents_fts MATCH ?1")?;
        let mut rows = stmt.query(params![expr])?;
        let mut excluded = HashSet::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            excluded.insert(id);
        }
        Ok(excluded)
    }

    fn search_phrase(
        &self,
        trimmed: &str,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<ScoredMatch> {
        let slots = analyze_text_detailed(trimmed);
        if slots.tokens.is_empty() || !slots.filtered_positions.is_empty() {
            return Ok((Vec::new(), SqliteSnippetPlan::None));
        }
        let base = slots.tokens[0].position;
        let terms: Vec<(usize, String)> = slots
            .tokens
            .into_iter()
            .map(|t| (t.position - base, t.text))
            .collect();
        let fts_expr = phrase_to_fts5(FieldScope::Both, &terms);
        let docs = self.query_fts5_match(&fts_expr, filter, normalized_prefix)?;
        Ok((docs, SqliteSnippetPlan::Phrase(terms)))
    }

    fn search_prefix(
        &self,
        trimmed: &str,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<ScoredMatch> {
        let prefixes: Vec<String> = analyze_text(trimmed).into_iter().map(|t| t.text).collect();
        if prefixes.is_empty() {
            return Ok((Vec::new(), SqliteSnippetPlan::None));
        }
        let fts_expr = prefixes
            .iter()
            .map(|p| prefix_to_fts5(FieldScope::Both, p))
            .collect::<Vec<_>>()
            .join(" AND ");
        let docs = self.query_fts5_match(&fts_expr, filter, normalized_prefix)?;
        Ok((
            docs,
            SqliteSnippetPlan::TokenMatcher(Box::new(move |_, tok: &str| {
                prefixes.iter().any(|p| tok.starts_with(p))
            })),
        ))
    }

    fn search_fuzzy(
        &self,
        trimmed: &str,
        max_dist: usize,
        transposition: bool,
        filter: Option<&crate::types::SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Result<ScoredMatch> {
        let query_terms: Vec<String> = analyze_text(trimmed).into_iter().map(|t| t.text).collect();
        if query_terms.is_empty() {
            return Ok((Vec::new(), SqliteSnippetPlan::None));
        }

        // Collect distinct vocabulary from indexed tokens and expand via Levenshtein distance.
        let vocab = self.collect_vocabulary()?;
        let mut expanded: HashSet<String> = HashSet::new();
        for qt in &query_terms {
            for candidate in &vocab {
                if edit_distance(qt, candidate, max_dist, transposition).is_some() {
                    expanded.insert(candidate.clone());
                }
            }
        }
        if expanded.is_empty() {
            return Ok((Vec::new(), SqliteSnippetPlan::None));
        }

        let fts_expr = expanded
            .iter()
            .map(|t| term_to_fts5(FieldScope::Both, t))
            .collect::<Vec<_>>()
            .join(" OR ");
        let docs = self.query_fts5_match(&fts_expr, filter, normalized_prefix)?;
        Ok((
            docs,
            SqliteSnippetPlan::TokenMatcher(Box::new(move |_, tok: &str| expanded.contains(tok))),
        ))
    }

    fn collect_vocabulary(&self) -> Result<HashSet<String>> {
        let mut stmt = self
            .conn()?
            .prepare("SELECT title_tokens, body_tokens FROM documents")?;
        let mut rows = stmt.query([])?;
        let mut vocab = HashSet::new();
        while let Some(row) = rows.next()? {
            let title_toks: String = row.get(0)?;
            let body_toks: String = row.get(1)?;
            for raw in title_toks.split_whitespace().chain(body_toks.split_whitespace()) {
                if let Some(tok) = decode_indexed_token(raw) {
                    vocab.insert(tok);
                }
            }
        }
        Ok(vocab)
    }
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn snapshot_readonly_db(db_path: &Path) -> Result<Connection> {
    let src = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    src.busy_timeout(SQLITE_BUSY_TIMEOUT)?;
    src.execute_batch("BEGIN DEFERRED;")?;
    let copy_res = (|| -> Result<Connection> {
        verify_schema_readonly(&src)?;
        let mut mem = Connection::open_in_memory()?;
        init_schema(&mem)?;

        let src_encoding: Option<String> = src
            .query_row(
                "SELECT value FROM index_meta WHERE key = ?1",
                params![TOKEN_ENCODING_KEY],
                |row| row.get(0),
            )
            .ok();
        let needs_reencode = src_encoding.as_deref() != Some(TOKEN_ENCODING_VERSION);

        let tx = mem.transaction()?;
        if let Ok(mut meta_stmt) = src.prepare("SELECT key, value FROM index_meta") {
            let mut meta_rows = meta_stmt.query([])?;
            while let Some(row) = meta_rows.next()? {
                let k: String = row.get(0)?;
                let v: String = row.get(1)?;
                tx.execute("INSERT OR REPLACE INTO index_meta (key, value) VALUES (?1, ?2)", params![k, v])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?1, ?2)",
            params![TOKEN_ENCODING_KEY, TOKEN_ENCODING_VERSION],
        )?;

        {
            let mut doc_stmt = src.prepare(
                "SELECT id, title, body, tags_json, category, timestamp, metadata_json, title_tokens, body_tokens \
                 FROM documents",
            )?;
            let mut doc_rows = doc_stmt.query([])?;
            while let Some(row) = doc_rows.next()? {
                let id: String = row.get(0)?;
                let title: String = row.get(1)?;
                let body: String = row.get(2)?;
                let tags_json: String = row.get(3)?;
                let category: Option<String> = row.get(4)?;
                let timestamp: Option<i64> = row.get(5)?;
                let metadata_json: Option<String> = row.get(6)?;
                let (title_tokens, body_tokens) = if needs_reencode {
                    (join_analyzed_tokens(&title), join_analyzed_tokens(&body))
                } else {
                    (row.get::<_, String>(7)?, row.get::<_, String>(8)?)
                };
                tx.execute(
                    "INSERT INTO documents (id, title, body, tags_json, category, timestamp, metadata_json, title_tokens, body_tokens) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        id,
                        title,
                        body,
                        tags_json,
                        category,
                        timestamp,
                        metadata_json,
                        title_tokens,
                        body_tokens
                    ],
                )?;
                tx.execute(
                    "INSERT INTO documents_fts (doc_id, title_tokens, body_tokens) VALUES (?1, ?2, ?3)",
                    params![id, title_tokens, body_tokens],
                )?;
            }
        }

        if let Ok(mut tag_stmt) = src.prepare("SELECT doc_id, tag FROM doc_tags") {
            let mut tag_rows = tag_stmt.query([])?;
            while let Some(row) = tag_rows.next()? {
                let doc_id: String = row.get(0)?;
                let tag: String = row.get(1)?;
                tx.execute(
                    "INSERT OR IGNORE INTO doc_tags (doc_id, tag) VALUES (?1, ?2)",
                    params![doc_id, tag],
                )?;
            }
        }

        tx.commit()?;
        Ok(mem)
    })();
    let _ = src.execute_batch("ROLLBACK;");
    drop(src);
    copy_res
}

fn ensure_token_encoding_migrated(conn: &Connection) -> Result<()> {
    let current: Option<String> = conn
        .query_row(
            "SELECT value FROM index_meta WHERE key = ?1",
            params![TOKEN_ENCODING_KEY],
            |row| row.get(0),
        )
        .ok();
    if current.as_deref() == Some(TOKEN_ENCODING_VERSION) {
        return Ok(());
    }

    conn.execute_batch("BEGIN IMMEDIATE;")?;
    let migrate_res = (|| -> Result<()> {
        let mut docs: Vec<(String, String, String)> = Vec::new();
        {
            let mut stmt = conn.prepare("SELECT id, title, body FROM documents")?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                docs.push((row.get(0)?, row.get(1)?, row.get(2)?));
            }
        }
        conn.execute("DELETE FROM documents_fts", [])?;
        for (id, title, body) in docs {
            let title_tokens = join_analyzed_tokens(&title);
            let body_tokens = join_analyzed_tokens(&body);
            conn.execute(
                "UPDATE documents SET title_tokens = ?1, body_tokens = ?2 WHERE id = ?3",
                params![title_tokens, body_tokens, id],
            )?;
            conn.execute(
                "INSERT INTO documents_fts (doc_id, title_tokens, body_tokens) VALUES (?1, ?2, ?3)",
                params![id, title_tokens, body_tokens],
            )?;
        }
        conn.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?1, ?2)",
            params![TOKEN_ENCODING_KEY, TOKEN_ENCODING_VERSION],
        )?;
        Ok(())
    })();
    match migrate_res {
        Ok(()) => {
            conn.execute_batch("COMMIT;")?;
            Ok(())
        },
        Err(err) => {
            let _ = conn.execute_batch("ROLLBACK;");
            Err(err)
        },
    }
}

fn verify_schema_readonly(conn: &Connection) -> Result<()> {
    conn.query_row("SELECT 1 FROM documents LIMIT 1", [], |_| Ok(()))
        .or_else(|err| match err {
            rusqlite::Error::QueryReturnedNoRows => Ok(()),
            other => Err(SearchError::CorruptIndex(format!(
                "corrupt or incompatible sqlite-fts5 index: {other}"
            ))),
        })?;
    conn.query_row("SELECT 1 FROM documents_fts LIMIT 1", [], |_| Ok(()))
        .or_else(|err| match err {
            rusqlite::Error::QueryReturnedNoRows => Ok(()),
            other => Err(SearchError::CorruptIndex(format!(
                "corrupt or incompatible sqlite-fts5 virtual table: {other}"
            ))),
        })?;
    Ok(())
}

fn init_schema(conn: &Connection) -> Result<()> {
    // Use DELETE rollback journal so read-only opens never create -shm/-wal files and succeed on 0555 directories.
    conn.execute_batch(
        "PRAGMA journal_mode = DELETE;
         CREATE TABLE IF NOT EXISTS index_meta (
             key TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS documents (
             id TEXT PRIMARY KEY,
             title TEXT NOT NULL,
             body TEXT NOT NULL,
             tags_json TEXT NOT NULL,
             category TEXT,
             timestamp INTEGER,
             metadata_json TEXT,
             title_tokens TEXT NOT NULL,
             body_tokens TEXT NOT NULL
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
             doc_id UNINDEXED,
             title_tokens,
             body_tokens,
             tokenize = 'unicode61'
         );
         CREATE TABLE IF NOT EXISTS doc_tags (
             doc_id TEXT NOT NULL,
             tag TEXT NOT NULL,
             PRIMARY KEY (doc_id, tag)
         );
         CREATE INDEX IF NOT EXISTS idx_doc_tags_tag ON doc_tags(tag);
         CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category);
         CREATE INDEX IF NOT EXISTS idx_documents_timestamp ON documents(timestamp);",
    )?;
    Ok(())
}

fn decode_row(row: &rusqlite::Row<'_>) -> Result<RawStoredDocument> {
    let tags_json: String = row.get(3)?;
    let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
    Ok(RawStoredDocument {
        id: row.get(0)?,
        title: row.get(1)?,
        body: row.get(2)?,
        tags,
        category: row.get(4)?,
        timestamp: row.get(5)?,
        metadata_json: row.get(6)?,
    })
}

fn encode_indexed_token(tok: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(1 + tok.len() * 2);
    out.push(TOKEN_PREFIX);
    for &b in tok.as_bytes() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn from_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_indexed_token(raw: &str) -> Option<String> {
    if raw == CJK_GAP_SENTINEL || raw == FILTERED_TOKEN_SENTINEL {
        return None;
    }
    let hex = raw.strip_prefix(TOKEN_PREFIX)?;
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(pairs.len());
    for &[hi_b, lo_b] in pairs {
        let hi = from_hex_digit(hi_b)?;
        let lo = from_hex_digit(lo_b)?;
        out.push((hi << 4) | lo);
    }
    String::from_utf8(out).ok()
}

fn join_analyzed_tokens(text: &str) -> String {
    let slots = analyze_text_detailed(text);
    let mut entries: Vec<(usize, String)> = Vec::with_capacity(
        slots.tokens.len() + slots.cjk_gap_positions.len() + slots.filtered_positions.len(),
    );
    for tok in slots.tokens {
        entries.push((tok.position, encode_indexed_token(&tok.text)));
    }
    for pos in slots.cjk_gap_positions {
        entries.push((pos, CJK_GAP_SENTINEL.to_owned()));
    }
    for pos in slots.filtered_positions {
        entries.push((pos, FILTERED_TOKEN_SENTINEL.to_owned()));
    }
    entries.sort_by_key(|(pos, _)| *pos);
    let parts: Vec<String> = entries.into_iter().map(|(_, s)| s).collect();
    parts.join(" ")
}

fn escape_fts5_term(term: &str) -> String {
    format!("\"{}\"", encode_indexed_token(term).replace('"', "\"\""))
}

fn column_prefix(field: FieldScope) -> &'static str {
    match field {
        FieldScope::Both => "{title_tokens body_tokens} : ",
        FieldScope::Title => "title_tokens : ",
        FieldScope::Body => "body_tokens : ",
    }
}

fn term_to_fts5(field: FieldScope, term: &str) -> String {
    format!("{}{}", column_prefix(field), escape_fts5_term(term))
}

fn prefix_to_fts5(field: FieldScope, prefix: &str) -> String {
    format!("{}{}*", column_prefix(field), escape_fts5_term(prefix))
}

fn phrase_to_fts5(field: FieldScope, terms: &[(usize, String)]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(terms.len());
    let mut prev_pos: Option<usize> = None;
    for (pos, t) in terms {
        if let Some(prev) = prev_pos
            && *pos > prev + 1
        {
            parts.extend(std::iter::repeat_with(|| CJK_GAP_SENTINEL.to_owned()).take(*pos - prev - 1));
        }
        parts.push(encode_indexed_token(t).replace('"', "\"\""));
        prev_pos = Some(*pos);
    }
    format!("{}\"{}\"", column_prefix(field), parts.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_sqlite_commit_retains_pending_ops_for_retry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut backend = SqliteFts5Backend::open(dir.path(), false, true).expect("open sqlite");
        backend
            .conn
            .as_ref()
            .expect("open")
            .busy_timeout(std::time::Duration::from_millis(10))
            .expect("busy timeout");

        backend
            .stage_upsert(&PreparedDocument {
                id: "retry-doc".to_owned(),
                title: "Locked Retry".to_owned(),
                body: "Must survive transient SQLITE_BUSY and commit on retry.".to_owned(),
                tags: vec!["sqlite".to_owned()],
                category: Some("/db".to_owned()),
                timestamp: Some(1),
                metadata_json: None,
            })
            .expect("stage");

        // Hold an exclusive transaction on a separate connection to force commit failure.
        let locker = Connection::open(dir.path().join(SQLITE_FILENAME)).expect("locker");
        locker.execute_batch("BEGIN EXCLUSIVE;").expect("begin exclusive");
        assert!(backend.commit_with_generation(1).is_err(), "commit must fail while locked");
        locker.execute_batch("ROLLBACK;").expect("release lock");

        // Retrying commit must still persist the staged document.
        backend.commit_with_generation(1).expect("retry commit succeeds");
        assert!(backend.get("retry-doc").expect("get").is_some());
        assert_eq!(backend.committed_generation(), 1);
    }
}
