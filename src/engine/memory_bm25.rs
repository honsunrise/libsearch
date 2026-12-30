//! Zero-dependency pure-Rust Okapi BM25 inverted index with multilingual CJK tokenization
//! and optional atomic JSON snapshot persistence (`memory_index.json`).

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::engine::common::{
    ClauseKind, FieldScope, LexicalHit, LexicalSearchResult, ParsedQuery, PreparedDocument, QueryClause,
    QueryExpr, RawStoredDocument, build_clauses_snippet, build_phrase_snippet, build_scoped_text_snippet,
    build_single_cjk_snippet, compute_facets, create_unique_temp_file, doc_matches_filter, edit_distance,
    parse_standard_query, reject_symlink, resolve_snippet_max_chars, sync_parent_dir, validate_filter,
};
use crate::error::{Result, SearchError};
use crate::schema::normalize_facet_path;
use crate::tokenizer::{CJK_GAP_TOKEN, analyze_text, analyze_text_detailed};
use crate::types::{SearchMode, SearchOptions};

/// Filename used when persisting an in-memory BM25 index snapshot on disk.
pub(crate) const MEMORY_INDEX_FILENAME: &str = "memory_index.json";

const DEFAULT_LIMIT: usize = 10;
const DEFAULT_SNIPPET_MAX_CHARS: usize = 160;
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;
const TITLE_BOOST: f64 = 2.0;
const BODY_BOOST: f64 = 1.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedRecord {
    id: String,
    title: String,
    body: String,
    tags: Vec<String>,
    category: Option<String>,
    timestamp: Option<i64>,
    metadata_json: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SnapshotFile {
    version: u32,
    #[serde(default)]
    generation: u64,
    documents: Vec<PersistedRecord>,
}

impl From<&PreparedDocument> for PersistedRecord {
    fn from(doc: &PreparedDocument) -> Self {
        Self {
            id: doc.id.clone(),
            title: doc.title.clone(),
            body: doc.body.clone(),
            tags: doc.tags.clone(),
            category: doc.category.clone(),
            timestamp: doc.timestamp,
            metadata_json: doc.metadata_json.clone(),
        }
    }
}

impl From<&PersistedRecord> for RawStoredDocument {
    fn from(rec: &PersistedRecord) -> Self {
        Self {
            id: rec.id.clone(),
            title: rec.title.clone(),
            body: rec.body.clone(),
            tags: rec.tags.clone(),
            category: rec.category.clone(),
            timestamp: rec.timestamp,
            metadata_json: rec.metadata_json.clone(),
        }
    }
}

#[derive(Debug, Clone)]
enum PendingMemOp {
    Upsert(PersistedRecord),
    Delete(String),
    Clear,
}

#[derive(Default)]
struct FieldIndex {
    /// term -> doc_id -> sorted token positions.
    postings: HashMap<String, HashMap<String, Vec<usize>>>,
    /// doc_id -> token count.
    doc_lengths: HashMap<String, usize>,
    total_tokens: usize,
}

impl FieldIndex {
    fn clear(&mut self) {
        self.postings.clear();
        self.doc_lengths.clear();
        self.total_tokens = 0;
    }

    fn insert(&mut self, doc_id: &str, text: &str) {
        let slots = analyze_text_detailed(text);
        let len = slots.tokens.len();
        self.doc_lengths.insert(doc_id.to_owned(), len);
        self.total_tokens += len;
        if !slots.cjk_gap_positions.is_empty() {
            let gap_positions = self
                .postings
                .entry(CJK_GAP_TOKEN.to_owned())
                .or_default()
                .entry(doc_id.to_owned())
                .or_default();
            gap_positions.extend(slots.cjk_gap_positions);
        }
        for tok in slots.tokens {
            self.postings
                .entry(tok.text)
                .or_default()
                .entry(doc_id.to_owned())
                .or_default()
                .push(tok.position);
        }
    }

    fn avg_len(&self) -> f64 {
        if self.doc_lengths.is_empty() {
            1.0
        } else {
            (self.total_tokens as f64 / self.doc_lengths.len() as f64).max(1.0)
        }
    }

    fn bm25_term_score(&self, term: &str, doc_id: &str, total_docs: usize) -> f64 {
        let Some(doc_map) = self.postings.get(term) else {
            return 0.0;
        };
        let Some(positions) = doc_map.get(doc_id) else {
            return 0.0;
        };
        let tf = positions.len() as f64;
        let df = doc_map.len() as f64;
        let n = total_docs as f64;
        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        let dl = self.doc_lengths.get(doc_id).copied().unwrap_or(1) as f64;
        let avgdl = self.avg_len();
        let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl));
        idf * ((tf * (BM25_K1 + 1.0)) / denom)
    }

    fn has_phrase(&self, terms: &[(usize, String)], doc_id: &str) -> bool {
        if terms.is_empty() {
            return false;
        }
        let Some(first_pos) = self.postings.get(&terms[0].1).and_then(|m| m.get(doc_id)) else {
            return false;
        };
        if terms.len() == 1 {
            return !first_pos.is_empty();
        }
        let base_rel = terms[0].0;
        let mut prev_rel = base_rel;
        let mut rest_positions: Vec<(usize, &[usize])> = Vec::with_capacity(terms.len() - 1);
        for (rel_offset, term) in &terms[1..] {
            // Require explicit CJK separator gap sentinels at skipped positions so `"北京 京市"`
            // never false-matches contiguous `"北京京市"`.
            if *rel_offset > prev_rel + 1 {
                let Some(gap_pos) = self.postings.get(CJK_GAP_TOKEN).and_then(|m| m.get(doc_id)) else {
                    return false;
                };
                for gap_rel in (prev_rel + 1)..*rel_offset {
                    rest_positions.push((gap_rel - base_rel, gap_pos.as_slice()));
                }
            }
            let Some(pos) = self.postings.get(term).and_then(|m| m.get(doc_id)) else {
                return false;
            };
            rest_positions.push((*rel_offset - base_rel, pos.as_slice()));
            prev_rel = *rel_offset;
        }
        for &start_pos in first_pos {
            let mut matched = true;
            for &(rel_offset, pos_list) in &rest_positions {
                if pos_list.binary_search(&(start_pos + rel_offset)).is_err() {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        false
    }

    fn phrase_score(&self, terms: &[(usize, String)], doc_id: &str, total_docs: usize) -> f64 {
        if !self.has_phrase(terms, doc_id) {
            return 0.0;
        }
        terms
            .iter()
            .map(|(_, t)| self.bm25_term_score(t, doc_id, total_docs))
            .sum()
    }

    fn prefix_score(&self, prefix: &str, doc_id: &str, total_docs: usize) -> f64 {
        let mut total = 0.0;
        for (term, doc_map) in &self.postings {
            if term != CJK_GAP_TOKEN && term.starts_with(prefix) && doc_map.contains_key(doc_id) {
                total += self.bm25_term_score(term, doc_id, total_docs);
            }
        }
        total
    }

    fn single_cjk_score(&self, ch: char, doc_id: &str, total_docs: usize) -> f64 {
        let mut total = 0.0;
        for (term, doc_map) in &self.postings {
            if term != CJK_GAP_TOKEN && term.contains(ch) && doc_map.contains_key(doc_id) {
                total += self.bm25_term_score(term, doc_id, total_docs);
            }
        }
        total
    }
}

pub(crate) struct MemoryBm25Backend {
    snapshot_path: Option<PathBuf>,
    generation: u64,
    docs: HashMap<String, PersistedRecord>,
    title_index: FieldIndex,
    body_index: FieldIndex,
    pending: Vec<PendingMemOp>,
}

impl MemoryBm25Backend {
    pub fn open(root_dir: &Path, read_only: bool, create_if_missing: bool) -> Result<Self> {
        let snapshot_path = root_dir.join(MEMORY_INDEX_FILENAME);
        reject_symlink(&snapshot_path)?;
        let exists = snapshot_path.is_file();
        if !exists && !create_if_missing {
            return Err(SearchError::NotFound(format!(
                "memory-bm25 index does not exist at `{}`",
                root_dir.display()
            )));
        }

        let mut backend = Self {
            snapshot_path: Some(snapshot_path.clone()),
            generation: 0,
            docs: HashMap::new(),
            title_index: FieldIndex::default(),
            body_index: FieldIndex::default(),
            pending: Vec::new(),
        };

        if exists {
            let file = File::open(&snapshot_path)?;
            let reader = BufReader::new(file);
            let snapshot: SnapshotFile = serde_json::from_reader(reader).map_err(|err| {
                SearchError::CorruptIndex(format!("invalid memory_index.json snapshot: {err}"))
            })?;
            if snapshot.version != 1 {
                return Err(SearchError::CorruptIndex(format!(
                    "unsupported memory_index.json snapshot version {}",
                    snapshot.version
                )));
            }
            backend.generation = snapshot.generation;
            for rec in snapshot.documents {
                backend.docs.insert(rec.id.clone(), rec);
            }
            backend.rebuild_indexes();
        } else {
            if read_only {
                return Err(SearchError::ReadOnly(
                    "cannot create a new memory-bm25 index in read-only mode".to_owned(),
                ));
            }
            std::fs::create_dir_all(root_dir)?;
            save_snapshot_docs(&snapshot_path, &backend.docs, 0)?;
        }

        Ok(backend)
    }

    pub fn in_memory() -> Self {
        Self {
            snapshot_path: None,
            generation: 0,
            docs: HashMap::new(),
            title_index: FieldIndex::default(),
            body_index: FieldIndex::default(),
            pending: Vec::new(),
        }
    }

    pub fn committed_generation(&self) -> u64 {
        self.generation
    }

    pub fn stage_upsert(&mut self, doc: &PreparedDocument) -> Result<()> {
        self.pending
            .push(PendingMemOp::Upsert(PersistedRecord::from(doc)));
        Ok(())
    }

    pub fn stage_delete(&mut self, id: &str) -> Result<()> {
        self.pending.push(PendingMemOp::Delete(id.to_owned()));
        Ok(())
    }

    pub fn stage_clear(&mut self) -> Result<()> {
        self.pending.clear();
        self.pending.push(PendingMemOp::Clear);
        Ok(())
    }

    pub fn commit_with_generation(&mut self, generation: u64) -> Result<()> {
        let mut next_docs = if self.pending.is_empty() {
            None
        } else {
            let mut cloned = self.docs.clone();
            for op in &self.pending {
                match op {
                    PendingMemOp::Clear => cloned.clear(),
                    PendingMemOp::Delete(id) => {
                        cloned.remove(id);
                    },
                    PendingMemOp::Upsert(rec) => {
                        cloned.insert(rec.id.clone(), rec.clone());
                    },
                }
            }
            Some(cloned)
        };

        if let Some(path) = self.snapshot_path.as_deref() {
            let docs_to_save = next_docs.as_ref().unwrap_or(&self.docs);
            write_and_rename_snapshot_docs(path, docs_to_save, generation)?;
        }

        // Once the snapshot rename has succeeded, the new generation is live on disk; update
        // in-memory state immediately so a subsequent parent-dir sync failure still reports
        // `committed_generation() == generation` and preserves `vectors.bin.pending`.
        if let Some(docs) = next_docs.take() {
            self.docs = docs;
            self.rebuild_indexes();
        }
        self.generation = generation;
        self.pending.clear();

        if let Some(path) = self.snapshot_path.as_deref() {
            sync_parent_dir(path)?;
        }
        Ok(())
    }

    pub fn get(&self, id: &str) -> Result<Option<RawStoredDocument>> {
        Ok(self.docs.get(id).map(RawStoredDocument::from))
    }

    pub fn get_many<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
    ) -> Result<HashMap<String, RawStoredDocument>> {
        let mut map = HashMap::new();
        for id in ids {
            if let Some(rec) = self.docs.get(id) {
                map.insert(rec.id.clone(), RawStoredDocument::from(rec));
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
        let total_docs = self.docs.len().max(1);
        let mut scored: Vec<(&PersistedRecord, f64)> = Vec::new();

        enum SnippetPlan {
            None,
            SingleCjk(FieldScope, char),
            Clauses(Vec<QueryClause>),
            Phrase(Vec<(usize, String)>),
            TokenMatcher(Box<dyn Fn(FieldScope, &str) -> bool>),
        }

        let snippet_plan = if trimmed.is_empty() {
            for rec in self.docs.values() {
                if options.filter.as_ref().is_none_or(|f| {
                    doc_matches_filter(
                        &rec.tags,
                        rec.category.as_deref(),
                        rec.timestamp,
                        f,
                        normalized_filter_prefix.as_deref(),
                    )
                }) {
                    scored.push((rec, 1.0));
                }
            }
            SnippetPlan::None
        } else {
            match mode {
                SearchMode::Standard => {
                    let parsed = parse_standard_query(trimmed)?;
                    if !parsed.unsatisfiable {
                        for rec in self.docs.values() {
                            if !options.filter.as_ref().is_none_or(|f| {
                                doc_matches_filter(
                                    &rec.tags,
                                    rec.category.as_deref(),
                                    rec.timestamp,
                                    f,
                                    normalized_filter_prefix.as_deref(),
                                )
                            }) {
                                continue;
                            }
                            if parsed.is_match_all {
                                scored.push((rec, 1.0));
                                continue;
                            }
                            if let Some(score) = self.score_parsed_query(&parsed, &rec.id, total_docs) {
                                scored.push((rec, score));
                            }
                        }
                    }
                    if let Some((field, ch)) = parsed.sole_single_cjk() {
                        SnippetPlan::SingleCjk(field, ch)
                    } else {
                        let positive: Vec<QueryClause> =
                            parsed.positive_clauses().into_iter().cloned().collect();
                        SnippetPlan::Clauses(positive)
                    }
                },
                SearchMode::Phrase => {
                    let slots = analyze_text_detailed(trimmed);
                    let terms: Vec<(usize, String)> = if !slots.filtered_positions.is_empty() {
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
                    };
                    if !terms.is_empty() {
                        for rec in self.docs.values() {
                            if !options.filter.as_ref().is_none_or(|f| {
                                doc_matches_filter(
                                    &rec.tags,
                                    rec.category.as_deref(),
                                    rec.timestamp,
                                    f,
                                    normalized_filter_prefix.as_deref(),
                                )
                            }) {
                                continue;
                            }
                            let s = self.title_index.phrase_score(&terms, &rec.id, total_docs) * TITLE_BOOST
                                + self.body_index.phrase_score(&terms, &rec.id, total_docs) * BODY_BOOST;
                            if s > 0.0 {
                                scored.push((rec, s));
                            }
                        }
                    }
                    SnippetPlan::Phrase(terms)
                },
                SearchMode::Prefix => {
                    let prefixes: Vec<String> = analyze_text(trimmed).into_iter().map(|t| t.text).collect();
                    if !prefixes.is_empty() {
                        for rec in self.docs.values() {
                            if !options.filter.as_ref().is_none_or(|f| {
                                doc_matches_filter(
                                    &rec.tags,
                                    rec.category.as_deref(),
                                    rec.timestamp,
                                    f,
                                    normalized_filter_prefix.as_deref(),
                                )
                            }) {
                                continue;
                            }
                            let mut total_score = 0.0;
                            let mut matched_all = true;
                            for p in &prefixes {
                                let s = self.title_index.prefix_score(p, &rec.id, total_docs) * TITLE_BOOST
                                    + self.body_index.prefix_score(p, &rec.id, total_docs) * BODY_BOOST;
                                if s <= 0.0 {
                                    matched_all = false;
                                    break;
                                }
                                total_score += s;
                            }
                            if matched_all {
                                scored.push((rec, total_score));
                            }
                        }
                    }
                    SnippetPlan::TokenMatcher(Box::new(move |_, tok: &str| {
                        prefixes.iter().any(|p| tok.starts_with(p))
                    }))
                },
                SearchMode::Fuzzy => {
                    let dist = options.fuzzy_distance.unwrap_or(1);
                    if dist > 2 {
                        return Err(SearchError::InvalidArgument(
                            "fuzzy_distance must be 0, 1, or 2".to_owned(),
                        ));
                    }
                    let max_dist = dist as usize;
                    let transposition = options.fuzzy_transposition.unwrap_or(true);
                    let query_terms: Vec<String> =
                        analyze_text(trimmed).into_iter().map(|t| t.text).collect();

                    let mut expanded: HashMap<String, usize> = HashMap::new();
                    for qt in &query_terms {
                        for cand in self
                            .title_index
                            .postings
                            .keys()
                            .chain(self.body_index.postings.keys())
                        {
                            if cand == CJK_GAP_TOKEN {
                                continue;
                            }
                            if let Some(d) = edit_distance(qt, cand, max_dist, transposition) {
                                expanded
                                    .entry(cand.clone())
                                    .and_modify(|prev| *prev = (*prev).min(d))
                                    .or_insert(d);
                            }
                        }
                    }

                    if !query_terms.is_empty() {
                        for rec in self.docs.values() {
                            if !options.filter.as_ref().is_none_or(|f| {
                                doc_matches_filter(
                                    &rec.tags,
                                    rec.category.as_deref(),
                                    rec.timestamp,
                                    f,
                                    normalized_filter_prefix.as_deref(),
                                )
                            }) {
                                continue;
                            }
                            let mut score = 0.0;
                            for (term, d) in &expanded {
                                let weight = 1.0 / (1.0 + *d as f64);
                                score += weight
                                    * (self.title_index.bm25_term_score(term, &rec.id, total_docs)
                                        * TITLE_BOOST
                                        + self.body_index.bm25_term_score(term, &rec.id, total_docs)
                                            * BODY_BOOST);
                            }
                            if score > 0.0 {
                                scored.push((rec, score));
                            }
                        }
                    }
                    let matched_set: HashSet<String> = expanded.into_keys().collect();
                    SnippetPlan::TokenMatcher(Box::new(move |_, tok: &str| matched_set.contains(tok)))
                },
            }
        };

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));

        let total_hits = scored.len() as u64;
        let facets = match normalized_facet_prefix.as_deref() {
            Some(prefix) => compute_facets(scored.iter().map(|(r, _)| r.category.as_deref()), prefix),
            None => Vec::new(),
        };

        let mut hits = Vec::new();
        if limit > 0 {
            for (rec, score) in scored.into_iter().skip(offset).take(limit) {
                let doc = RawStoredDocument::from(rec);
                let snippet = if include_snippets && !trimmed.is_empty() {
                    match &snippet_plan {
                        SnippetPlan::None => None,
                        SnippetPlan::SingleCjk(field, ch) => {
                            build_single_cjk_snippet(&doc.title, &doc.body, *field, *ch, snippet_max_chars)
                        },
                        SnippetPlan::Clauses(clauses) => build_clauses_snippet(
                            &doc.title,
                            &doc.body,
                            &analyze_text_detailed,
                            clauses,
                            snippet_max_chars,
                        ),
                        SnippetPlan::Phrase(terms) => build_phrase_snippet(
                            &doc.title,
                            &doc.body,
                            &analyze_text_detailed,
                            terms,
                            snippet_max_chars,
                        ),
                        SnippetPlan::TokenMatcher(matcher) => {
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
        let count = self.docs.len() as u64;
        (count, u32::from(count > 0))
    }

    pub fn close(&mut self) {
        self.pending.clear();
    }

    fn score_clause(&self, clause: &QueryClause, doc_id: &str, total_docs: usize) -> f64 {
        let user_boost = f64::from(clause.boost.unwrap_or(1.0));
        let score_in = |idx: &FieldIndex, boost: f64| -> f64 {
            let raw = match &clause.kind {
                ClauseKind::Term(t) => idx.bm25_term_score(t, doc_id, total_docs),
                ClauseKind::Phrase(terms) => idx.phrase_score(terms, doc_id, total_docs),
                ClauseKind::Prefix(p) => idx.prefix_score(p, doc_id, total_docs),
                ClauseKind::SingleCjk(ch) => idx.single_cjk_score(*ch, doc_id, total_docs),
            };
            raw * boost * user_boost
        };
        match clause.field {
            FieldScope::Both => {
                score_in(&self.title_index, TITLE_BOOST) + score_in(&self.body_index, BODY_BOOST)
            },
            FieldScope::Title => score_in(&self.title_index, TITLE_BOOST),
            FieldScope::Body => score_in(&self.body_index, BODY_BOOST),
        }
    }

    fn score_expr(&self, expr: &QueryExpr, doc_id: &str, total_docs: usize) -> Option<f64> {
        match expr {
            QueryExpr::Clause(c) => {
                let s = self.score_clause(c, doc_id, total_docs);
                if c.boost == Some(0.0) {
                    // Explicit `^0` still requires the clause to match while contributing 0 score.
                    let unboosted = self.score_clause(
                        &QueryClause {
                            field: c.field,
                            kind: c.kind.clone(),
                            boost: None,
                        },
                        doc_id,
                        total_docs,
                    );
                    (unboosted > 0.0).then_some(0.0)
                } else {
                    (s > 0.0).then_some(s)
                }
            },
            QueryExpr::MatchAll => Some(0.0),
            QueryExpr::And(children) => {
                let mut sum = 0.0;
                for child in children {
                    sum += self.score_expr(child, doc_id, total_docs)?;
                }
                Some(sum)
            },
            QueryExpr::Or(children) => {
                let mut sum = 0.0;
                let mut matched = false;
                for child in children {
                    if let Some(s) = self.score_expr(child, doc_id, total_docs) {
                        matched = true;
                        sum += s;
                    }
                }
                matched.then_some(sum)
            },
            QueryExpr::Not(inner) => {
                if self.score_expr(inner, doc_id, total_docs).is_some() {
                    None
                } else {
                    Some(0.0)
                }
            },
        }
    }

    fn score_parsed_query(&self, parsed: &ParsedQuery, doc_id: &str, total_docs: usize) -> Option<f64> {
        if parsed.unsatisfiable {
            return None;
        }
        for expr in &parsed.must_not {
            if self.score_expr(expr, doc_id, total_docs).is_some() {
                return None;
            }
        }

        let mut total_score = 0.0;
        for expr in &parsed.must {
            total_score += self.score_expr(expr, doc_id, total_docs)?;
        }

        let has_must = !parsed.must.is_empty();
        let has_should = !parsed.should.is_empty();
        let mut matched_any_should = false;

        for expr in &parsed.should {
            if let Some(s) = self.score_expr(expr, doc_id, total_docs) {
                matched_any_should = true;
                total_score += s;
            }
        }

        if has_should && !has_must && !matched_any_should {
            return None;
        }
        if !has_must && !has_should {
            // Only MustNot clauses; document survived exclusion.
            return Some(1.0);
        }
        Some(total_score.max(1e-6))
    }

    fn rebuild_indexes(&mut self) {
        self.title_index.clear();
        self.body_index.clear();
        for rec in self.docs.values() {
            self.title_index.insert(&rec.id, &rec.title);
            self.body_index.insert(&rec.id, &rec.body);
        }
    }
}

fn save_snapshot_docs(path: &Path, docs: &HashMap<String, PersistedRecord>, generation: u64) -> Result<()> {
    write_and_rename_snapshot_docs(path, docs, generation)?;
    sync_parent_dir(path)?;
    Ok(())
}

fn write_and_rename_snapshot_docs(
    path: &Path,
    docs: &HashMap<String, PersistedRecord>,
    generation: u64,
) -> Result<()> {
    reject_symlink(path)?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut documents: Vec<PersistedRecord> = docs.values().cloned().collect();
    documents.sort_by(|a, b| a.id.cmp(&b.id));
    let snapshot = SnapshotFile {
        version: 1,
        generation,
        documents,
    };
    let (tmp_path, file) = create_unique_temp_file(parent, "memory_index")?;
    let write_res = (|| -> Result<()> {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, &snapshot).map_err(|err| SearchError::Io(err.to_string()))?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(SearchError::from(err));
    }
    Ok(())
}
