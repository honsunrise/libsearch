//! Shared data structures, query parser, Damerau-Levenshtein matcher, facet aggregator,
//! and snippet highlighter used across embedded full-text engines.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Result, SearchError};
use crate::schema::{facet_matches_prefix, normalize_facet_path};
use crate::tokenizer::{AnalyzedSlots, analyze_text, analyze_text_detailed, is_cjk_char};
use crate::types::{FacetCount, HighlightSpan, SearchFilter, SnippetInfo, StoredDocument};

/// Validated and normalized document ready to be written into any full-text backend.
#[derive(Debug, Clone)]
pub(crate) struct PreparedDocument {
    pub id: String,
    pub title: String,
    pub body: String,
    pub tags: Vec<String>,
    pub category: Option<String>,
    pub timestamp: Option<i64>,
    pub metadata_json: Option<String>,
}

/// Stored document fields returned by a full-text backend prior to attaching vector status.
#[derive(Debug, Clone)]
pub(crate) struct RawStoredDocument {
    pub id: String,
    pub title: String,
    pub body: String,
    pub tags: Vec<String>,
    pub category: Option<String>,
    pub timestamp: Option<i64>,
    pub metadata_json: Option<String>,
}

impl RawStoredDocument {
    pub fn into_stored(self, vector_dimension: Option<u32>) -> StoredDocument {
        StoredDocument {
            id: self.id,
            title: self.title,
            body: self.body,
            tags: self.tags,
            category: self.category,
            timestamp: self.timestamp,
            metadata_json: self.metadata_json,
            has_vector: vector_dimension.is_some(),
            vector_dimension,
        }
    }
}

/// Single full-text hit returned by a local backend.
#[derive(Debug, Clone)]
pub(crate) struct LexicalHit {
    pub id: String,
    pub score: f64,
    pub snippet: Option<SnippetInfo>,
    pub document: RawStoredDocument,
}

/// Result returned by a local full-text backend search.
#[derive(Debug, Clone)]
pub(crate) struct LexicalSearchResult {
    pub hits: Vec<LexicalHit>,
    pub total_hits: u64,
    pub facets: Vec<FacetCount>,
}

/// Field restriction parsed from `title:...` or `body:...` query clauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldScope {
    Both,
    Title,
    Body,
}

const MAX_PAREN_DEPTH: usize = 64;

/// Matching primitive inside a parsed standard query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClauseKind {
    Term(String),
    /// Phrase terms with relative position offsets from the first token in the phrase.
    Phrase(Vec<(usize, String)>),
    Prefix(String),
    /// Single CJK character matched anywhere inside unigrams or bigrams.
    SingleCjk(char),
}

/// Single clause in a parsed standard boolean query.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QueryClause {
    pub field: FieldScope,
    pub kind: ClauseKind,
    pub boost: Option<f32>,
}

/// Boolean expression AST preserving explicit parentheses, negation, match-all `*`,
/// and `AND` > `OR` precedence.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum QueryExpr {
    Clause(QueryClause),
    MatchAll,
    And(Vec<QueryExpr>),
    Or(Vec<QueryExpr>),
    Not(Box<QueryExpr>),
}

impl QueryExpr {
    fn collect_positive_clauses<'a>(&'a self, out: &mut Vec<&'a QueryClause>) {
        match self {
            Self::Clause(c) => out.push(c),
            Self::MatchAll | Self::Not(_) => {},
            Self::And(children) | Self::Or(children) => {
                for child in children {
                    child.collect_positive_clauses(out);
                }
            },
        }
    }

    fn collect_all_clauses<'a>(&'a self, out: &mut Vec<&'a QueryClause>) {
        match self {
            Self::Clause(c) => out.push(c),
            Self::MatchAll => {},
            Self::And(children) | Self::Or(children) => {
                for child in children {
                    child.collect_all_clauses(out);
                }
            },
            Self::Not(inner) => inner.collect_all_clauses(out),
        }
    }
}

/// Engine-independent parsed representation of a standard boolean query.
///
/// Preserves explicit parenthesized grouping, group-level field scopes (`title:(...)`),
/// boosts (`^2.0`), inner negation (`(alpha AND -beta)`), and standard boolean precedence
/// (`AND` binds tighter than `OR`):
/// - `must`: required expressions (`+` or `AND`-connected with `+`, all must match).
/// - `must_not`: excluded expressions (`-`, none may match).
/// - `should`: disjunction of optional/positive expressions. When `must` is empty and `should`
///   is non-empty, at least one `should` expression must match; when `must` is non-empty, matching
///   `should` expressions boost ranking without excluding docs.
#[derive(Debug, Clone, Default)]
pub(crate) struct ParsedQuery {
    pub is_match_all: bool,
    pub unsatisfiable: bool,
    #[cfg_attr(not(feature = "tantivy"), allow(dead_code))]
    pub had_dropped_conjunction: bool,
    pub must: Vec<QueryExpr>,
    pub must_not: Vec<QueryExpr>,
    pub should: Vec<QueryExpr>,
}

impl ParsedQuery {
    /// Returns all positive (non-negated) leaf clauses for snippet matching.
    pub fn positive_clauses(&self) -> Vec<&QueryClause> {
        let mut out = Vec::new();
        for expr in self.must.iter().chain(self.should.iter()) {
            expr.collect_positive_clauses(&mut out);
        }
        out
    }

    /// Returns all leaf clauses (including negated clauses) for feature detection.
    #[cfg_attr(not(feature = "tantivy"), allow(dead_code))]
    pub fn all_clauses(&self) -> Vec<&QueryClause> {
        let mut out = Vec::new();
        for expr in self
            .must
            .iter()
            .chain(self.should.iter())
            .chain(self.must_not.iter())
        {
            expr.collect_all_clauses(&mut out);
        }
        out
    }

    /// Returns `Some((field, ch))` if this query consists solely of a single CJK char clause.
    pub fn sole_single_cjk(&self) -> Option<(FieldScope, char)> {
        if self.must.is_empty()
            && self.must_not.is_empty()
            && self.should.len() == 1
            && let QueryExpr::Clause(c) = &self.should[0]
            && let ClauseKind::SingleCjk(ch) = c.kind
        {
            Some((c.field, ch))
        } else {
            None
        }
    }

    /// Returns `true` if any clause in `must` or `should` carries an explicit `^boost`.
    #[cfg_attr(not(feature = "sqlite-fts5"), allow(dead_code))]
    pub fn has_any_boost(&self) -> bool {
        self.positive_clauses().iter().any(|c| c.boost.is_some())
    }

    /// Returns `true` if any `QueryExpr::Not` occurs outside a conjunction that has a positive sibling
    /// (for example, inside an `Or` branch like `alpha OR -beta`) or if `QueryExpr::MatchAll` appears
    /// inside an expression tree.
    #[cfg_attr(not(any(feature = "sqlite-fts5", feature = "tantivy")), allow(dead_code))]
    pub fn needs_ast_eval(&self) -> bool {
        self.must
            .iter()
            .chain(self.should.iter())
            .chain(self.must_not.iter())
            .any(expr_needs_ast_eval)
    }
}

#[cfg_attr(not(any(feature = "sqlite-fts5", feature = "tantivy")), allow(dead_code))]
fn expr_needs_ast_eval(expr: &QueryExpr) -> bool {
    match expr {
        QueryExpr::Clause(_) => false,
        QueryExpr::MatchAll | QueryExpr::Not(_) => true,
        QueryExpr::Or(children) => children.iter().any(expr_needs_ast_eval),
        QueryExpr::And(children) => {
            let has_pos = children
                .iter()
                .any(|c| !matches!(c, QueryExpr::Not(_) | QueryExpr::MatchAll));
            if !has_pos {
                return true;
            }
            children.iter().any(|c| match c {
                QueryExpr::Not(inner) => expr_needs_ast_eval(inner),
                other => expr_needs_ast_eval(other),
            })
        },
    }
}

/// Parses a standard boolean full-text query using the default lightweight analyzer.
pub(crate) fn parse_standard_query(raw: &str) -> Result<ParsedQuery> {
    parse_standard_query_with(raw, &analyze_text_detailed)
}

/// Parses a standard boolean full-text query supporting `+`, `-`, `AND`, `OR`, parentheses `(...)`,
/// boosts (`^weight`), quoted phrases, `title:` / `body:` field prefixes (including `title:(...)`),
/// CJK bigrams, and single-character CJK recall, using the caller-provided `analyzer`.
pub(crate) fn parse_standard_query_with(
    raw: &str,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
) -> Result<ParsedQuery> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(ParsedQuery {
            is_match_all: true,
            ..ParsedQuery::default()
        });
    }

    // Single-character CJK query: match standalone unigram or any bigram containing it.
    let mut chars = trimmed.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && is_cjk_char(ch)
    {
        return Ok(ParsedQuery {
            should: vec![QueryExpr::Clause(QueryClause {
                field: FieldScope::Both,
                kind: ClauseKind::SingleCjk(ch),
                boost: None,
            })],
            ..ParsedQuery::default()
        });
    }

    let tokens = lex_query_tokens(trimmed);
    let mut pos = 0usize;
    let top_chains = parse_top_level_chains(&tokens, &mut pos)?;
    if pos < tokens.len() {
        return Err(SearchError::InvalidArgument(
            "unbalanced closing parenthesis `)` in query".to_owned(),
        ));
    }

    let mut must: Vec<QueryExpr> = Vec::new();
    let mut must_not: Vec<QueryExpr> = Vec::new();
    let mut should: Vec<QueryExpr> = Vec::new();
    let mut unsatisfiable = false;
    let mut had_dropped_conjunction = false;
    let mut had_should_chain = false;

    for chain in top_chains {
        let mut positive_raw: Vec<RawExpr> = Vec::new();
        let mut chain_is_must = false;
        let mut negative_raw: Vec<RawExpr> = Vec::new();
        for factor in chain.factors {
            match factor.prefix {
                Some('+') => {
                    chain_is_must = true;
                    positive_raw.push(factor.expr);
                },
                Some('-') => {
                    negative_raw.push(factor.expr);
                },
                _ => {
                    positive_raw.push(factor.expr);
                },
            }
        }

        // Preserve explicit `OR` branch semantics on BOTH sides of `OR` (such as `-beta OR alpha`,
        // `alpha OR -beta`, and `京 OR beta AND -gamma`): keep negations inside their own branch
        // rather than hoisting them into global `must_not`. Implicit whitespace `alpha -beta`
        // keeps global exclusion semantics.
        if chain.in_explicit_or && !chain_is_must && !negative_raw.is_empty() {
            had_should_chain = true;
            let is_conj = positive_raw.len() + negative_raw.len() > 1;
            let mut branch_parts: Vec<QueryExpr> =
                Vec::with_capacity(positive_raw.len() + negative_raw.len());
            let mut branch_ok = true;
            let mut saw_match_all = false;
            for pos_expr in &positive_raw {
                match lower_raw_expr(pos_expr, FieldScope::Both, analyzer, &mut had_dropped_conjunction)? {
                    LoweredExpr::Expr(expr) => branch_parts.push(expr),
                    LoweredExpr::MatchAll => {
                        saw_match_all = true;
                    },
                    LoweredExpr::Unsatisfiable => {
                        branch_ok = false;
                        if is_conj {
                            had_dropped_conjunction = true;
                        }
                        break;
                    },
                }
            }
            if branch_ok {
                for neg_expr in &negative_raw {
                    match lower_raw_expr(neg_expr, FieldScope::Both, analyzer, &mut had_dropped_conjunction)?
                    {
                        LoweredExpr::Expr(expr) => branch_parts.push(QueryExpr::Not(Box::new(expr))),
                        LoweredExpr::Unsatisfiable => {
                            saw_match_all = true;
                        },
                        LoweredExpr::MatchAll => {
                            branch_ok = false;
                            break;
                        },
                    }
                }
            }
            if branch_ok {
                if branch_parts.len() == 1 {
                    should.push(branch_parts.pop().expect("single"));
                } else if branch_parts.len() > 1 {
                    should.push(QueryExpr::And(branch_parts));
                } else if saw_match_all {
                    // Tautological branch (e.g. `-<140 a's>`): keep as branch-level MatchAll so
                    // global `must` / `must_not` constraints are never discarded.
                    should.push(QueryExpr::MatchAll);
                }
            }
            continue;
        }

        for neg in negative_raw {
            if let LoweredExpr::Expr(expr) =
                lower_raw_expr(&neg, FieldScope::Both, analyzer, &mut had_dropped_conjunction)?
            {
                must_not.push(expr);
            }
        }

        if positive_raw.is_empty() {
            continue;
        }
        let is_conjunction = positive_raw.len() > 1;
        let mut lowered_conj = Vec::with_capacity(positive_raw.len());
        let mut chain_ok = true;
        let mut saw_match_all = false;
        for raw_expr in &positive_raw {
            match lower_raw_expr(raw_expr, FieldScope::Both, analyzer, &mut had_dropped_conjunction)? {
                LoweredExpr::Expr(expr) => lowered_conj.push(expr),
                LoweredExpr::MatchAll => {
                    saw_match_all = true;
                },
                LoweredExpr::Unsatisfiable => {
                    chain_ok = false;
                    if is_conjunction {
                        had_dropped_conjunction = true;
                    }
                    break;
                },
            }
        }

        if chain_is_must {
            if !chain_ok {
                unsatisfiable = true;
            } else if lowered_conj.len() == 1 {
                must.push(lowered_conj.pop().expect("single"));
            } else if lowered_conj.len() > 1 {
                must.push(QueryExpr::And(lowered_conj));
            } else if saw_match_all {
                must.push(QueryExpr::MatchAll);
            } else {
                unsatisfiable = true;
            }
        } else {
            had_should_chain = true;
            if chain_ok {
                if lowered_conj.len() == 1 {
                    should.push(lowered_conj.pop().expect("single"));
                } else if lowered_conj.len() > 1 {
                    should.push(QueryExpr::And(lowered_conj));
                } else if saw_match_all {
                    should.push(QueryExpr::MatchAll);
                }
            }
        }
    }

    let required_should_empty = must.is_empty() && had_should_chain && should.is_empty();
    if unsatisfiable || required_should_empty || (must.is_empty() && must_not.is_empty() && should.is_empty())
    {
        Ok(ParsedQuery {
            is_match_all: false,
            unsatisfiable: true,
            had_dropped_conjunction,
            must: Vec::new(),
            must_not: Vec::new(),
            should: Vec::new(),
        })
    } else if must.is_empty()
        && must_not.is_empty()
        && should.len() == 1
        && matches!(should[0], QueryExpr::MatchAll)
    {
        Ok(ParsedQuery {
            is_match_all: true,
            unsatisfiable: false,
            had_dropped_conjunction,
            must: Vec::new(),
            must_not: Vec::new(),
            should: Vec::new(),
        })
    } else {
        Ok(ParsedQuery {
            is_match_all: false,
            unsatisfiable: false,
            had_dropped_conjunction,
            must,
            must_not,
            should,
        })
    }
}

enum QueryToken {
    LParen { prefix: Option<char>, field: FieldScope },
    RParen,
    And,
    Or,
    Item(RawQueryItem),
}

struct TopChain {
    in_explicit_or: bool,
    factors: Vec<TopFactor>,
}

struct TopFactor {
    prefix: Option<char>,
    expr: RawExpr,
}

enum RawExpr {
    Item(RawQueryItem),
    Scoped { field: FieldScope, inner: Box<RawExpr> },
    And(Vec<RawExpr>),
    Or(Vec<RawExpr>),
    Not(Box<RawExpr>),
}

enum LoweredExpr {
    Expr(QueryExpr),
    /// Trivially satisfied (for example, standalone `*` or excluding an unindexable token).
    MatchAll,
    Unsatisfiable,
}

fn parse_top_level_chains(tokens: &[QueryToken], pos: &mut usize) -> Result<Vec<TopChain>> {
    let mut chains: Vec<TopChain> = Vec::new();
    let mut pending_and = false;
    let mut pending_or = false;

    while *pos < tokens.len() {
        match &tokens[*pos] {
            QueryToken::RParen => break,
            QueryToken::And => {
                pending_and = true;
                pending_or = false;
                *pos += 1;
            },
            QueryToken::Or => {
                if let Some(prev) = chains.last_mut() {
                    prev.in_explicit_or = true;
                }
                pending_and = false;
                pending_or = true;
                *pos += 1;
            },
            QueryToken::LParen { prefix, field } => {
                let prefix = *prefix;
                let field = *field;
                *pos += 1;
                let inner = parse_paren_or(tokens, pos, 1)?;
                if !matches!(tokens.get(*pos), Some(QueryToken::RParen)) {
                    return Err(SearchError::InvalidArgument(
                        "unclosed opening parenthesis `(` in query".to_owned(),
                    ));
                }
                *pos += 1;
                let scoped = if field == FieldScope::Both {
                    inner
                } else {
                    RawExpr::Scoped {
                        field,
                        inner: Box::new(inner),
                    }
                };
                let factor = TopFactor { prefix, expr: scoped };
                if pending_and && let Some(last) = chains.last_mut() {
                    last.factors.push(factor);
                } else {
                    chains.push(TopChain {
                        in_explicit_or: pending_or,
                        factors: vec![factor],
                    });
                }
                pending_and = false;
                pending_or = false;
            },
            QueryToken::Item(item) => {
                let factor = TopFactor {
                    prefix: item.prefix,
                    expr: RawExpr::Item(item.clone()),
                };
                *pos += 1;
                if pending_and && let Some(last) = chains.last_mut() {
                    last.factors.push(factor);
                } else {
                    chains.push(TopChain {
                        in_explicit_or: pending_or,
                        factors: vec![factor],
                    });
                }
                pending_and = false;
                pending_or = false;
            },
        }
    }

    Ok(chains)
}

fn parse_paren_or(tokens: &[QueryToken], pos: &mut usize, depth: usize) -> Result<RawExpr> {
    if depth > MAX_PAREN_DEPTH {
        return Err(SearchError::InvalidArgument(format!(
            "query parenthesis nesting exceeds maximum depth of {MAX_PAREN_DEPTH}"
        )));
    }
    let mut branches: Vec<RawExpr> = Vec::new();
    while *pos < tokens.len() {
        match &tokens[*pos] {
            QueryToken::RParen => break,
            QueryToken::Or => {
                *pos += 1;
            },
            _ => {
                branches.push(parse_paren_and(tokens, pos, depth)?);
            },
        }
    }
    if branches.len() == 1 {
        Ok(branches.pop().expect("single"))
    } else {
        Ok(RawExpr::Or(branches))
    }
}

fn parse_paren_and(tokens: &[QueryToken], pos: &mut usize, depth: usize) -> Result<RawExpr> {
    let mut factors: Vec<RawExpr> = vec![parse_paren_atom(tokens, pos, depth)?];
    while matches!(tokens.get(*pos), Some(QueryToken::And)) {
        *pos += 1;
        if matches!(tokens.get(*pos), None | Some(QueryToken::RParen | QueryToken::Or)) {
            break;
        }
        factors.push(parse_paren_atom(tokens, pos, depth)?);
    }
    if factors.len() == 1 {
        Ok(factors.pop().expect("single"))
    } else {
        Ok(RawExpr::And(factors))
    }
}

fn parse_paren_atom(tokens: &[QueryToken], pos: &mut usize, depth: usize) -> Result<RawExpr> {
    match tokens.get(*pos) {
        Some(QueryToken::LParen { prefix, field }) => {
            let prefix = *prefix;
            let field = *field;
            *pos += 1;
            let inner = parse_paren_or(tokens, pos, depth + 1)?;
            if !matches!(tokens.get(*pos), Some(QueryToken::RParen)) {
                return Err(SearchError::InvalidArgument(
                    "unclosed opening parenthesis `(` in query".to_owned(),
                ));
            }
            *pos += 1;
            let scoped = if field == FieldScope::Both {
                inner
            } else {
                RawExpr::Scoped {
                    field,
                    inner: Box::new(inner),
                }
            };
            if prefix == Some('-') {
                Ok(RawExpr::Not(Box::new(scoped)))
            } else {
                Ok(scoped)
            }
        },
        Some(QueryToken::Item(item)) => {
            let neg = item.prefix == Some('-');
            let expr = RawExpr::Item(item.clone());
            *pos += 1;
            if neg {
                Ok(RawExpr::Not(Box::new(expr)))
            } else {
                Ok(expr)
            }
        },
        _ => Err(SearchError::InvalidArgument(
            "unexpected token inside parenthesized query group".to_owned(),
        )),
    }
}

fn lower_raw_expr(
    raw: &RawExpr,
    inherited_field: FieldScope,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
    had_dropped_conjunction: &mut bool,
) -> Result<LoweredExpr> {
    match raw {
        RawExpr::Scoped { field, inner } => {
            let effective = if *field == FieldScope::Both {
                inherited_field
            } else {
                *field
            };
            lower_raw_expr(inner, effective, analyzer, had_dropped_conjunction)
        },
        RawExpr::Item(item) => {
            // Standalone unquoted `*` (including with a boost like `*^2`) is a match-all clause.
            if !item.quoted {
                let (head, _) = split_boost_suffix(item.text.as_str())?;
                if head == "*" {
                    return Ok(LoweredExpr::MatchAll);
                }
            }
            let effective_field = if item.field == FieldScope::Both {
                inherited_field
            } else {
                item.field
            };
            match analyze_raw_item(item, analyzer, had_dropped_conjunction)? {
                Some((kind, boost)) => Ok(LoweredExpr::Expr(QueryExpr::Clause(QueryClause {
                    field: effective_field,
                    kind,
                    boost,
                }))),
                None => Ok(LoweredExpr::Unsatisfiable),
            }
        },
        RawExpr::Not(inner) => {
            match lower_raw_expr(inner, inherited_field, analyzer, had_dropped_conjunction)? {
                LoweredExpr::Expr(expr) => Ok(LoweredExpr::Expr(QueryExpr::Not(Box::new(expr)))),
                LoweredExpr::Unsatisfiable => Ok(LoweredExpr::MatchAll),
                LoweredExpr::MatchAll => Ok(LoweredExpr::Unsatisfiable),
            }
        },
        RawExpr::And(children) => {
            if children.is_empty() {
                return Ok(LoweredExpr::Unsatisfiable);
            }
            let is_conj = children.len() > 1;
            let mut out = Vec::with_capacity(children.len());
            let mut saw_match_all = false;
            for child in children {
                match lower_raw_expr(child, inherited_field, analyzer, had_dropped_conjunction)? {
                    LoweredExpr::Expr(expr) => out.push(expr),
                    LoweredExpr::MatchAll => {
                        saw_match_all = true;
                    },
                    LoweredExpr::Unsatisfiable => {
                        if is_conj {
                            *had_dropped_conjunction = true;
                        }
                        return Ok(LoweredExpr::Unsatisfiable);
                    },
                }
            }
            if out.is_empty() {
                Ok(if saw_match_all {
                    LoweredExpr::MatchAll
                } else {
                    LoweredExpr::Unsatisfiable
                })
            } else if out.len() == 1 {
                Ok(LoweredExpr::Expr(out.pop().expect("single")))
            } else {
                Ok(LoweredExpr::Expr(QueryExpr::And(out)))
            }
        },
        RawExpr::Or(children) => {
            let mut out = Vec::with_capacity(children.len());
            for child in children {
                match lower_raw_expr(child, inherited_field, analyzer, had_dropped_conjunction)? {
                    LoweredExpr::Expr(expr) => out.push(expr),
                    LoweredExpr::MatchAll => return Ok(LoweredExpr::MatchAll),
                    LoweredExpr::Unsatisfiable => {},
                }
            }
            if out.is_empty() {
                Ok(LoweredExpr::Unsatisfiable)
            } else if out.len() == 1 {
                Ok(LoweredExpr::Expr(out.pop().expect("single")))
            } else {
                Ok(LoweredExpr::Expr(QueryExpr::Or(out)))
            }
        },
    }
}

fn parse_boost_number(tail: &str) -> Result<Option<f32>> {
    if let Ok(val) = tail.parse::<f64>() {
        if !val.is_finite() || val < 0.0 || val > 1e18 {
            return Err(SearchError::InvalidArgument(format!(
                "query boost `^{tail}` must be a finite non-negative number <= 1e18"
            )));
        }
        return Ok(Some(val as f32));
    }
    Ok(None)
}

fn split_boost_suffix(raw: &str) -> Result<(&str, Option<f32>)> {
    let Some((head, tail)) = raw.rsplit_once('^') else {
        return Ok((raw, None));
    };
    if head.is_empty() || tail.is_empty() {
        return Ok((raw, None));
    }
    if let Some(boost) = parse_boost_number(tail)? {
        return Ok((head, Some(boost)));
    }
    Ok((raw, None))
}

fn analyze_raw_item(
    item: &RawQueryItem,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
    had_dropped_conjunction: &mut bool,
) -> Result<Option<(ClauseKind, Option<f32>)>> {
    let (without_boost, boost) = if item.quoted {
        let boost = match item.raw_boost.as_deref() {
            Some(tail) => match parse_boost_number(tail)? {
                Some(v) => Some(v),
                None => {
                    return Err(SearchError::InvalidArgument(format!(
                        "invalid quoted phrase boost `^{tail}`"
                    )));
                },
            },
            None => None,
        };
        (item.text.as_str(), boost)
    } else {
        split_boost_suffix(item.text.as_str())?
    };

    let is_wildcard_prefix = !item.quoted && without_boost.ends_with('*') && without_boost.len() > 1;
    let clean_text = if is_wildcard_prefix {
        &without_boost[..without_boost.len() - 1]
    } else {
        without_boost
    };

    let slots = analyzer(clean_text);
    // Any token dropped by MAX_TOKEN_BYTES inside a phrase makes the exact phrase unsatisfiable
    // (mark `had_dropped_conjunction` so Tantivy does not re-parse and downgrade the phrase).
    if !slots.filtered_positions.is_empty() {
        if !slots.tokens.is_empty() {
            *had_dropped_conjunction = true;
        }
        return Ok(None);
    }
    if slots.tokens.is_empty() {
        return Ok(None);
    }

    let analyzed = slots.tokens;
    let kind = if item.quoted || analyzed.len() > 1 {
        let base = analyzed[0].position;
        ClauseKind::Phrase(
            analyzed
                .into_iter()
                .map(|t| (t.position - base, t.text))
                .collect(),
        )
    } else if is_wildcard_prefix {
        ClauseKind::Prefix(analyzed[0].text.clone())
    } else {
        let tok = &analyzed[0].text;
        let mut cs = tok.chars();
        if let (Some(c), None) = (cs.next(), cs.next())
            && is_cjk_char(c)
        {
            ClauseKind::SingleCjk(c)
        } else {
            ClauseKind::Term(tok.clone())
        }
    };
    Ok(Some((kind, boost)))
}

#[derive(Clone)]
struct RawQueryItem {
    prefix: Option<char>,
    field: FieldScope,
    quoted: bool,
    text: String,
    raw_boost: Option<String>,
}

fn lex_query_tokens(input: &str) -> Vec<QueryToken> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }

        if chars[i] == '(' {
            tokens.push(QueryToken::LParen {
                prefix: None,
                field: FieldScope::Both,
            });
            i += 1;
            continue;
        }
        if chars[i] == ')' {
            tokens.push(QueryToken::RParen);
            i += 1;
            continue;
        }

        let mut prefix = None;
        if (chars[i] == '+' || chars[i] == '-') && i + 1 < chars.len() && !chars[i + 1].is_whitespace() {
            prefix = Some(chars[i]);
            i += 1;
        }

        // Check for optional `title:` or `body:` field prefix (including `title:(...)`).
        let mut field = FieldScope::Both;
        let rest: String = chars[i..].iter().collect();
        if let Some(after) = rest.strip_prefix("title:") {
            if !after.is_empty() && !after.starts_with(char::is_whitespace) {
                field = FieldScope::Title;
                i += "title:".chars().count();
            }
        } else if let Some(after) = rest.strip_prefix("body:")
            && !after.is_empty()
            && !after.starts_with(char::is_whitespace)
        {
            field = FieldScope::Body;
            i += "body:".chars().count();
        }

        if i < chars.len() && chars[i] == '(' {
            tokens.push(QueryToken::LParen { prefix, field });
            i += 1;
            continue;
        }

        if i < chars.len() && chars[i] == '"' {
            i += 1;
            let mut phrase = String::new();
            while i < chars.len() && chars[i] != '"' {
                phrase.push(chars[i]);
                i += 1;
            }
            if i < chars.len() && chars[i] == '"' {
                i += 1;
            }
            // Bind an immediately following `^boost` suffix (e.g. `"alpha beta"^2`) to the phrase.
            let mut raw_boost = None;
            if i < chars.len() && chars[i] == '^' {
                i += 1;
                let mut b = String::new();
                while i < chars.len() && !chars[i].is_whitespace() && chars[i] != '(' && chars[i] != ')' {
                    b.push(chars[i]);
                    i += 1;
                }
                if !b.is_empty() {
                    raw_boost = Some(b);
                }
            }
            if !phrase.trim().is_empty() {
                tokens.push(QueryToken::Item(RawQueryItem {
                    prefix,
                    field,
                    quoted: true,
                    text: phrase,
                    raw_boost,
                }));
            }
        } else {
            let mut word = String::new();
            while i < chars.len() && !chars[i].is_whitespace() && chars[i] != '(' && chars[i] != ')' {
                word.push(chars[i]);
                i += 1;
            }
            if !word.is_empty() {
                if prefix.is_none() && field == FieldScope::Both && word == "AND" {
                    tokens.push(QueryToken::And);
                } else if prefix.is_none() && field == FieldScope::Both && word == "OR" {
                    tokens.push(QueryToken::Or);
                } else {
                    tokens.push(QueryToken::Item(RawQueryItem {
                        prefix,
                        field,
                        quoted: false,
                        text: word,
                        raw_boost: None,
                    }));
                }
            }
        }
    }

    tokens
}

/// Validates a [`SearchFilter`] and returns its normalized `category_prefix`, if set.
pub(crate) fn validate_filter(filter: &SearchFilter) -> Result<Option<String>> {
    if let (Some(min), Some(max)) = (filter.timestamp_min, filter.timestamp_max)
        && min > max
    {
        return Err(SearchError::InvalidArgument(
            "timestamp_min cannot be greater than timestamp_max".to_owned(),
        ));
    }
    match filter.category_prefix.as_deref() {
        Some(raw) => Ok(Some(normalize_facet_path(raw)?)),
        None => Ok(None),
    }
}

/// Checks whether document metadata satisfies all predicates in `filter`.
pub(crate) fn doc_matches_filter(
    tags: &[String],
    category: Option<&str>,
    timestamp: Option<i64>,
    filter: &SearchFilter,
    normalized_prefix: Option<&str>,
) -> bool {
    if let Some(required_tags) = &filter.tags {
        for tag in required_tags {
            if !tags.iter().any(|t| t == tag) {
                return false;
            }
        }
    }
    if let Some(prefix) = normalized_prefix
        && prefix != "/"
        && !facet_matches_prefix(category, prefix)
    {
        return false;
    }
    if let Some(min_ts) = filter.timestamp_min {
        match timestamp {
            Some(ts) if ts >= min_ts => {},
            _ => return false,
        }
    }
    if let Some(max_ts) = filter.timestamp_max {
        match timestamp {
            Some(ts) if ts <= max_ts => {},
            _ => return false,
        }
    }
    true
}

/// Aggregates direct child facet counts under `normalized_prefix`, matching Tantivy `FacetCollector`.
pub(crate) fn compute_facets<'a>(
    categories: impl Iterator<Item = Option<&'a str>>,
    normalized_prefix: &str,
) -> Vec<FacetCount> {
    let mut counts: HashMap<String, u64> = HashMap::new();
    for cat_opt in categories {
        let Some(cat) = cat_opt else {
            continue;
        };
        let rest = if normalized_prefix == "/" {
            cat.strip_prefix('/')
        } else {
            cat.strip_prefix(normalized_prefix)
                .and_then(|r| r.strip_prefix('/'))
        };
        let Some(rest) = rest else {
            continue;
        };
        let Some(child_seg) = rest.split('/').next().filter(|s| !s.is_empty()) else {
            continue;
        };
        let child_path = if normalized_prefix == "/" {
            format!("/{child_seg}")
        } else {
            format!("{normalized_prefix}/{child_seg}")
        };
        *counts.entry(child_path).or_insert(0) += 1;
    }

    let mut out: Vec<FacetCount> = counts
        .into_iter()
        .map(|(path, count)| FacetCount { path, count })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.path.cmp(&b.path)));
    out
}

/// Resolves and validates `snippet_max_chars` without overriding explicit positive bounds.
pub(crate) fn resolve_snippet_max_chars(requested: Option<u32>, default_max: usize) -> Result<usize> {
    match requested {
        None => Ok(default_max),
        Some(0) => Err(SearchError::InvalidArgument(
            "snippet_max_chars must be greater than 0".to_owned(),
        )),
        Some(n) => Ok(n as usize),
    }
}

/// Computes Levenshtein (or Damerau-Levenshtein when `transposition` is true) edit distance on chars.
pub(crate) fn edit_distance(a: &str, b: &str, max_dist: usize, transposition: bool) -> Option<usize> {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    if m.abs_diff(n) > max_dist {
        return None;
    }
    if m == 0 {
        return (n <= max_dist).then_some(n);
    }
    if n == 0 {
        return (m <= max_dist).then_some(m);
    }

    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }

    for i in 1..=m {
        let mut row_min = usize::MAX;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if transposition && i > 1 && j > 1 && ac[i - 1] == bc[j - 2] && ac[i - 2] == bc[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
            row_min = row_min.min(best);
        }
        if row_min > max_dist {
            return None;
        }
    }

    let dist = dp[m][n];
    (dist <= max_dist).then_some(dist)
}

/// Builds a highlighted [`SnippetInfo`] from `body` (falling back to `title`) for a set of
/// parsed positive [`QueryClause`]s, matching exact phrases (distinguishing true CJK gaps from
/// filtered-out overlong tokens) and respecting per-clause [`FieldScope`].
pub(crate) fn build_clauses_snippet(
    title: &str,
    body: &str,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
    clauses: &[QueryClause],
    max_chars: usize,
) -> Option<SnippetInfo> {
    if max_chars == 0 || clauses.is_empty() {
        return None;
    }
    if let Some(snip) = clauses_snippet_for_field(body, FieldScope::Body, analyzer, clauses, max_chars) {
        return Some(snip);
    }
    clauses_snippet_for_field(title, FieldScope::Title, analyzer, clauses, max_chars)
}

/// Builds a highlighted [`SnippetInfo`] matching an exact phrase (respecting token order,
/// relative positions, and true CJK separator gaps), checking `body` before falling back to `title`.
pub(crate) fn build_phrase_snippet(
    title: &str,
    body: &str,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
    terms: &[(usize, String)],
    max_chars: usize,
) -> Option<SnippetInfo> {
    if max_chars == 0 || terms.is_empty() {
        return None;
    }
    let clause = QueryClause {
        field: FieldScope::Both,
        kind: ClauseKind::Phrase(terms.to_vec()),
        boost: None,
    };
    build_clauses_snippet(title, body, analyzer, &[clause], max_chars)
}

fn clauses_snippet_for_field(
    text: &str,
    field: FieldScope,
    analyzer: &dyn Fn(&str) -> AnalyzedSlots,
    clauses: &[QueryClause],
    max_chars: usize,
) -> Option<SnippetInfo> {
    if text.is_empty() || max_chars == 0 {
        return None;
    }
    let active: Vec<&QueryClause> = clauses
        .iter()
        .filter(|c| c.field == FieldScope::Both || c.field == field)
        .collect();
    if active.is_empty() {
        return None;
    }

    let slots = analyzer(text);
    let tokens = slots.tokens;
    let cjk_gap_set: HashSet<usize> = slots.cjk_gap_positions.into_iter().collect();
    let mut by_pos: Option<HashMap<usize, Vec<usize>>> = None;
    let mut raw_ranges: Vec<Range<usize>> = Vec::new();

    for clause in active {
        match &clause.kind {
            ClauseKind::Term(t) => {
                for tok in &tokens {
                    if tok.text == *t {
                        raw_ranges.push(tok.offset_from..tok.offset_to);
                    }
                }
            },
            ClauseKind::Prefix(p) => {
                for tok in &tokens {
                    if tok.text.starts_with(p) {
                        raw_ranges.push(tok.offset_from..tok.offset_to);
                    }
                }
            },
            ClauseKind::SingleCjk(ch) => {
                let ch_len = ch.len_utf8();
                for (idx, c) in text.char_indices() {
                    if c == *ch {
                        raw_ranges.push(idx..(idx + ch_len));
                    }
                }
            },
            ClauseKind::Phrase(terms) => {
                if terms.is_empty() {
                    continue;
                }
                let index_map = by_pos.get_or_insert_with(|| {
                    let mut m: HashMap<usize, Vec<usize>> = HashMap::new();
                    for (idx, tok) in tokens.iter().enumerate() {
                        m.entry(tok.position).or_default().push(idx);
                    }
                    m
                });
                let base_rel = terms[0].0;
                for first_tok in &tokens {
                    if first_tok.text != terms[0].1 {
                        continue;
                    }
                    let base_pos = first_tok.position;
                    let mut prev_rel = base_rel;
                    let mut end_byte = first_tok.offset_to;
                    let mut matched = true;
                    for &(rel_offset, ref expected) in &terms[1..] {
                        for gap_rel in (prev_rel + 1)..rel_offset {
                            let gap_pos = base_pos + gap_rel - base_rel;
                            if !cjk_gap_set.contains(&gap_pos) {
                                matched = false;
                                break;
                            }
                        }
                        if !matched {
                            break;
                        }
                        let target_pos = base_pos + rel_offset - base_rel;
                        if let Some(cands) = index_map.get(&target_pos)
                            && let Some(&matched_idx) = cands.iter().find(|&&i| tokens[i].text == *expected)
                        {
                            end_byte = end_byte.max(tokens[matched_idx].offset_to);
                            prev_rel = rel_offset;
                        } else {
                            matched = false;
                            break;
                        }
                    }
                    if matched && first_tok.offset_from < end_byte {
                        raw_ranges.push(first_tok.offset_from..end_byte);
                    }
                }
            },
        }
    }

    if raw_ranges.is_empty() {
        return None;
    }
    Some(window_snippet(text, &raw_ranges, max_chars))
}

/// Builds a highlighted [`SnippetInfo`] from `body` (falling back to `title`) using analyzed token
/// byte offsets and a field-scoped caller-supplied token predicate.
pub(crate) fn build_scoped_text_snippet(
    title: &str,
    body: &str,
    matcher: &dyn Fn(FieldScope, &str) -> bool,
    max_chars: usize,
) -> Option<SnippetInfo> {
    build_scoped_analyzed_snippet(title, body, &analyze_text, matcher, max_chars)
}

/// Builds a highlighted [`SnippetInfo`] using a custom token analyzer (for example, Tantivy's
/// Snowball analyzer) and a field-scoped token predicate so field-qualified queries never
/// highlight unqueried fields.
pub(crate) fn build_scoped_analyzed_snippet(
    title: &str,
    body: &str,
    analyzer: &dyn Fn(&str) -> Vec<crate::tokenizer::AnalyzedToken>,
    matcher: &dyn Fn(FieldScope, &str) -> bool,
    max_chars: usize,
) -> Option<SnippetInfo> {
    if let Some(snip) = snippet_for_field(body, analyzer, &|tok| matcher(FieldScope::Body, tok), max_chars) {
        return Some(snip);
    }
    snippet_for_field(title, analyzer, &|tok| matcher(FieldScope::Title, tok), max_chars)
}

fn snippet_for_field(
    text: &str,
    analyzer: &dyn Fn(&str) -> Vec<crate::tokenizer::AnalyzedToken>,
    matcher: &dyn Fn(&str) -> bool,
    max_chars: usize,
) -> Option<SnippetInfo> {
    if text.is_empty() || max_chars == 0 {
        return None;
    }
    let tokens = analyzer(text);
    let raw_ranges: Vec<Range<usize>> = tokens
        .into_iter()
        .filter(|t| matcher(&t.text))
        .map(|t| t.offset_from..t.offset_to)
        .collect();
    if raw_ranges.is_empty() {
        return None;
    }
    Some(window_snippet(text, &raw_ranges, max_chars))
}

/// Windows `text` to at most `max_chars` Unicode scalar values centered on the first highlight range,
/// keeping all shifted highlight byte spans on valid UTF-8 character boundaries.
pub(crate) fn window_snippet(text: &str, raw_ranges: &[Range<usize>], max_chars: usize) -> SnippetInfo {
    let merged = coalesce_adjacent_ranges(raw_ranges);

    // Pick window centered on the first highlight within `max_chars` characters.
    let char_offsets: Vec<usize> = text.char_indices().map(|(idx, _)| idx).collect();
    let total_chars = char_offsets.len();
    let (win_start_byte, win_end_byte) = if total_chars <= max_chars || max_chars == 0 {
        (0, text.len())
    } else if let Some(first) = merged.first() {
        let first_hl_char = char_offsets
            .binary_search(&first.start)
            .unwrap_or_else(|pos| pos.saturating_sub(1));
        let half = max_chars / 2;
        let start_char = first_hl_char.saturating_sub(half);
        let end_char = (start_char + max_chars).min(total_chars);
        let start_char = end_char.saturating_sub(max_chars);
        let s_byte = char_offsets[start_char];
        let e_byte = if end_char >= total_chars {
            text.len()
        } else {
            char_offsets[end_char]
        };
        (s_byte, e_byte)
    } else {
        let e_byte = if max_chars >= total_chars {
            text.len()
        } else {
            char_offsets[max_chars]
        };
        (0, e_byte)
    };

    let fragment = text[win_start_byte..win_end_byte].to_owned();
    let shifted: Vec<Range<usize>> = merged
        .into_iter()
        .filter_map(|r| {
            let s = r.start.max(win_start_byte);
            let e = r.end.min(win_end_byte);
            if s < e
                && fragment.is_char_boundary(s - win_start_byte)
                && fragment.is_char_boundary(e - win_start_byte)
            {
                Some((s - win_start_byte)..(e - win_start_byte))
            } else {
                None
            }
        })
        .collect();

    let highlights: Vec<HighlightSpan> = shifted
        .iter()
        .filter_map(|r| {
            fragment.get(r.start..r.end).map(|matched| HighlightSpan {
                start: r.start as u32,
                end: r.end as u32,
                text: matched.to_owned(),
            })
        })
        .collect();
    let html = render_highlighted_html(&fragment, &shifted);
    SnippetInfo {
        html,
        fragment,
        highlights,
    }
}

/// Builds a highlighted snippet matching an exact single CJK character at its exact byte span,
/// respecting the requested [`FieldScope`].
pub(crate) fn build_single_cjk_snippet(
    title: &str,
    body: &str,
    field: FieldScope,
    ch: char,
    max_chars: usize,
) -> Option<SnippetInfo> {
    let for_field = |text: &str| -> Option<SnippetInfo> {
        if text.is_empty() || max_chars == 0 {
            return None;
        }
        let ch_len = ch.len_utf8();
        let ranges: Vec<Range<usize>> = text
            .char_indices()
            .filter_map(|(idx, c)| (c == ch).then_some(idx..(idx + ch_len)))
            .collect();
        if ranges.is_empty() {
            None
        } else {
            Some(window_snippet(text, &ranges, max_chars))
        }
    };
    match field {
        FieldScope::Title => for_field(title),
        FieldScope::Body => for_field(body),
        FieldScope::Both => for_field(body).or_else(|| for_field(title)),
    }
}

/// Merges overlapping or contiguous byte ranges.
pub(crate) fn coalesce_adjacent_ranges(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(sorted.len());
    for r in sorted {
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
            continue;
        }
        merged.push(r);
    }
    merged
}

/// Renders an HTML-escaped string with `<b>...</b>` tags around `ranges`.
pub(crate) fn render_highlighted_html(fragment: &str, ranges: &[Range<usize>]) -> String {
    let mut html = String::with_capacity(fragment.len() + ranges.len() * 7);
    let mut cursor = 0usize;
    for r in ranges {
        if r.start > cursor
            && let Some(plain) = fragment.get(cursor..r.start)
        {
            push_escaped_html(&mut html, plain);
        }
        if let Some(hl) = fragment.get(r.start..r.end) {
            html.push_str("<b>");
            push_escaped_html(&mut html, hl);
            html.push_str("</b>");
        }
        cursor = r.end;
    }
    if cursor < fragment.len()
        && let Some(tail) = fragment.get(cursor..)
    {
        push_escaped_html(&mut html, tail);
    }
    html
}

fn push_escaped_html(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            other => out.push(other),
        }
    }
}

/// Rejects `path` if it is a symbolic link (`lstat`), preventing sandbox escapes via symlinked index files.
pub(crate) fn reject_symlink(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(SearchError::AccessDenied {
            message: format!("refusing to access symlinked index path `{}`", path.display()),
            capability: "fs".to_owned(),
            target: path.display().to_string(),
        }),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(SearchError::from(err)),
    }
}

/// Recursively verifies that neither `dir` nor any entry inside it is a symbolic link.
///
/// Transient entries that vanish mid-scan (for example, a writer atomically renaming a temporary
/// snapshot file during a concurrent read-only open) are skipped cleanly instead of failing.
pub fn reject_symlinks_in_dir(dir: &Path) -> Result<()> {
    reject_symlink(dir)?;
    if !dir.exists() {
        return Ok(());
    }
    reject_symlinks_in_children(dir)
}

fn reject_symlinks_in_children(dir: &Path) -> Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(it) => it,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(SearchError::from(err)),
    };
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(SearchError::from(err)),
        };
        let path = entry.path();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(SearchError::from(err)),
        };
        if meta.file_type().is_symlink() {
            return Err(SearchError::AccessDenied {
                message: format!("refusing to access symlinked index file `{}`", path.display()),
                capability: "fs".to_owned(),
                target: path.display().to_string(),
            });
        }
        if meta.is_dir() {
            reject_symlinks_in_children(&path)?;
        }
    }
    Ok(())
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Exclusively creates a unique temporary file in `dir` (`create_new(true)`), never following symlinks.
pub(crate) fn create_unique_temp_file(dir: &Path, prefix: &str) -> Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{prefix}.{pid}.{seq}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(SearchError::from(err)),
        }
    }
    Err(SearchError::Io(format!(
        "failed to allocate unique temp file under `{}`",
        dir.display()
    )))
}

/// Syncs the parent directory entry of `path` on Unix so atomic renames survive power loss.
pub(crate) fn sync_parent_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dir = File::open(parent)?;
        if let Err(err) = dir.sync_all()
            && !matches!(err.kind(), std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported)
        {
            return Err(SearchError::from(err));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Recursively computes the total byte size of all files in `dir`, rejecting symlink roots
/// while skipping transient child entries that vanish during a concurrent commit.
pub(crate) fn directory_size_bytes(dir: &Path) -> Result<u64> {
    reject_symlink(dir)?;
    if !dir.exists() {
        return Ok(0);
    }
    directory_size_bytes_children(dir)
}

fn directory_size_bytes_children(dir: &Path) -> Result<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(it) => it,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(SearchError::from(err)),
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(SearchError::from(err)),
        };
        let path = entry.path();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(SearchError::from(err)),
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(directory_size_bytes_children(&path)?);
        }
    }
    Ok(total)
}
