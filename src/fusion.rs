//! Hybrid ranking fusion algorithms (Reciprocal Rank Fusion and weighted min-max linear fusion).

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::HashMap;

#[cfg(feature = "nsh")]
use nsh_core::element::JsObject;
use serde::{Deserialize, Serialize};

use crate::error::{Result, SearchError};
use crate::types::{FusionStrategy, SearchHit, SearchResponse};

/// Single `(id, score)` ranking entry accepted by standalone `fuseRankings` bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct RankedItem {
    /// External document identifier.
    pub id: String,
    /// Engine-native score (higher is better).
    pub score: f64,
}

/// Optional configuration passed to standalone `fuseRankings`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
#[cfg_attr(feature = "nsh", prop(exact))]
pub struct FuseRankingsOptions {
    /// Fusion algorithm (`"rrf"` or `"linear"`, default `"rrf"`).
    pub strategy: Option<FusionStrategy>,
    /// RRF damping parameter `k > 0` (default `60.0`).
    pub rrf_k: Option<f64>,
    /// Weight applied to lexical contribution (default `1.0` for RRF, `0.5` for linear).
    pub lexical_weight: Option<f64>,
    /// Weight applied to dense vector contribution (default `1.0` for RRF, `0.5` for linear).
    pub vector_weight: Option<f64>,
}

/// Configuration governing hybrid score fusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusionConfig {
    /// Selected fusion strategy (`Rrf` or `Linear`).
    pub strategy: FusionStrategy,
    /// RRF damping parameter `k > 0` (typically `60.0`).
    pub rrf_k: f64,
    /// Weight applied to lexical contribution (`>= 0.0`).
    pub lexical_weight: f64,
    /// Weight applied to dense vector contribution (`>= 0.0`).
    pub vector_weight: f64,
}

impl FusionConfig {
    /// Builds a validated [`FusionConfig`] from optional user parameters.
    pub fn from_options(options: &FuseRankingsOptions) -> Result<Self> {
        let strategy = options.strategy.unwrap_or(FusionStrategy::Rrf);
        let default_weight = match strategy {
            FusionStrategy::Rrf => 1.0,
            FusionStrategy::Linear => 0.5,
        };
        let config = Self {
            strategy,
            rrf_k: options.rrf_k.unwrap_or(60.0),
            lexical_weight: options.lexical_weight.unwrap_or(default_weight),
            vector_weight: options.vector_weight.unwrap_or(default_weight),
        };
        config.validate()?;
        Ok(config)
    }

    /// Validates fusion parameters to prevent NaN, negative weights, or division by zero.
    pub fn validate(&self) -> Result<()> {
        if !self.lexical_weight.is_finite() || self.lexical_weight < 0.0 {
            return Err(SearchError::InvalidArgument(
                "lexical_weight must be finite and >= 0".to_owned(),
            ));
        }
        if !self.vector_weight.is_finite() || self.vector_weight < 0.0 {
            return Err(SearchError::InvalidArgument("vector_weight must be finite and >= 0".to_owned()));
        }
        if self.lexical_weight == 0.0 && self.vector_weight == 0.0 {
            return Err(SearchError::InvalidArgument(
                "at least one of lexical_weight or vector_weight must be > 0".to_owned(),
            ));
        }
        if self.strategy == FusionStrategy::Rrf && (!self.rrf_k.is_finite() || self.rrf_k <= 0.0) {
            return Err(SearchError::InvalidArgument("rrf_k must be finite and > 0".to_owned()));
        }
        Ok(())
    }
}

/// Fused candidate entry combining lexical and dense vector signals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(JsObject))]
pub struct FusedCandidate {
    /// Document identifier.
    pub id: String,
    /// Final fused score (higher is better).
    pub score: f64,
    /// Raw lexical BM25 score if present in lexical candidates.
    pub lexical_score: Option<f64>,
    /// Raw vector similarity score if present in vector candidates.
    pub vector_score: Option<f64>,
}

#[derive(Default)]
struct RankedPair {
    lexical: Option<(usize, f64)>,
    vector: Option<(usize, f64)>,
}

/// Merges ranked lexical `(doc_id, bm25_score)` and vector `(doc_id, similarity_score)` lists.
///
/// Both input lists must already be ordered descending by their respective score.
pub fn fuse_rankings(
    lexical: &[(String, f64)],
    vector: &[(String, f64)],
    config: FusionConfig,
) -> Result<Vec<FusedCandidate>> {
    config.validate()?;

    for (_, score) in lexical.iter().chain(vector.iter()) {
        if !score.is_finite() {
            return Err(SearchError::InvalidArgument("ranking scores must be finite".to_owned()));
        }
    }

    let mut entries: HashMap<&str, RankedPair> = HashMap::with_capacity(lexical.len() + vector.len());

    for (rank, (id, score)) in lexical.iter().enumerate() {
        entries
            .entry(id.as_str())
            .or_default()
            .lexical
            .get_or_insert((rank + 1, *score));
    }
    for (rank, (id, score)) in vector.iter().enumerate() {
        entries
            .entry(id.as_str())
            .or_default()
            .vector
            .get_or_insert((rank + 1, *score));
    }

    let lex_bounds = min_max_scores(entries.values().filter_map(|p| p.lexical.map(|(_, s)| s)));
    let vec_bounds = min_max_scores(entries.values().filter_map(|p| p.vector.map(|(_, s)| s)));

    let mut fused: Vec<FusedCandidate> = Vec::with_capacity(entries.len());
    for (id, pair) in entries {
        let lex = pair.lexical;
        let vec = pair.vector;
        let score = match config.strategy {
            FusionStrategy::Rrf => {
                let lex_part = lex.map_or(0.0, |(r, _)| config.lexical_weight / (config.rrf_k + r as f64));
                let vec_part = vec.map_or(0.0, |(r, _)| config.vector_weight / (config.rrf_k + r as f64));
                lex_part + vec_part
            },
            FusionStrategy::Linear => {
                let lex_part =
                    lex.map_or(0.0, |(_, s)| config.lexical_weight * normalize_score(s, lex_bounds));
                let vec_part =
                    vec.map_or(0.0, |(_, s)| config.vector_weight * normalize_score(s, vec_bounds));
                lex_part + vec_part
            },
        };
        if !score.is_finite() {
            return Err(SearchError::InvalidArgument(
                "fused score overflowed finite f64 range".to_owned(),
            ));
        }
        fused.push(FusedCandidate {
            id: id.to_owned(),
            score,
            lexical_score: lex.map(|(_, s)| s),
            vector_score: vec.map(|(_, s)| s),
        });
    }

    fused.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| cmp_opt_f64_desc(a.lexical_score, b.lexical_score))
            .then_with(|| cmp_opt_f64_desc(a.vector_score, b.vector_score))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(fused)
}

/// Fuses two complete [`SearchResponse`] payloads (for example, Meilisearch lexical hits and
/// Qdrant dense vector hits) into a single ranked [`SearchResponse`].
pub fn hybrid_fuse_responses(
    lexical: &SearchResponse,
    vector: &SearchResponse,
    config: FusionConfig,
    limit: usize,
) -> Result<SearchResponse> {
    let lex_pairs: Vec<(String, f64)> = lexical
        .hits
        .iter()
        .map(|h| (h.id.clone(), h.lexical_score.unwrap_or(h.score)))
        .collect();
    let vec_pairs: Vec<(String, f64)> = vector
        .hits
        .iter()
        .map(|h| (h.id.clone(), h.vector_score.unwrap_or(h.score)))
        .collect();

    let fused = fuse_rankings(&lex_pairs, &vec_pairs, config)?;
    let total_hits = fused.len() as u64;

    let mut lex_map: HashMap<&str, &SearchHit> = HashMap::with_capacity(lexical.hits.len());
    for hit in &lexical.hits {
        lex_map.entry(hit.id.as_str()).or_insert(hit);
    }
    let mut vec_map: HashMap<&str, &SearchHit> = HashMap::with_capacity(vector.hits.len());
    for hit in &vector.hits {
        vec_map.entry(hit.id.as_str()).or_insert(hit);
    }

    let mut hits = Vec::with_capacity(limit.min(fused.len()));
    for cand in fused.into_iter().take(limit) {
        let lex_hit = lex_map.get(cand.id.as_str()).copied();
        let vec_hit = vec_map.get(cand.id.as_str()).copied();
        let Some(primary) = lex_hit.or(vec_hit) else {
            continue;
        };
        let mut document = primary.document.clone();
        if let Some(vh) = vec_hit
            && vh.document.has_vector
        {
            document.has_vector = true;
            if document.vector_dimension.is_none() {
                document.vector_dimension = vh.document.vector_dimension;
            }
        }
        hits.push(SearchHit {
            id: cand.id,
            score: cand.score,
            lexical_score: cand.lexical_score,
            vector_score: cand.vector_score,
            snippet: lex_hit.and_then(|h| h.snippet.clone()),
            document,
        });
    }

    Ok(SearchResponse {
        hits,
        total_hits,
        facets: lexical.facets.clone(),
        took_ms: lexical.took_ms + vector.took_ms,
    })
}

fn cmp_opt_f64_desc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (b, a) {
        (Some(bs), Some(as_)) => bs.total_cmp(&as_),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => Ordering::Equal,
    }
}

fn min_max_scores(scores: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for score in scores {
        if score.is_finite() {
            min = min.min(score);
            max = max.max(score);
        }
    }
    if min.is_finite() && max.is_finite() {
        Some((min, max))
    } else {
        None
    }
}

fn normalize_score(score: f64, bounds: Option<(f64, f64)>) -> f64 {
    let Some((min, max)) = bounds else {
        return 0.0;
    };
    if !score.is_finite() {
        return 0.0;
    }
    if max == min {
        return 1.0;
    }
    let span = max - min;
    if span.is_finite() {
        // Direct subtraction preserves subnormal score ordering without underflowing to zero.
        ((score - min) / span).clamp(0.0, 1.0)
    } else {
        // Only scale by 0.5 when `max - min` overflows f64 (e.g. `[-f64::MAX, f64::MAX]`).
        let half_span = (max * 0.5) - (min * 0.5);
        (((score * 0.5) - (min * 0.5)) / half_span).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_promotes_documents_present_in_both_rankings() {
        let lexical = vec![
            ("doc-a".to_owned(), 10.0),
            ("doc-shared".to_owned(), 8.0),
            ("doc-b".to_owned(), 4.0),
        ];
        let vector = vec![
            ("doc-c".to_owned(), 0.98),
            ("doc-shared".to_owned(), 0.92),
            ("doc-d".to_owned(), 0.70),
        ];
        let fused = fuse_rankings(
            &lexical,
            &vector,
            FusionConfig {
                strategy: FusionStrategy::Rrf,
                rrf_k: 60.0,
                lexical_weight: 1.0,
                vector_weight: 1.0,
            },
        )
        .expect("rrf fusion");
        assert_eq!(fused[0].id, "doc-shared");
        assert!(fused[0].lexical_score.is_some());
        assert!(fused[0].vector_score.is_some());
    }

    #[test]
    fn linear_fusion_respects_weights() {
        let lexical = vec![("lex-only".to_owned(), 10.0), ("vec-only".to_owned(), 1.0)];
        let vector = vec![("vec-only".to_owned(), 0.99), ("lex-only".to_owned(), 0.10)];
        let vec_heavy = fuse_rankings(
            &lexical,
            &vector,
            FusionConfig {
                strategy: FusionStrategy::Linear,
                rrf_k: 60.0,
                lexical_weight: 0.2,
                vector_weight: 0.8,
            },
        )
        .expect("linear fusion");
        assert_eq!(vec_heavy[0].id, "vec-only");
    }
}
