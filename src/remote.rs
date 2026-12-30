//! Pure-Rust remote HTTP search and vector engine adapters (Meilisearch and Qdrant),
//! plus cross-engine hybrid fusion helpers.

#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use ureq::Agent;
use ureq::tls::{TlsConfig, TlsProvider};

use crate::engine::common::{coalesce_adjacent_ranges, render_highlighted_html, window_snippet};
use crate::error::{Result, SearchError};
use crate::fusion::{FusionConfig, hybrid_fuse_responses};
use crate::types::{
    DocumentInput, FacetCount, FusionStrategy, HighlightSpan, MeilisearchConfig, MeilisearchSearchOptions,
    QdrantConfig, QdrantPoint, QdrantSearchOptions, RemoteHealth, RemoteHybridOptions, RemoteTaskInfo,
    SearchHit, SearchResponse, SnippetInfo, StoredDocument, VectorMetric,
};

const DEFAULT_TIMEOUT_MS: u64 = 15_000;
const DEFAULT_LIMIT: u32 = 10;
const DEFAULT_RRF_K: f64 = 60.0;

fn build_http_agent(timeout_ms: Option<u64>) -> Result<Agent> {
    let ms = timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS);
    if ms == 0 {
        return Err(SearchError::InvalidArgument("timeout_ms must be greater than 0".to_owned()));
    }
    #[allow(deprecated)]
    let crypto = Arc::new(rustls::crypto::ring::default_provider());
    let tls_config = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(crypto)
        .build();
    let config = Agent::config_builder()
        .timeout_global(Some(Duration::from_millis(ms)))
        .max_redirects(0)
        .http_status_as_error(false)
        .tls_config(tls_config)
        .build();
    Ok(config.new_agent())
}

fn validate_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        r
    } else {
        return Err(SearchError::InvalidArgument(format!(
            "remote base_url must start with `http://` or `https://`, got `{raw}`"
        )));
    };
    if rest.is_empty()
        || trimmed.contains(char::is_whitespace)
        || trimmed.chars().any(char::is_control)
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('\\')
    {
        return Err(SearchError::InvalidArgument(format!("invalid remote base_url `{raw}`")));
    }
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(SearchError::InvalidArgument(format!(
            "invalid remote base_url authority `{raw}`"
        )));
    }
    if path.split('/').any(|seg| seg == "." || seg == "..") {
        return Err(SearchError::InvalidArgument(format!(
            "remote base_url cannot contain `.` or `..` path segments: `{raw}`"
        )));
    }
    Ok(trimmed.to_owned())
}

fn encode_path_segment(seg: &str) -> String {
    if seg == "." {
        return "%2E".to_owned();
    }
    if seg == ".." {
        return "%2E%2E".to_owned();
    }
    let mut out = String::with_capacity(seg.len());
    for byte in seg.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(hex_nibble(byte >> 4));
            out.push(hex_nibble(byte & 0x0f));
        }
    }
    out
}

fn hex_nibble(v: u8) -> char {
    match v {
        0..=9 => char::from(b'0' + v),
        10..=15 => char::from(b'A' + (v - 10)),
        _ => '0',
    }
}

fn read_text_response(mut resp: ureq::http::Response<ureq::Body>, engine: &str) -> Result<(u16, String)> {
    let status = resp.status().as_u16();
    let body_text = resp
        .body_mut()
        .read_to_string()
        .map_err(|err| SearchError::Remote(format!("{engine} failed to read response body: {err}")))?;
    Ok((status, body_text))
}

fn parse_strict_json_object(engine: &str, status: u16, body_text: &str) -> Result<Map<String, Value>> {
    let parsed_opt = serde_json::from_str::<Value>(body_text).ok();
    if !(200..300).contains(&status) {
        let detail = parsed_opt
            .as_ref()
            .and_then(|v| {
                v.get("message")
                    .or_else(|| v.get("status").and_then(|s| s.get("error")))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| body_text.trim().to_owned());
        return Err(SearchError::Remote(format!("{engine} HTTP {status}: {detail}")));
    }
    match parsed_opt {
        Some(Value::Object(map)) => Ok(map),
        _ => Err(SearchError::Remote(format!(
            "{engine} returned invalid non-JSON object response on HTTP {status}"
        ))),
    }
}

fn encode_qdrant_point_id(raw: &str) -> Result<Value> {
    if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
        // Reject leading-zero aliases like "001" so wire integer IDs round-trip identically
        // to string IDs during cross-engine hybrid fusion.
        if raw.len() > 1 && raw.starts_with('0') {
            return Err(SearchError::InvalidArgument(format!(
                "Qdrant integer point id `{raw}` must not have leading zeros"
            )));
        }
        if let Ok(num) = raw.parse::<u64>() {
            return Ok(Value::Number(num.into()));
        }
    }
    if is_canonical_lowercase_uuid(raw) {
        return Ok(Value::String(raw.to_owned()));
    }
    Err(SearchError::InvalidArgument(format!(
        "Qdrant point id `{raw}` must be a canonical unsigned 64-bit integer or lowercase UUID"
    )))
}

fn is_canonical_lowercase_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        match i {
            8 | 13 | 18 | 23 => {
                if b != b'-' {
                    return false;
                }
            },
            _ => {
                if !(b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                    return false;
                }
            },
        }
    }
    true
}

/// Pure-Rust HTTP REST client for a remote Meilisearch server.
#[derive(Clone)]
pub struct MeilisearchClient {
    base_url: String,
    api_key: Option<String>,
    index_uid: String,
    agent: Agent,
}

impl MeilisearchClient {
    /// Creates a new [`MeilisearchClient`] from validated connection parameters.
    pub fn new(config: MeilisearchConfig) -> Result<Self> {
        let base_url = validate_base_url(&config.base_url)?;
        if config.index_uid.trim().is_empty() {
            return Err(SearchError::InvalidArgument("Meilisearch index_uid cannot be empty".to_owned()));
        }
        let agent = build_http_agent(config.timeout_ms)?;
        Ok(Self {
            base_url,
            api_key: config.api_key.filter(|k| !k.is_empty()),
            index_uid: config.index_uid,
            agent,
        })
    }

    /// Returns the normalized base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the configured Meilisearch index UID.
    pub fn index_uid(&self) -> &str {
        &self.index_uid
    }

    /// Returns the full URL for `GET /health`.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url)
    }

    /// Returns the full URL for `POST /indexes/:uid/documents`.
    pub fn documents_url(&self) -> String {
        format!("{}/indexes/{}/documents", self.base_url, encode_path_segment(&self.index_uid))
    }

    /// Returns the full URL for `DELETE /indexes/:uid/documents/:id`.
    pub fn document_url(&self, id: &str) -> String {
        format!(
            "{}/indexes/{}/documents/{}",
            self.base_url,
            encode_path_segment(&self.index_uid),
            encode_path_segment(id)
        )
    }

    /// Returns the full URL for `POST /indexes/:uid/search`.
    pub fn search_url(&self) -> String {
        format!("{}/indexes/{}/search", self.base_url, encode_path_segment(&self.index_uid))
    }

    /// Checks Meilisearch server health via `GET /health`.
    pub fn health(&self) -> Result<RemoteHealth> {
        self.health_at_url(&self.health_url())
    }

    /// Checks Meilisearch server health using a pre-validated canonical request URL.
    pub fn health_at_url(&self, url: &str) -> Result<RemoteHealth> {
        let mut req = self.agent.get(url);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let resp = req
            .call()
            .map_err(|err| SearchError::Remote(format!("meilisearch health request failed: {err}")))?;
        let (status, text) = read_text_response(resp, "meilisearch")?;
        let body = parse_strict_json_object("meilisearch", status, &text)?;
        let status_str = body
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                SearchError::Remote("meilisearch health response missing `status` field".to_owned())
            })?
            .to_owned();
        Ok(RemoteHealth {
            ok: status_str == "available" || status_str == "ok",
            status: status_str,
            engine: "meilisearch".to_owned(),
        })
    }

    /// Upserts one or more documents via `POST /indexes/:uid/documents`.
    pub fn upsert_documents(&self, docs: &[DocumentInput]) -> Result<RemoteTaskInfo> {
        self.upsert_documents_at_url(&self.documents_url(), docs)
    }

    /// Upserts one or more documents using a pre-validated canonical request URL.
    pub fn upsert_documents_at_url(&self, url: &str, docs: &[DocumentInput]) -> Result<RemoteTaskInfo> {
        for doc in docs {
            if doc.id.trim().is_empty() {
                return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()));
            }
            if let Some(vec) = &doc.vector
                && (vec.is_empty() || vec.iter().any(|v| !v.is_finite()))
            {
                return Err(SearchError::InvalidArgument(
                    "document vector must be non-empty and finite".to_owned(),
                ));
            }
        }
        let payload: Vec<Value> = docs
            .iter()
            .map(|d| {
                let mut obj = Map::new();
                obj.insert("id".to_owned(), json!(d.id));
                obj.insert("title".to_owned(), json!(d.title));
                obj.insert("body".to_owned(), json!(d.body));
                obj.insert("tags".to_owned(), json!(d.tags.clone().unwrap_or_default()));
                if let Some(cat) = &d.category {
                    obj.insert("category".to_owned(), json!(cat));
                }
                if let Some(ts) = d.timestamp {
                    obj.insert("timestamp".to_owned(), json!(ts));
                }
                if let Some(meta) = &d.metadata_json {
                    obj.insert("metadata_json".to_owned(), json!(meta));
                }
                if let Some(vec) = &d.vector {
                    obj.insert("_vectors".to_owned(), json!({ "default": vec }));
                }
                Value::Object(obj)
            })
            .collect();

        let mut req = self.agent.post(url);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let resp = req
            .send_json(Value::Array(payload))
            .map_err(|err| SearchError::Remote(format!("meilisearch upsert failed: {err}")))?;
        let (status, text) = read_text_response(resp, "meilisearch")?;
        let body = parse_strict_json_object("meilisearch", status, &text)?;
        parse_meili_task(&body)
    }

    /// Deletes a single document by `id` via `DELETE /indexes/:uid/documents/:id`.
    pub fn delete_document(&self, id: &str) -> Result<RemoteTaskInfo> {
        if id.trim().is_empty() {
            return Err(SearchError::InvalidArgument("document id cannot be empty".to_owned()));
        }
        self.delete_document_at_url(&self.document_url(id))
    }

    /// Deletes a single document using a pre-validated canonical request URL.
    pub fn delete_document_at_url(&self, url: &str) -> Result<RemoteTaskInfo> {
        let mut req = self.agent.delete(url);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let resp = req
            .call()
            .map_err(|err| SearchError::Remote(format!("meilisearch delete failed: {err}")))?;
        let (status, text) = read_text_response(resp, "meilisearch")?;
        let body = parse_strict_json_object("meilisearch", status, &text)?;
        parse_meili_task(&body)
    }

    /// Executes a search via `POST /indexes/:uid/search` and normalizes hits into [`SearchResponse`].
    pub fn search(&self, query: &str, options: MeilisearchSearchOptions) -> Result<SearchResponse> {
        self.search_at_url(&self.search_url(), query, options)
    }

    /// Executes a Meilisearch search using a pre-validated canonical request URL.
    pub fn search_at_url(
        &self,
        url: &str,
        query: &str,
        options: MeilisearchSearchOptions,
    ) -> Result<SearchResponse> {
        let started = Instant::now();
        let mut req_body = Map::new();
        req_body.insert("q".to_owned(), json!(query));
        req_body.insert("limit".to_owned(), json!(options.limit.unwrap_or(DEFAULT_LIMIT)));
        req_body.insert("offset".to_owned(), json!(options.offset.unwrap_or(0)));
        req_body.insert("showRankingScore".to_owned(), json!(true));
        if let Some(filter) = options.filter {
            req_body.insert("filter".to_owned(), json!(filter));
        }
        if let Some(facets) = options.facets {
            req_body.insert("facets".to_owned(), json!(facets));
        }
        let highlight_attrs = options.attributes_to_highlight.unwrap_or_default();
        let highlight_requested = !highlight_attrs.is_empty();
        let allow_all_hl = highlight_attrs.iter().any(|a| a == "*");
        let allow_body_hl = allow_all_hl || highlight_attrs.iter().any(|a| a == "body");
        let allow_title_hl = allow_all_hl || highlight_attrs.iter().any(|a| a == "title");
        if highlight_requested {
            req_body.insert("attributesToHighlight".to_owned(), json!(highlight_attrs));
            // Request exact UTF-8 byte match offsets so snippet highlighting never collides
            // with literal characters or private-use code points in document text.
            req_body.insert("showMatchesPosition".to_owned(), json!(true));
        }
        let crop_attrs = options.attributes_to_crop.unwrap_or_default();
        if !crop_attrs.is_empty() {
            req_body.insert("attributesToCrop".to_owned(), json!(crop_attrs));
        }
        if let Some(len) = options.crop_length {
            req_body.insert("cropLength".to_owned(), json!(len));
        }
        let default_crop_words = options.crop_length.unwrap_or(10) as usize;
        let body_crop_words = resolve_field_crop_words(&crop_attrs, "body", default_crop_words);
        let title_crop_words = resolve_field_crop_words(&crop_attrs, "title", default_crop_words);
        if let Some(embedder) = options.hybrid_embedder {
            let mut hybrid = Map::new();
            hybrid.insert("embedder".to_owned(), json!(embedder));
            if let Some(ratio) = options.hybrid_semantic_ratio {
                if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
                    return Err(SearchError::InvalidArgument(
                        "hybrid_semantic_ratio must be finite and within [0.0, 1.0]".to_owned(),
                    ));
                }
                hybrid.insert("semanticRatio".to_owned(), json!(ratio));
            }
            req_body.insert("hybrid".to_owned(), Value::Object(hybrid));
        }

        let mut req = self.agent.post(url);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let resp = req
            .send_json(Value::Object(req_body))
            .map_err(|err| SearchError::Remote(format!("meilisearch search failed: {err}")))?;
        let (status, text) = read_text_response(resp, "meilisearch")?;
        let body = parse_strict_json_object("meilisearch", status, &text)?;

        let raw_hits = body
            .get("hits")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                SearchError::Remote("meilisearch search response missing `hits` array".to_owned())
            })?
            .clone();
        let total_hits = body
            .get("estimatedTotalHits")
            .or_else(|| body.get("totalHits"))
            .and_then(Value::as_u64)
            .unwrap_or(raw_hits.len() as u64);
        let took_ms = body
            .get("processingTimeMs")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| started.elapsed().as_secs_f64() * 1000.0);

        let mut hits = Vec::with_capacity(raw_hits.len());
        let hit_count = raw_hits.len();
        for (idx, item) in raw_hits.into_iter().enumerate() {
            let id = json_id_string(&item).ok_or_else(|| {
                SearchError::Remote(format!("meilisearch hit at index {idx} is missing `id`"))
            })?;
            let score = item
                .get("_rankingScore")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite())
                .unwrap_or_else(|| (hit_count - idx) as f64 / hit_count.max(1) as f64);
            let document = decode_stored_document_from_json(&id, &item);
            let snippet = if highlight_requested {
                parse_matches_position_snippet(
                    &item,
                    &document,
                    allow_body_hl,
                    allow_title_hl,
                    body_crop_words,
                    title_crop_words,
                )
                .or_else(|| {
                    if body_crop_words.is_some() || title_crop_words.is_some() {
                        build_crop_only_snippet(&document, body_crop_words, title_crop_words)
                    } else {
                        None
                    }
                })
            } else if body_crop_words.is_some() || title_crop_words.is_some() {
                build_crop_only_snippet(&document, body_crop_words, title_crop_words)
            } else {
                None
            };
            hits.push(SearchHit {
                id,
                score,
                lexical_score: Some(score),
                vector_score: None,
                snippet,
                document,
            });
        }

        let mut facets = Vec::new();
        if let Some(dist) = body.get("facetDistribution").and_then(Value::as_object) {
            for (attr, values) in dist {
                if let Some(val_map) = values.as_object() {
                    for (val, count) in val_map {
                        let path = if val.starts_with('/') {
                            val.clone()
                        } else {
                            format!("/{attr}/{val}")
                        };
                        facets.push(FacetCount {
                            path,
                            count: count.as_u64().unwrap_or(0),
                        });
                    }
                }
            }
            facets.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.path.cmp(&b.path)));
        }

        Ok(SearchResponse {
            hits,
            total_hits,
            facets,
            took_ms,
        })
    }
}

/// Pure-Rust HTTP REST client for a remote Qdrant vector search server.
#[derive(Clone)]
pub struct QdrantClient {
    base_url: String,
    api_key: Option<String>,
    collection: String,
    agent: Agent,
    cached_metric: Arc<Mutex<Option<VectorMetric>>>,
}

impl QdrantClient {
    /// Creates a new [`QdrantClient`] from validated connection parameters.
    pub fn new(config: QdrantConfig) -> Result<Self> {
        let base_url = validate_base_url(&config.base_url)?;
        if config.collection.trim().is_empty() {
            return Err(SearchError::InvalidArgument(
                "Qdrant collection name cannot be empty".to_owned(),
            ));
        }
        let agent = build_http_agent(config.timeout_ms)?;
        Ok(Self {
            base_url,
            api_key: config.api_key.filter(|k| !k.is_empty()),
            collection: config.collection,
            agent,
            cached_metric: Arc::new(Mutex::new(config.metric)),
        })
    }

    /// Returns the normalized base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the configured Qdrant collection name.
    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// Returns the full URL for `GET /healthz`.
    pub fn health_url(&self) -> String {
        format!("{}/healthz", self.base_url)
    }

    /// Returns the full URL for `PUT /collections/:name`.
    pub fn collection_url(&self) -> String {
        format!("{}/collections/{}", self.base_url, encode_path_segment(&self.collection))
    }

    /// Returns the full URL for `PUT /collections/:name/points?wait=true`.
    pub fn points_url(&self) -> String {
        format!(
            "{}/collections/{}/points?wait=true",
            self.base_url,
            encode_path_segment(&self.collection)
        )
    }

    /// Returns the full URL for `POST /collections/:name/points/delete?wait=true`.
    pub fn points_delete_url(&self) -> String {
        format!(
            "{}/collections/{}/points/delete?wait=true",
            self.base_url,
            encode_path_segment(&self.collection)
        )
    }

    /// Returns the full URL for `POST /collections/:name/points/search`.
    pub fn points_search_url(&self) -> String {
        format!(
            "{}/collections/{}/points/search",
            self.base_url,
            encode_path_segment(&self.collection)
        )
    }

    /// Checks Qdrant server health via `GET /healthz`.
    pub fn health(&self) -> Result<RemoteHealth> {
        self.health_at_url(&self.health_url())
    }

    /// Checks Qdrant server health using a pre-validated canonical request URL.
    pub fn health_at_url(&self, url: &str) -> Result<RemoteHealth> {
        let mut req = self.agent.get(url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .call()
            .map_err(|err| SearchError::Remote(format!("qdrant health request failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        if !(200..300).contains(&status) {
            let detail = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| {
                    v.get("status")
                        .and_then(|s| s.get("error"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| text.trim().to_owned());
            return Err(SearchError::Remote(format!("qdrant HTTP {status}: {detail}")));
        }
        let trimmed = text.trim();
        let status_str = if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
            map.get("title")
                .or_else(|| map.get("status"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    SearchError::Remote("qdrant health JSON missing `title` or `status`".to_owned())
                })?
                .to_owned()
        } else if trimmed.eq_ignore_ascii_case("healthz check passed") || trimmed.eq_ignore_ascii_case("ok") {
            trimmed.to_owned()
        } else {
            return Err(SearchError::Remote(
                "qdrant health endpoint returned unexpected non-health body".to_owned(),
            ));
        };
        Ok(RemoteHealth {
            ok: true,
            status: status_str,
            engine: "qdrant".to_owned(),
        })
    }

    /// Ensures the configured Qdrant collection exists with `dimension` and `metric`.
    ///
    /// Returns `true` if the collection was created or already exists with matching `dimension`
    /// and `metric`.
    pub fn ensure_collection(&self, dimension: u32, metric: VectorMetric) -> Result<bool> {
        let url = self.collection_url();
        self.ensure_collection_at_url(&url, Some(&url), dimension, metric)
    }

    /// Ensures the configured Qdrant collection exists using pre-validated canonical URLs.
    ///
    /// When the collection already exists (`409`), `verify_get_url` is queried to confirm that
    /// the existing collection's vector `size` and `distance` match the requested parameters.
    pub fn ensure_collection_at_url(
        &self,
        put_url: &str,
        verify_get_url: Option<&str>,
        dimension: u32,
        metric: VectorMetric,
    ) -> Result<bool> {
        if dimension == 0 {
            return Err(SearchError::InvalidArgument(
                "Qdrant vector dimension must be greater than 0".to_owned(),
            ));
        }
        let distance = match metric {
            VectorMetric::Cosine => "Cosine",
            VectorMetric::Dot => "Dot",
            VectorMetric::L2 => "Euclid",
        };
        let body_json = json!({
            "vectors": {
                "size": dimension,
                "distance": distance,
            }
        });
        let mut req = self.agent.put(put_url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .send_json(body_json)
            .map_err(|err| SearchError::Remote(format!("qdrant ensureCollection failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        if status == 409 {
            let Some(get_url) = verify_get_url else {
                return Err(SearchError::Remote(
                    "qdrant collection already exists (HTTP 409) and GET metadata access is unavailable to verify its dimension and metric"
                        .to_owned(),
                ));
            };
            let (existing_dim, existing_metric) = self.fetch_collection_spec(get_url)?;
            if existing_dim != dimension {
                return Err(SearchError::DimensionMismatch {
                    expected: dimension as usize,
                    actual: existing_dim as usize,
                });
            }
            if existing_metric != metric {
                return Err(SearchError::InvalidArgument(format!(
                    "existing Qdrant collection `{}` uses metric `{existing_metric:?}`, expected `{metric:?}`",
                    self.collection
                )));
            }
            if let Ok(mut guard) = self.cached_metric.lock() {
                *guard = Some(existing_metric);
            }
            return Ok(true);
        }
        let body = parse_strict_json_object("qdrant", status, &text)?;
        if body.get("result").is_none() && body.get("status").and_then(Value::as_str) != Some("ok") {
            return Err(SearchError::Remote(
                "qdrant ensureCollection response missing acknowledgement".to_owned(),
            ));
        }
        if let Ok(mut guard) = self.cached_metric.lock() {
            *guard = Some(metric);
        }
        Ok(true)
    }

    /// Upserts vector points into the Qdrant collection via `PUT /collections/:name/points?wait=true`.
    pub fn upsert_points(&self, points: &[QdrantPoint]) -> Result<RemoteTaskInfo> {
        self.upsert_points_at_url(&self.points_url(), points)
    }

    /// Upserts vector points using a pre-validated canonical request URL.
    pub fn upsert_points_at_url(&self, url: &str, points: &[QdrantPoint]) -> Result<RemoteTaskInfo> {
        let mut encoded = Vec::with_capacity(points.len());
        for pt in points {
            let encoded_id = encode_qdrant_point_id(&pt.id)?;
            if pt.vector.is_empty() || pt.vector.iter().any(|v| !v.is_finite()) {
                return Err(SearchError::InvalidArgument(
                    "point vector must be non-empty and finite".to_owned(),
                ));
            }
            let mut payload = Map::new();
            payload.insert("id".to_owned(), json!(pt.id));
            if let Some(title) = &pt.title {
                payload.insert("title".to_owned(), json!(title));
            }
            if let Some(body) = &pt.body {
                payload.insert("body".to_owned(), json!(body));
            }
            if let Some(tags) = &pt.tags {
                payload.insert("tags".to_owned(), json!(tags));
            }
            if let Some(cat) = &pt.category {
                payload.insert("category".to_owned(), json!(cat));
            }
            if let Some(ts) = pt.timestamp {
                payload.insert("timestamp".to_owned(), json!(ts));
            }
            if let Some(meta) = &pt.metadata_json {
                payload.insert("metadata_json".to_owned(), json!(meta));
            }
            encoded.push(json!({
                "id": encoded_id,
                "vector": pt.vector,
                "payload": Value::Object(payload),
            }));
        }

        let mut req = self.agent.put(url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .send_json(json!({ "points": encoded }))
            .map_err(|err| SearchError::Remote(format!("qdrant upsertPoints failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        let body = parse_strict_json_object("qdrant", status, &text)?;
        parse_qdrant_task(&body)
    }

    /// Deletes points by ID via `POST /collections/:name/points/delete?wait=true`.
    pub fn delete_points(&self, ids: &[String]) -> Result<RemoteTaskInfo> {
        self.delete_points_at_url(&self.points_delete_url(), ids)
    }

    /// Deletes points by ID using a pre-validated canonical request URL.
    pub fn delete_points_at_url(&self, url: &str, ids: &[String]) -> Result<RemoteTaskInfo> {
        let mut encoded_ids = Vec::with_capacity(ids.len());
        for id in ids {
            encoded_ids.push(encode_qdrant_point_id(id)?);
        }
        let mut req = self.agent.post(url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .send_json(json!({ "points": encoded_ids }))
            .map_err(|err| SearchError::Remote(format!("qdrant deletePoints failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        let body = parse_strict_json_object("qdrant", status, &text)?;
        parse_qdrant_task(&body)
    }

    /// Searches nearest neighbors via `POST /collections/:name/points/search`.
    pub fn search(&self, vector: &[f32], options: QdrantSearchOptions) -> Result<SearchResponse> {
        self.search_at_url(&self.points_search_url(), Some(&self.collection_url()), vector, options)
    }

    /// Searches nearest neighbors using pre-validated canonical search and optional collection-info URLs.
    pub fn search_at_url(
        &self,
        search_url: &str,
        collection_info_url: Option<&str>,
        vector: &[f32],
        options: QdrantSearchOptions,
    ) -> Result<SearchResponse> {
        if vector.is_empty() || vector.iter().any(|v| !v.is_finite()) {
            return Err(SearchError::InvalidArgument(
                "query vector must be non-empty and finite".to_owned(),
            ));
        }
        let started = Instant::now();
        let mut req_body = Map::new();
        req_body.insert("vector".to_owned(), json!(vector));
        req_body.insert("limit".to_owned(), json!(options.top_k.unwrap_or(DEFAULT_LIMIT)));
        req_body.insert("with_payload".to_owned(), json!(options.with_payload.unwrap_or(true)));
        if let Some(threshold) = options.score_threshold
            && !threshold.is_finite()
        {
            return Err(SearchError::InvalidArgument("qdrant score_threshold must be finite".to_owned()));
        }
        if let Some(filter_str) = options.filter_json {
            let filter_val: Value = serde_json::from_str(&filter_str).map_err(|err| {
                SearchError::InvalidArgument(format!("qdrant filter_json is not valid JSON: {err}"))
            })?;
            req_body.insert("filter".to_owned(), filter_val);
        }

        let metric = self.resolve_collection_metric(collection_info_url)?;

        if let Some(threshold) = options.score_threshold {
            match metric {
                VectorMetric::Cosine | VectorMetric::Dot => {
                    req_body.insert("score_threshold".to_owned(), json!(threshold));
                },
                VectorMetric::L2 => {
                    // Public L2 similarity matches local `VectorMetric::L2`: `1 / (1 + d^2)` in `(0, 1]`.
                    // Qdrant Euclid returns unsquared Euclidean distance `d`, so invert to
                    // `d <= sqrt((1 / threshold) - 1)`.
                    if threshold > 1.0 {
                        return Ok(SearchResponse {
                            hits: Vec::new(),
                            total_hits: 0,
                            facets: Vec::new(),
                            took_ms: started.elapsed().as_secs_f64() * 1000.0,
                        });
                    }
                    if threshold > 0.0 {
                        let max_dist = ((1.0 / threshold) - 1.0).max(0.0).sqrt();
                        // Qdrant's Euclid `check_threshold` uses strict `<`, so nudge the wire
                        // pre-filter slightly upward and enforce exact `>= threshold` client-side.
                        let wire_max = (max_dist as f32).next_up().next_up();
                        if wire_max.is_finite() {
                            req_body.insert("score_threshold".to_owned(), json!(f64::from(wire_max)));
                        }
                    }
                },
            }
        }

        let mut req = self.agent.post(search_url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .send_json(Value::Object(req_body))
            .map_err(|err| SearchError::Remote(format!("qdrant search failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        let body = parse_strict_json_object("qdrant", status, &text)?;

        let result_items = body
            .get("result")
            .and_then(Value::as_array)
            .ok_or_else(|| SearchError::Remote("qdrant search response missing `result` array".to_owned()))?
            .clone();
        let took_ms = body
            .get("time")
            .and_then(Value::as_f64)
            .map(|secs| secs * 1000.0)
            .unwrap_or_else(|| started.elapsed().as_secs_f64() * 1000.0);

        let mut hits = Vec::with_capacity(result_items.len());
        for (idx, item) in result_items.into_iter().enumerate() {
            let id = json_id_string(&item).ok_or_else(|| {
                SearchError::Remote(format!("qdrant search hit at index {idx} is missing `id`"))
            })?;
            let raw_score = item
                .get("score")
                .and_then(Value::as_f64)
                .filter(|s| s.is_finite())
                .unwrap_or(0.0);
            // Qdrant returns unsquared ascending Euclid distance `d`; convert to `1 / (1 + d^2)`
            // matching `VectorMetric::L2`.
            let score = match metric {
                VectorMetric::L2 => {
                    let d = raw_score.max(0.0);
                    1.0 / (1.0 + d * d)
                },
                VectorMetric::Cosine | VectorMetric::Dot => raw_score,
            };
            if let Some(threshold) = options.score_threshold
                && metric == VectorMetric::L2
                && score < threshold
            {
                continue;
            }
            let payload = item.get("payload").unwrap_or(&Value::Null);
            let mut document = decode_stored_document_from_json(&id, payload);
            document.has_vector = true;
            document.vector_dimension = Some(vector.len() as u32);
            hits.push(SearchHit {
                id,
                score,
                lexical_score: None,
                vector_score: Some(score),
                snippet: None,
                document,
            });
        }
        let total_hits = hits.len() as u64;

        Ok(SearchResponse {
            hits,
            total_hits,
            facets: Vec::new(),
            took_ms,
        })
    }

    fn fetch_collection_spec(&self, url: &str) -> Result<(u32, VectorMetric)> {
        let mut req = self.agent.get(url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        let resp = req
            .call()
            .map_err(|err| SearchError::Remote(format!("qdrant collection metadata lookup failed: {err}")))?;
        let (status, text) = read_text_response(resp, "qdrant")?;
        let body = parse_strict_json_object("qdrant", status, &text)?;
        let vectors = body
            .get("result")
            .and_then(|r| r.get("config"))
            .and_then(|c| c.get("params"))
            .and_then(|p| p.get("vectors"));
        let Some(size) = vectors
            .and_then(|v| v.get("size"))
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
        else {
            return Err(SearchError::Remote(
                "qdrant collection metadata missing `result.config.params.vectors.size`".to_owned(),
            ));
        };
        let Some(distance) = vectors.and_then(|v| v.get("distance")).and_then(Value::as_str) else {
            return Err(SearchError::Remote(
                "qdrant collection metadata missing `result.config.params.vectors.distance`".to_owned(),
            ));
        };
        let metric = match distance {
            "Euclid" => VectorMetric::L2,
            "Dot" => VectorMetric::Dot,
            "Cosine" => VectorMetric::Cosine,
            other => {
                return Err(SearchError::Unsupported(format!(
                    "Qdrant distance metric `{other}` is not supported; use Cosine, Dot, or Euclid"
                )));
            },
        };
        Ok((size, metric))
    }

    fn resolve_collection_metric(&self, collection_info_url: Option<&str>) -> Result<VectorMetric> {
        if let Ok(guard) = self.cached_metric.lock()
            && let Some(metric) = *guard
        {
            return Ok(metric);
        }
        let Some(url) = collection_info_url else {
            return Err(SearchError::Remote(
                "unable to determine Qdrant collection distance metric; set `QdrantConfig.metric` or grant GET access to `/collections/:name`"
                    .to_owned(),
            ));
        };
        let (_, metric) = self.fetch_collection_spec(url)?;
        if let Ok(mut guard) = self.cached_metric.lock() {
            *guard = Some(metric);
        }
        Ok(metric)
    }
}

/// Unified remote hybrid coordinator combining a [`MeilisearchClient`] and a [`QdrantClient`].
#[derive(Clone)]
pub struct RemoteSearch {
    meilisearch: MeilisearchClient,
    qdrant: QdrantClient,
}

impl RemoteSearch {
    /// Creates a [`RemoteSearch`] coordinator over existing Meilisearch and Qdrant clients.
    pub fn new(meilisearch: MeilisearchClient, qdrant: QdrantClient) -> Self {
        Self { meilisearch, qdrant }
    }

    /// Returns a reference to the underlying [`MeilisearchClient`].
    pub fn meilisearch(&self) -> &MeilisearchClient {
        &self.meilisearch
    }

    /// Returns a reference to the underlying [`QdrantClient`].
    pub fn qdrant(&self) -> &QdrantClient {
        &self.qdrant
    }

    /// Queries Meilisearch for full-text hits and Qdrant for dense vector hits, then fuses them
    /// using Reciprocal Rank Fusion (RRF) or weighted linear normalization.
    pub fn hybrid_search(
        &self,
        query: &str,
        vector: &[f32],
        options: RemoteHybridOptions,
    ) -> Result<SearchResponse> {
        hybrid_fuse_remote(&self.meilisearch, &self.qdrant, query, vector, options)
    }
}

/// Executes a cross-engine remote hybrid search against Meilisearch (full-text) and Qdrant (vector)
/// and merges the ranked hits via [`hybrid_fuse_responses`].
pub fn hybrid_fuse_remote(
    meilisearch: &MeilisearchClient,
    qdrant: &QdrantClient,
    query: &str,
    vector: &[f32],
    options: RemoteHybridOptions,
) -> Result<SearchResponse> {
    let limit_u32 = options.limit.unwrap_or(DEFAULT_LIMIT);
    let limit = limit_u32 as usize;
    let candidate_limit = options
        .candidate_limit
        .map_or_else(|| limit_u32.saturating_mul(4).max(40), |n| n.max(limit_u32.max(1)));
    let strategy = options.fusion.unwrap_or(FusionStrategy::Rrf);
    let default_weight = match strategy {
        FusionStrategy::Rrf => 1.0,
        FusionStrategy::Linear => 0.5,
    };
    let config = FusionConfig {
        strategy,
        rrf_k: options.rrf_k.unwrap_or(DEFAULT_RRF_K),
        lexical_weight: options.lexical_weight.unwrap_or(default_weight),
        vector_weight: options.vector_weight.unwrap_or(default_weight),
    };
    config.validate()?;

    let lexical = if query.trim().is_empty() {
        SearchResponse::default()
    } else {
        meilisearch.search(
            query,
            MeilisearchSearchOptions {
                limit: Some(candidate_limit),
                offset: Some(0),
                filter: options.meilisearch_filter,
                facets: options.facets,
                attributes_to_highlight: Some(vec!["title".to_owned(), "body".to_owned()]),
                ..MeilisearchSearchOptions::default()
            },
        )?
    };

    let dense = if vector.is_empty() {
        SearchResponse::default()
    } else {
        qdrant.search(
            vector,
            QdrantSearchOptions {
                top_k: Some(candidate_limit),
                filter_json: options.qdrant_filter_json,
                score_threshold: options.score_threshold,
                with_payload: Some(true),
            },
        )?
    };

    let mut response = hybrid_fuse_responses(&lexical, &dense, config, limit)?;
    if vector.is_empty() && !query.trim().is_empty() {
        response.total_hits = lexical.total_hits.max(response.total_hits);
    } else if query.trim().is_empty() && !vector.is_empty() {
        response.total_hits = dense.total_hits.max(response.total_hits);
    }
    Ok(response)
}

fn parse_meili_task(body: &Map<String, Value>) -> Result<RemoteTaskInfo> {
    let task_uid = body
        .get("taskUid")
        .or_else(|| body.get("uid"))
        .and_then(Value::as_u64);
    let status = body.get("status").and_then(Value::as_str);
    if task_uid.is_none() && status.is_none() {
        return Err(SearchError::Remote(
            "meilisearch mutation response missing task acknowledgement fields".to_owned(),
        ));
    }
    Ok(RemoteTaskInfo {
        accepted: true,
        task_uid,
        status: status.unwrap_or("enqueued").to_owned(),
    })
}

fn parse_qdrant_task(body: &Map<String, Value>) -> Result<RemoteTaskInfo> {
    let result_obj = body.get("result").and_then(Value::as_object);
    let task_uid = result_obj
        .and_then(|r| r.get("operation_id"))
        .and_then(Value::as_u64);
    let status = result_obj
        .and_then(|r| r.get("status"))
        .and_then(Value::as_str)
        .or_else(|| body.get("status").and_then(Value::as_str));
    if result_obj.is_none() && status != Some("ok") {
        return Err(SearchError::Remote(
            "qdrant mutation response missing result acknowledgement".to_owned(),
        ));
    }
    Ok(RemoteTaskInfo {
        accepted: true,
        task_uid,
        status: status.unwrap_or("ok").to_owned(),
    })
}

fn json_id_string(val: &Value) -> Option<String> {
    let id = val.get("id")?;
    match id {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn decode_stored_document_from_json(id: &str, val: &Value) -> StoredDocument {
    let title = val
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let body = val
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let tags = val
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_owned).collect())
        .unwrap_or_default();
    let category = val.get("category").and_then(Value::as_str).map(str::to_owned);
    let timestamp = val.get("timestamp").and_then(Value::as_i64);
    let metadata_json = val
        .get("metadata_json")
        .or_else(|| val.get("metadataJson"))
        .and_then(|m| match m {
            Value::String(s) => Some(s.clone()),
            other if !other.is_null() => Some(other.to_string()),
            _ => None,
        });
    StoredDocument {
        id: id.to_owned(),
        title,
        body,
        tags,
        category,
        timestamp,
        metadata_json,
        has_vector: false,
        vector_dimension: None,
    }
}

/// Resolves Meilisearch per-field word crop budget from `attributesToCrop` (supporting both
/// `"body"` and `"body:5"` overrides, with specific field entries taking precedence over `"*"`).
fn resolve_field_crop_words(crop_attrs: &[String], field: &str, default_words: usize) -> Option<usize> {
    let mut wildcard: Option<usize> = None;
    for entry in crop_attrs {
        let (name, override_len) = match entry.split_once(':') {
            Some((n, raw_len)) => (n, raw_len.parse::<usize>().ok()),
            None => (entry.as_str(), None),
        };
        let budget = override_len.unwrap_or(default_words);
        if name == field {
            return Some(budget);
        }
        if name == "*" {
            wildcard = Some(budget);
        }
    }
    wildcard
}

/// Crops `raw_text` to at most `max_words` whitespace-delimited words centered on the first
/// highlight range while preserving exact UTF-8 byte highlight spans and HTML escaping.
fn crop_snippet_by_words(raw_text: &str, raw_ranges: &[Range<usize>], max_words: usize) -> SnippetInfo {
    let merged = coalesce_adjacent_ranges(raw_ranges);
    if max_words == 0 {
        return SnippetInfo {
            html: String::new(),
            fragment: String::new(),
            highlights: Vec::new(),
        };
    }

    // Collect (start_byte, end_byte) spans for every non-whitespace word.
    let mut words: Vec<Range<usize>> = Vec::new();
    let mut in_word = false;
    let mut word_start = 0usize;
    for (idx, ch) in raw_text.char_indices() {
        if ch.is_whitespace() {
            if in_word {
                words.push(word_start..idx);
                in_word = false;
            }
        } else if !in_word {
            word_start = idx;
            in_word = true;
        }
    }
    if in_word {
        words.push(word_start..raw_text.len());
    }

    if words.len() <= max_words {
        return window_snippet(raw_text, &merged, raw_text.chars().count());
    }

    let anchor_word = merged
        .first()
        .and_then(|first| words.iter().position(|w| w.end > first.start))
        .unwrap_or(0);
    let half = max_words / 2;
    let start_w = anchor_word.saturating_sub(half);
    let end_w = (start_w + max_words).min(words.len());
    let start_w = end_w.saturating_sub(max_words);
    let win_start = words[start_w].start;
    let win_end = words[end_w - 1].end;

    let fragment = raw_text[win_start..win_end].to_owned();
    let shifted: Vec<Range<usize>> = merged
        .into_iter()
        .filter_map(|r| {
            let s = r.start.max(win_start);
            let e = r.end.min(win_end);
            if s < e && fragment.is_char_boundary(s - win_start) && fragment.is_char_boundary(e - win_start) {
                Some((s - win_start)..(e - win_start))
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

fn build_crop_only_snippet(
    document: &StoredDocument,
    body_crop_words: Option<usize>,
    title_crop_words: Option<usize>,
) -> Option<SnippetInfo> {
    if let Some(max_words) = body_crop_words
        && !document.body.is_empty()
    {
        return Some(crop_snippet_by_words(&document.body, &[], max_words));
    }
    if let Some(max_words) = title_crop_words
        && !document.title.is_empty()
    {
        return Some(crop_snippet_by_words(&document.title, &[], max_words));
    }
    None
}

fn parse_matches_position_snippet(
    hit: &Value,
    document: &StoredDocument,
    allow_body: bool,
    allow_title: bool,
    body_crop_words: Option<usize>,
    title_crop_words: Option<usize>,
) -> Option<SnippetInfo> {
    let matches_pos = hit.get("_matchesPosition")?.as_object()?;
    let candidates: [(&str, bool, &str, Option<usize>); 2] = [
        ("body", allow_body, &document.body, body_crop_words),
        ("title", allow_title, &document.title, title_crop_words),
    ];
    for (field_name, allowed, raw_text, field_crop_words) in candidates {
        if !allowed || raw_text.is_empty() {
            continue;
        }
        let Some(entries) = matches_pos.get(field_name).and_then(Value::as_array) else {
            continue;
        };
        let mut ranges: Vec<Range<usize>> = Vec::with_capacity(entries.len());
        for entry in entries {
            let Some(start) = entry
                .get("start")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(len) = entry
                .get("length")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if start < end
                && end <= raw_text.len()
                && raw_text.is_char_boundary(start)
                && raw_text.is_char_boundary(end)
            {
                ranges.push(start..end);
            }
        }
        if !ranges.is_empty() {
            return Some(match field_crop_words {
                Some(max_words) => crop_snippet_by_words(raw_text, &ranges, max_words),
                None => window_snippet(raw_text, &ranges, raw_text.chars().count()),
            });
        }
    }
    None
}
