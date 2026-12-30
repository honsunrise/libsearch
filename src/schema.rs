//! Schema definition (for Tantivy) and engine-independent hierarchical facet normalization helpers.

#![forbid(unsafe_code)]

#[cfg(feature = "tantivy")]
use tantivy::schema::{
    FAST, Facet, FacetOptions, Field, INDEXED, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing,
    TextOptions,
};

use crate::error::{Result, SearchError};
#[cfg(feature = "tantivy")]
use crate::tokenizer::MULTILINGUAL_TOKENIZER_NAME;

/// Strongly typed field handles for the `libsearch` Tantivy schema.
#[cfg(feature = "tantivy")]
#[derive(Debug, Clone, Copy)]
pub struct SearchFields {
    /// Exact external document ID (`STRING | STORED | FAST`).
    pub id: Field,
    /// Multilingual indexed and stored document title.
    pub title: Field,
    /// Multilingual indexed and stored document body.
    pub body: Field,
    /// Exact multi-valued tags (`STRING | STORED | FAST`).
    pub tags: Field,
    /// Hierarchical category facet (`FacetOptions::default().set_stored()`).
    pub category: Field,
    /// Fast indexed `i64` timestamp (`INDEXED | STORED | FAST`).
    pub timestamp: Field,
    /// Stored raw JSON metadata string (`STORED`).
    pub metadata_json: Field,
}

/// Builds the canonical Tantivy schema and returns both the schema and its field handles.
#[cfg(feature = "tantivy")]
pub fn build_schema() -> (Schema, SearchFields) {
    let mut builder = Schema::builder();

    let multilingual_indexing = TextFieldIndexing::default()
        .set_tokenizer(MULTILINGUAL_TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let multilingual_text = TextOptions::default()
        .set_indexing_options(multilingual_indexing)
        .set_stored();

    let id = builder.add_text_field("id", STRING | STORED | FAST);
    let title = builder.add_text_field("title", multilingual_text.clone());
    let body = builder.add_text_field("body", multilingual_text);
    let tags = builder.add_text_field("tags", STRING | STORED | FAST);
    let category = builder.add_facet_field("category", FacetOptions::default().set_stored());
    let timestamp = builder.add_i64_field("timestamp", INDEXED | STORED | FAST);
    let metadata_json = builder.add_text_field("metadata_json", STORED);

    let schema = builder.build();
    let fields = SearchFields {
        id,
        title,
        body,
        tags,
        category,
        timestamp,
        metadata_json,
    };
    (schema, fields)
}

/// Extracts [`SearchFields`] from an existing opened Tantivy [`Schema`], validating all required fields.
#[cfg(feature = "tantivy")]
pub fn resolve_fields(schema: &Schema) -> Result<SearchFields> {
    let get = |name: &str| {
        schema
            .get_field(name)
            .map_err(|_| SearchError::CorruptIndex(format!("missing required schema field `{name}`")))
    };
    Ok(SearchFields {
        id: get("id")?,
        title: get("title")?,
        body: get("body")?,
        tags: get("tags")?,
        category: get("category")?,
        timestamp: get("timestamp")?,
        metadata_json: get("metadata_json")?,
    })
}

const MAX_FACET_BYTES: usize = 65_530;

/// Normalizes a user-supplied category string into a valid hierarchical facet path.
///
/// Accepts both `"docs/rust"` and `"/docs/rust"`, strips redundant slashes, and validates
/// path segments across all engines.
pub fn normalize_facet_path(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        return Err(SearchError::InvalidArgument(format!(
            "invalid category facet `{raw}`: contains NUL byte"
        )));
    }
    if raw.contains('\\') {
        return Err(SearchError::InvalidArgument(format!(
            "invalid category facet `{raw}`: backslashes are not allowed"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return Ok("/".to_owned());
    }
    let segments: Vec<&str> = trimmed
        .split('/')
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .collect();
    if segments.is_empty() {
        return Ok("/".to_owned());
    }
    let normalized = format!("/{}", segments.join("/"));
    if normalized.len() > MAX_FACET_BYTES {
        return Err(SearchError::InvalidArgument(format!(
            "category facet exceeds maximum length of {MAX_FACET_BYTES} bytes"
        )));
    }
    #[cfg(feature = "tantivy")]
    {
        Facet::from_text(&normalized)
            .map_err(|err| SearchError::InvalidArgument(format!("invalid category facet `{raw}`: {err}")))?;
    }
    Ok(normalized)
}

/// Returns `true` when `doc_category` matches `prefix` on whole hierarchical facet segments.
pub fn facet_matches_prefix(doc_category: Option<&str>, normalized_prefix: &str) -> bool {
    if normalized_prefix == "/" {
        return doc_category.is_some();
    }
    let Some(cat) = doc_category else {
        return false;
    };
    cat.strip_prefix(normalized_prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}
