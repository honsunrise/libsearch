//! Error types and stable error codes for `libsearch`.

#![forbid(unsafe_code)]

use std::fmt;

#[cfg(feature = "nsh")]
use nsh_core::element::{JsError, codes};

/// Convenient result alias for `libsearch` operations.
pub type Result<T> = std::result::Result<T, SearchError>;

/// Error returned by `libsearch` and `nsh-search` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchError {
    /// Caller passed an invalid argument or unsupported option combination.
    InvalidArgument(String),
    /// Requested index path or document does not exist.
    NotFound(String),
    /// Underlying filesystem I/O error.
    Io(String),
    /// Underlying full-text engine (Tantivy, SQLite FTS5, or in-memory BM25) failure.
    Engine(String),
    /// Remote HTTP search or vector engine failure.
    Remote(String),
    /// Query syntax could not be parsed.
    QuerySyntax(String),
    /// Dense vector dimension does not match the index vector dimension.
    DimensionMismatch {
        /// Expected vector dimension.
        expected: usize,
        /// Supplied vector dimension.
        actual: usize,
    },
    /// Persistent vector file or index metadata failed integrity validation.
    CorruptIndex(String),
    /// Mutation was attempted on an index opened in read-only mode.
    ReadOnly(String),
    /// Operation was attempted after the index handle was closed.
    Closed,
    /// Host or NSH capability sandbox refused access.
    AccessDenied {
        /// Human-readable refusal reason.
        message: String,
        /// Capability category (`"fs.read"`, `"fs.write"`, `"network"`, or `"application"`).
        capability: String,
        /// Denied path, URL, or operation target.
        target: String,
    },
    /// Feature, engine backend, or storage mode is unavailable.
    Unsupported(String),
}

impl SearchError {
    /// Returns a stable, machine-readable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "EINVAL",
            Self::NotFound(_) => "ENOENT",
            Self::Io(_) => "EIO",
            Self::Engine(_) => "ERR_SEARCH_ENGINE",
            Self::Remote(_) => "ERR_REMOTE",
            Self::QuerySyntax(_) => "ERR_QUERY_SYNTAX",
            Self::DimensionMismatch { .. } => "ERR_DIMENSION_MISMATCH",
            Self::CorruptIndex(_) => "ERR_INDEX_CORRUPT",
            Self::ReadOnly(_) => "ERR_READ_ONLY",
            Self::Closed => "ERR_CLOSED",
            Self::AccessDenied { .. } => "ERR_ACCESS_DENIED",
            Self::Unsupported(_) => "ERR_UNSUPPORTED",
        }
    }
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg)
            | Self::NotFound(msg)
            | Self::Io(msg)
            | Self::Engine(msg)
            | Self::Remote(msg)
            | Self::QuerySyntax(msg)
            | Self::CorruptIndex(msg)
            | Self::ReadOnly(msg)
            | Self::Unsupported(msg) => f.write_str(msg),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "vector dimension mismatch: expected {expected}, got {actual}")
            },
            Self::Closed => f.write_str("search index is closed"),
            Self::AccessDenied { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<std::io::Error> for SearchError {
    fn from(err: std::io::Error) -> Self {
        match err.kind() {
            std::io::ErrorKind::NotFound => Self::NotFound(err.to_string()),
            _ => Self::Io(err.to_string()),
        }
    }
}

#[cfg(feature = "tantivy")]
impl From<tantivy::TantivyError> for SearchError {
    fn from(err: tantivy::TantivyError) -> Self {
        Self::Engine(err.to_string())
    }
}

#[cfg(feature = "tantivy")]
impl From<tantivy::query::QueryParserError> for SearchError {
    fn from(err: tantivy::query::QueryParserError) -> Self {
        Self::QuerySyntax(err.to_string())
    }
}

#[cfg(feature = "sqlite-fts5")]
impl From<rusqlite::Error> for SearchError {
    fn from(err: rusqlite::Error) -> Self {
        Self::Engine(err.to_string())
    }
}

#[cfg(feature = "nsh")]
impl From<SearchError> for JsError {
    fn from(error: SearchError) -> Self {
        let code = error.code();
        match error {
            SearchError::AccessDenied {
                message,
                capability,
                target,
            } => JsError::access_denied(message, &capability, target),
            SearchError::InvalidArgument(msg) | SearchError::QuerySyntax(msg) => {
                JsError::Type(msg).with_code(code)
            },
            SearchError::DimensionMismatch { .. } => JsError::Type(error.to_string()).with_code(code),
            SearchError::Unsupported(msg) => JsError::Error(msg).with_code(codes::UNAVAILABLE),
            other => JsError::Error(other.to_string()).with_code(code),
        }
    }
}
