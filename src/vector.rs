//! Pure-Rust persistent dense vector store with HNSW approximate nearest-neighbor
//! search, exact flat scan, predicate-aware filtering, and atomic binary persistence.

#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::engine::common::{
    create_unique_temp_file, doc_matches_filter, reject_symlink, sync_parent_dir, validate_filter,
};
use crate::error::{Result, SearchError};
use crate::types::{SearchFilter, VectorMetric, VectorSearchMode};

const FILE_MAGIC: &[u8; 4] = b"LBSV";
const FILE_VERSION_V1: u32 = 1;
const FILE_VERSION: u32 = 2;
const EXACT_AUTO_THRESHOLD: usize = 256;

/// Configuration parameters for [`VectorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorConfig {
    /// Fixed dimension if pre-configured; `None` infers from the first inserted vector.
    pub dimension: Option<usize>,
    /// Similarity metric (`Cosine`, `Dot`, or `L2`).
    pub metric: VectorMetric,
    /// Whether vectors are L2-normalized on insert and query.
    pub normalize: bool,
    /// Max neighbors per node in HNSW layers `>= 1` (layer 0 uses `2 * m`).
    pub hnsw_m: usize,
    /// Dynamic candidate list size during HNSW construction.
    pub ef_construction: usize,
    /// Default dynamic candidate list size during HNSW search.
    pub ef_search: usize,
}

impl VectorConfig {
    /// Validates HNSW and vector parameters.
    pub fn validate(&self) -> Result<()> {
        if let Some(dim) = self.dimension {
            if dim == 0 {
                return Err(SearchError::InvalidArgument(
                    "vector_dimension must be greater than 0".to_owned(),
                ));
            }
            if u32::try_from(dim).is_err() {
                return Err(SearchError::InvalidArgument("vector_dimension exceeds u32::MAX".to_owned()));
            }
        }
        if self.hnsw_m < 2 || self.hnsw_m > 128 {
            return Err(SearchError::InvalidArgument("hnsw_m must be between 2 and 128".to_owned()));
        }
        if self.ef_construction < self.hnsw_m || u32::try_from(self.ef_construction).is_err() {
            return Err(SearchError::InvalidArgument(
                "hnsw_ef_construction must be between hnsw_m and u32::MAX".to_owned(),
            ));
        }
        if self.ef_search == 0 || u32::try_from(self.ef_search).is_err() {
            return Err(SearchError::InvalidArgument(
                "hnsw_ef_search must be between 1 and u32::MAX".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Lightweight filterable metadata stored alongside each dense vector.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VectorMetadata {
    /// Document tags.
    pub tags: Vec<String>,
    /// Normalized hierarchical facet path, if present.
    pub category: Option<String>,
    /// Indexed `i64` timestamp, if present.
    pub timestamp: Option<i64>,
}

impl VectorMetadata {
    /// Returns `true` when this entry satisfies all predicates in `filter`.
    pub fn matches_filter(&self, filter: &SearchFilter, normalized_category_prefix: Option<&str>) -> bool {
        doc_matches_filter(
            &self.tags,
            self.category.as_deref(),
            self.timestamp,
            filter,
            normalized_category_prefix,
        )
    }
}

#[derive(Debug, Clone)]
struct VectorNode {
    doc_id: String,
    vector: Vec<f32>,
    meta: VectorMetadata,
    /// Neighbor adjacency lists per layer (`0..=level`).
    neighbors: Vec<Vec<usize>>,
    alive: bool,
}

/// Pure-Rust dense vector store combining exact flat scan and multi-layer HNSW graph search.
#[derive(Debug, Clone)]
pub struct VectorStore {
    config: VectorConfig,
    active_dimension: Option<usize>,
    generation: u64,
    nodes: Vec<VectorNode>,
    id_to_node: HashMap<String, usize>,
    entry_point: Option<usize>,
    max_level: usize,
    live_count: usize,
    rng_state: u64,
}

impl VectorStore {
    /// Creates a new empty [`VectorStore`] with validated parameters.
    pub fn new(config: VectorConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            active_dimension: config.dimension,
            generation: 0,
            config,
            nodes: Vec::new(),
            id_to_node: HashMap::new(),
            entry_point: None,
            max_level: 0,
            live_count: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        })
    }

    /// Returns the number of live vectors currently stored.
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// Returns `true` when no live vectors are stored.
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Returns the active (configured or inferred) embedding dimension.
    pub fn dimension(&self) -> Option<usize> {
        self.active_dimension
    }

    /// Returns the explicitly configured fixed dimension, or `None` if inferred dynamically.
    pub(crate) fn configured_dimension(&self) -> Option<usize> {
        self.config.dimension
    }

    /// Returns the persisted commit generation recorded in this vector store.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Updates the commit generation associated with this vector store snapshot.
    pub(crate) fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    /// Returns the configured vector similarity metric.
    pub fn metric(&self) -> VectorMetric {
        self.config.metric
    }

    /// Returns the number of HNSW graph layers currently allocated.
    pub fn layer_count(&self) -> usize {
        if self.entry_point.is_some() {
            self.max_level + 1
        } else {
            0
        }
    }

    /// Returns `true` if `doc_id` currently has a live vector.
    pub fn contains(&self, doc_id: &str) -> bool {
        self.id_to_node.contains_key(doc_id)
    }

    /// Returns the stored dimension for `doc_id`, if present.
    pub fn doc_vector_dimension(&self, doc_id: &str) -> Option<usize> {
        self.id_to_node
            .get(doc_id)
            .map(|&idx| self.nodes[idx].vector.len())
    }

    /// Clears all vectors while preserving the configured metric and explicit dimension.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.id_to_node.clear();
        self.entry_point = None;
        self.max_level = 0;
        self.live_count = 0;
        self.active_dimension = self.config.dimension;
        self.rng_state = 0x9E37_79B9_7F4A_7C15;
    }

    /// Validates a vector against the store's dimension and finite-number invariants.
    pub fn validate_vector(&self, vec: &[f32]) -> Result<()> {
        if vec.is_empty() {
            return Err(SearchError::InvalidArgument("vector cannot be empty".to_owned()));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(SearchError::InvalidArgument(
                "vector contains NaN or infinite values".to_owned(),
            ));
        }
        if let Some(expected) = self.active_dimension
            && vec.len() != expected
        {
            return Err(SearchError::DimensionMismatch {
                expected,
                actual: vec.len(),
            });
        }
        Ok(())
    }

    /// Inserts or replaces a document's vector and filter metadata in the HNSW graph.
    pub fn upsert(&mut self, doc_id: String, raw_vector: Vec<f32>, meta: VectorMetadata) -> Result<()> {
        self.validate_vector(&raw_vector)?;
        if self.active_dimension.is_none() {
            self.active_dimension = Some(raw_vector.len());
        }
        let vector = prepare_vector(raw_vector, self.config.normalize);

        if let Some(old_idx) = self.id_to_node.remove(&doc_id) {
            self.mark_deleted(old_idx);
        }

        let level = self.sample_level();
        let node_idx = self.nodes.len();
        self.nodes.push(VectorNode {
            doc_id: doc_id.clone(),
            vector,
            meta,
            neighbors: vec![Vec::new(); level + 1],
            alive: true,
        });
        self.id_to_node.insert(doc_id, node_idx);
        self.live_count += 1;

        self.insert_into_hnsw(node_idx, level);
        self.maybe_compact();
        Ok(())
    }

    /// Removes the vector for `doc_id`, if present.
    pub fn delete(&mut self, doc_id: &str) -> bool {
        let Some(idx) = self.id_to_node.remove(doc_id) else {
            return false;
        };
        self.mark_deleted(idx);
        self.maybe_compact();
        true
    }

    /// Updates filter metadata for an existing vector without re-inserting its coordinates.
    pub fn update_metadata(&mut self, doc_id: &str, meta: VectorMetadata) {
        if let Some(&idx) = self.id_to_node.get(doc_id) {
            self.nodes[idx].meta = meta;
        }
    }

    /// Searches for the top `limit` nearest neighbors matching the optional `filter`.
    ///
    /// Returns `(doc_id, similarity_score)` pairs sorted descending by score.
    pub fn search(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
        mode: VectorSearchMode,
        ef_search_override: Option<usize>,
    ) -> Result<Vec<(String, f64)>> {
        self.validate_vector(query)?;
        let normalized_prefix = match filter {
            Some(f) => validate_filter(f)?,
            None => None,
        };
        if limit == 0 || self.live_count == 0 {
            return Ok(Vec::new());
        }
        let prepared = prepare_vector(query.to_vec(), self.config.normalize);

        let use_exact = match mode {
            VectorSearchMode::Exact => true,
            VectorSearchMode::Hnsw => false,
            VectorSearchMode::Auto => self.live_count <= EXACT_AUTO_THRESHOLD,
        };

        if use_exact {
            return Ok(self.search_exact(&prepared, limit, filter, normalized_prefix.as_deref()));
        }

        let max_nodes = self.nodes.len().max(1);
        let ef = ef_search_override
            .unwrap_or(self.config.ef_search)
            .max(limit)
            .min(max_nodes);
        let hnsw_hits = self.search_hnsw(&prepared, limit, ef, filter, normalized_prefix.as_deref());

        // When a selective filter or deleted tombstone nodes prevent HNSW from gathering
        // enough live matching candidates, fall back to exact scan to preserve recall.
        if hnsw_hits.len() < limit.min(self.live_count) {
            return Ok(self.search_exact(&prepared, limit, filter, normalized_prefix.as_deref()));
        }
        Ok(hnsw_hits)
    }

    /// Counts all live vectors satisfying `filter` (before `limit` truncation).
    pub fn count_matching(&self, filter: Option<&SearchFilter>) -> Result<usize> {
        let Some(filter) = filter else {
            return Ok(self.live_count);
        };
        let normalized_prefix = validate_filter(filter)?;
        let count = self
            .nodes
            .iter()
            .filter(|n| {
                n.alive
                    && doc_matches_filter(
                        &n.meta.tags,
                        n.meta.category.as_deref(),
                        n.meta.timestamp,
                        filter,
                        normalized_prefix.as_deref(),
                    )
            })
            .count();
        Ok(count)
    }

    /// Persists all live vectors atomically to `path` (exclusive unique temp file -> `sync_all` -> `rename`).
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        reject_symlink(path)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let (tmp_path, file) = create_unique_temp_file(parent, "vectors")?;
        if let Err(err) = self.write_to_file(file) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(SearchError::from(err));
        }
        sync_parent_dir(path)?;
        Ok(())
    }

    fn write_to_file(&self, file: File) -> Result<()> {
        let active_dim = u32::try_from(self.active_dimension.unwrap_or(0)).map_err(|_| {
            SearchError::InvalidArgument("active vector dimension exceeds u32::MAX".to_owned())
        })?;
        let config_dim = u32::try_from(self.config.dimension.unwrap_or(0)).map_err(|_| {
            SearchError::InvalidArgument("configured vector dimension exceeds u32::MAX".to_owned())
        })?;
        let hnsw_m = u32::try_from(self.config.hnsw_m)
            .map_err(|_| SearchError::InvalidArgument("hnsw_m exceeds u32::MAX".to_owned()))?;
        let ef_construction = u32::try_from(self.config.ef_construction)
            .map_err(|_| SearchError::InvalidArgument("ef_construction exceeds u32::MAX".to_owned()))?;
        let ef_search = u32::try_from(self.config.ef_search)
            .map_err(|_| SearchError::InvalidArgument("ef_search exceeds u32::MAX".to_owned()))?;

        let mut payload = Vec::new();
        payload.extend_from_slice(&self.config.metric.to_tag().to_le_bytes());
        payload.push(u8::from(self.config.normalize));
        payload.extend_from_slice(&active_dim.to_le_bytes());
        payload.extend_from_slice(&config_dim.to_le_bytes());
        payload.extend_from_slice(&self.generation.to_le_bytes());
        payload.extend_from_slice(&hnsw_m.to_le_bytes());
        payload.extend_from_slice(&ef_construction.to_le_bytes());
        payload.extend_from_slice(&ef_search.to_le_bytes());

        let mut live_nodes: Vec<&VectorNode> = self.nodes.iter().filter(|n| n.alive).collect();
        live_nodes.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        payload.extend_from_slice(&(live_nodes.len() as u64).to_le_bytes());

        for node in live_nodes {
            write_str(&mut payload, &node.doc_id)?;
            let vec_len = u32::try_from(node.vector.len())
                .map_err(|_| SearchError::InvalidArgument("vector length exceeds u32::MAX".to_owned()))?;
            payload.extend_from_slice(&vec_len.to_le_bytes());
            for &val in &node.vector {
                payload.extend_from_slice(&val.to_le_bytes());
            }
            let tag_len = u32::try_from(node.meta.tags.len())
                .map_err(|_| SearchError::InvalidArgument("tag count exceeds u32::MAX".to_owned()))?;
            payload.extend_from_slice(&tag_len.to_le_bytes());
            for tag in &node.meta.tags {
                write_str(&mut payload, tag)?;
            }
            match &node.meta.category {
                Some(cat) => {
                    payload.push(1);
                    write_str(&mut payload, cat)?;
                },
                None => payload.push(0),
            }
            match node.meta.timestamp {
                Some(ts) => {
                    payload.push(1);
                    payload.extend_from_slice(&ts.to_le_bytes());
                },
                None => payload.push(0),
            }
        }

        let checksum = crc32_ieee(&payload);
        let mut writer = BufWriter::new(file);
        writer.write_all(FILE_MAGIC)?;
        writer.write_all(&FILE_VERSION.to_le_bytes())?;
        writer.write_all(&checksum.to_le_bytes())?;
        writer.write_all(&payload)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    }

    /// Loads a persisted [`VectorStore`] from `path`, verifying magic, version, and CRC32 checksum.
    pub fn load(path: &Path, fallback_config: VectorConfig) -> Result<Self> {
        reject_symlink(path)?;
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut header = [0u8; 12];
        reader
            .read_exact(&mut header)
            .map_err(|err| SearchError::CorruptIndex(format!("truncated vector header: {err}")))?;

        if &header[0..4] != FILE_MAGIC {
            return Err(SearchError::CorruptIndex("invalid vector store magic header".to_owned()));
        }
        let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        if version != FILE_VERSION_V1 && version != FILE_VERSION {
            return Err(SearchError::CorruptIndex(format!(
                "unsupported vector store format version {version}"
            )));
        }
        let expected_crc = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);

        let mut payload = Vec::new();
        reader.read_to_end(&mut payload)?;
        let actual_crc = crc32_ieee(&payload);
        if actual_crc != expected_crc {
            return Err(SearchError::CorruptIndex(format!(
                "vector store CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )));
        }

        let mut cursor = SliceCursor::new(&payload);
        let metric_tag = cursor.read_u32()?;
        let metric = VectorMetric::from_tag(metric_tag)
            .ok_or_else(|| SearchError::CorruptIndex(format!("invalid vector metric tag {metric_tag}")))?;
        let normalize = cursor.read_u8()? != 0;
        let stored_active_dim = cursor.read_u32()? as usize;
        let (stored_config_dim, generation) = if version == FILE_VERSION {
            let cfg_dim = cursor.read_u32()? as usize;
            let file_gen = cursor.read_u64()?;
            (cfg_dim, file_gen)
        } else {
            (0usize, 0u64)
        };
        let hnsw_m = cursor.read_u32()? as usize;
        let ef_construction = cursor.read_u32()? as usize;
        let ef_search = cursor.read_u32()? as usize;
        let count_u64 = cursor.read_u64()?;
        let count = usize::try_from(count_u64)
            .map_err(|_| SearchError::CorruptIndex("vector count exceeds addressable range".to_owned()))?;

        if !(2..=128).contains(&hnsw_m) {
            return Err(SearchError::CorruptIndex(format!("invalid hnsw_m {hnsw_m} in vector store")));
        }
        if let Some(req_dim) = fallback_config.dimension {
            if stored_config_dim > 0 && stored_config_dim != req_dim {
                return Err(SearchError::DimensionMismatch {
                    expected: stored_config_dim,
                    actual: req_dim,
                });
            }
            if stored_active_dim > 0 && stored_active_dim != req_dim {
                return Err(SearchError::DimensionMismatch {
                    expected: stored_active_dim,
                    actual: req_dim,
                });
            }
        }
        let config_dimension = if stored_config_dim > 0 {
            Some(stored_config_dim)
        } else {
            fallback_config.dimension
        };
        let config = VectorConfig {
            dimension: config_dimension,
            metric,
            normalize,
            hnsw_m,
            ef_construction: ef_construction.max(hnsw_m),
            ef_search: ef_search.max(1),
        };
        let mut store = Self::new(config)?;
        store.generation = generation;
        if stored_active_dim > 0 {
            if let Some(cfg_dim) = config_dimension
                && cfg_dim != stored_active_dim
            {
                return Err(SearchError::CorruptIndex(format!(
                    "stored active dimension {stored_active_dim} conflicts with configured dimension {cfg_dim}"
                )));
            }
            store.active_dimension = Some(stored_active_dim);
        }

        for _ in 0..count {
            let doc_id = cursor.read_str()?;
            if store.id_to_node.contains_key(&doc_id) {
                return Err(SearchError::CorruptIndex(format!(
                    "duplicate document id `{doc_id}` in vector store"
                )));
            }
            let vec_len = cursor.read_u32()? as usize;
            if vec_len > cursor.remaining() / 4 {
                return Err(SearchError::CorruptIndex(
                    "vector length exceeds remaining payload bytes".to_owned(),
                ));
            }
            let mut vector = Vec::with_capacity(vec_len);
            for _ in 0..vec_len {
                vector.push(cursor.read_f32()?);
            }
            let tag_count = cursor.read_u32()? as usize;
            if tag_count > cursor.remaining() / 4 {
                return Err(SearchError::CorruptIndex(
                    "tag count exceeds remaining payload bytes".to_owned(),
                ));
            }
            let mut tags = Vec::with_capacity(tag_count);
            for _ in 0..tag_count {
                tags.push(cursor.read_str()?);
            }
            let category = if cursor.read_u8()? != 0 {
                Some(cursor.read_str()?)
            } else {
                None
            };
            let timestamp = if cursor.read_u8()? != 0 {
                Some(cursor.read_i64()?)
            } else {
                None
            };
            let meta = VectorMetadata {
                tags,
                category,
                timestamp,
            };
            // Persisted vectors are already normalized when `normalize` is enabled; avoid
            // double rounding drift while still rebuilding the HNSW links cleanly.
            store.insert_pre_normalized(doc_id, vector, meta)?;
        }

        if cursor.remaining() != 0 {
            return Err(SearchError::CorruptIndex(
                "unexpected trailing bytes in vector store payload".to_owned(),
            ));
        }

        Ok(store)
    }

    fn insert_pre_normalized(
        &mut self,
        doc_id: String,
        vector: Vec<f32>,
        meta: VectorMetadata,
    ) -> Result<()> {
        self.validate_vector(&vector)?;
        if self.active_dimension.is_none() {
            self.active_dimension = Some(vector.len());
        }
        let level = self.sample_level();
        let node_idx = self.nodes.len();
        self.nodes.push(VectorNode {
            doc_id: doc_id.clone(),
            vector,
            meta,
            neighbors: vec![Vec::new(); level + 1],
            alive: true,
        });
        self.id_to_node.insert(doc_id, node_idx);
        self.live_count += 1;
        self.insert_into_hnsw(node_idx, level);
        Ok(())
    }

    fn mark_deleted(&mut self, idx: usize) {
        if !self.nodes[idx].alive {
            return;
        }
        self.nodes[idx].alive = false;
        self.live_count = self.live_count.saturating_sub(1);
        if self.entry_point == Some(idx) {
            self.reselect_entry_point();
        }
    }

    /// Rebuilds the HNSW graph over live nodes once dead tombstones reach the compaction threshold
    /// so repeated upserts/deletes cannot grow allocated memory without bound.
    fn maybe_compact(&mut self) {
        let dead = self.nodes.len().saturating_sub(self.live_count);
        if dead < 64 || dead < self.live_count {
            return;
        }
        let live_entries: Vec<(String, Vec<f32>, VectorMetadata)> = self
            .nodes
            .drain(..)
            .filter(|n| n.alive)
            .map(|n| (n.doc_id, n.vector, n.meta))
            .collect();
        self.id_to_node.clear();
        self.entry_point = None;
        self.max_level = 0;
        self.live_count = 0;
        self.rng_state = 0x9E37_79B9_7F4A_7C15;
        for (doc_id, vector, meta) in live_entries {
            let level = self.sample_level();
            let node_idx = self.nodes.len();
            self.nodes.push(VectorNode {
                doc_id: doc_id.clone(),
                vector,
                meta,
                neighbors: vec![Vec::new(); level + 1],
                alive: true,
            });
            self.id_to_node.insert(doc_id, node_idx);
            self.live_count += 1;
            self.insert_into_hnsw(node_idx, level);
        }
    }

    fn reselect_entry_point(&mut self) {
        let mut best: Option<(usize, usize)> = None;
        for (idx, node) in self.nodes.iter().enumerate() {
            if !node.alive {
                continue;
            }
            let level = node.neighbors.len().saturating_sub(1);
            if best.is_none_or(|(_, best_lvl)| level > best_lvl) {
                best = Some((idx, level));
            }
        }
        match best {
            Some((idx, lvl)) => {
                self.entry_point = Some(idx);
                self.max_level = lvl;
            },
            None => {
                self.entry_point = None;
                self.max_level = 0;
            },
        }
    }

    fn sample_level(&mut self) -> usize {
        // Deterministic SplitMix64 uniform float in (0, 1] -> exponential HNSW layer distribution.
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let ml = 1.0 / (self.config.hnsw_m as f64).ln();
        ((-u.ln()) * ml).floor().min(16.0) as usize
    }

    fn insert_into_hnsw(&mut self, node_idx: usize, level: usize) {
        let Some(mut curr) = self.entry_point else {
            self.entry_point = Some(node_idx);
            self.max_level = level;
            return;
        };

        let query = self.nodes[node_idx].vector.clone();
        let top_level = self.max_level;
        let mut curr_dist = self.distance(&query, &self.nodes[curr].vector);

        for layer in ((level + 1)..=top_level).rev() {
            (curr, curr_dist) = self.greedy_search_layer(&query, curr, curr_dist, layer);
        }

        let connect_top = level.min(top_level);
        for layer in (0..=connect_top).rev() {
            let candidates = self.search_layer(&query, curr, self.config.ef_construction, layer);
            if let Some(first) = candidates.first() {
                curr = first.node_idx;
            }
            let max_links = self.max_links_for_layer(layer);
            let selected = self.select_neighbors_heuristic(&candidates, max_links);
            self.nodes[node_idx].neighbors[layer] = selected.clone();

            for neighbor_idx in selected {
                if layer >= self.nodes[neighbor_idx].neighbors.len() {
                    continue;
                }
                if !self.nodes[neighbor_idx].neighbors[layer].contains(&node_idx) {
                    self.nodes[neighbor_idx].neighbors[layer].push(node_idx);
                }
                if self.nodes[neighbor_idx].neighbors[layer].len() > max_links {
                    let neighbor_vec = self.nodes[neighbor_idx].vector.clone();
                    let mut scored: Vec<Candidate> = self.nodes[neighbor_idx].neighbors[layer]
                        .iter()
                        .map(|&other| Candidate {
                            dist: self.distance(&neighbor_vec, &self.nodes[other].vector),
                            node_idx: other,
                        })
                        .collect();
                    scored.sort_by(|a, b| a.dist.total_cmp(&b.dist));
                    let pruned = self.select_neighbors_heuristic(&scored, max_links);
                    self.nodes[neighbor_idx].neighbors[layer] = pruned;
                }
            }
        }

        if level > self.max_level {
            self.entry_point = Some(node_idx);
            self.max_level = level;
        }
    }

    fn max_links_for_layer(&self, layer: usize) -> usize {
        if layer == 0 {
            self.config.hnsw_m * 2
        } else {
            self.config.hnsw_m
        }
    }

    fn greedy_search_layer(
        &self,
        query: &[f32],
        mut curr: usize,
        mut curr_dist: f64,
        layer: usize,
    ) -> (usize, f64) {
        loop {
            let mut improved = false;
            if let Some(links) = self.nodes[curr].neighbors.get(layer) {
                for &neighbor in links {
                    let d = self.distance(query, &self.nodes[neighbor].vector);
                    if d < curr_dist {
                        curr = neighbor;
                        curr_dist = d;
                        improved = true;
                    }
                }
            }
            if !improved {
                return (curr, curr_dist);
            }
        }
    }

    fn search_layer(&self, query: &[f32], entry: usize, ef: usize, layer: usize) -> Vec<Candidate> {
        let ef = ef.max(1).min(self.nodes.len().max(1));
        let entry_dist = self.distance(query, &self.nodes[entry].vector);
        let mut visited = HashSet::with_capacity(ef.saturating_mul(2).min(self.nodes.len()));
        visited.insert(entry);

        let mut candidates = BinaryHeap::new();
        candidates.push(MinCandidate {
            dist: entry_dist,
            node_idx: entry,
        });

        let mut results = BinaryHeap::new();
        results.push(MaxCandidate {
            dist: entry_dist,
            node_idx: entry,
        });

        while let Some(current) = candidates.pop() {
            let worst_dist = results.peek().map_or(f64::INFINITY, |c| c.dist);
            if current.dist > worst_dist && results.len() >= ef {
                break;
            }
            if let Some(links) = self.nodes[current.node_idx].neighbors.get(layer) {
                for &neighbor in links {
                    if !visited.insert(neighbor) {
                        continue;
                    }
                    let dist = self.distance(query, &self.nodes[neighbor].vector);
                    let current_worst = results.peek().map_or(f64::INFINITY, |c| c.dist);
                    if results.len() < ef || dist < current_worst {
                        candidates.push(MinCandidate {
                            dist,
                            node_idx: neighbor,
                        });
                        results.push(MaxCandidate {
                            dist,
                            node_idx: neighbor,
                        });
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<Candidate> = results
            .into_iter()
            .map(|c| Candidate {
                dist: c.dist,
                node_idx: c.node_idx,
            })
            .collect();
        out.sort_by(|a, b| a.dist.total_cmp(&b.dist));
        out
    }

    /// Diversity-preserving neighbor selection heuristic (Malkov & Yashunin 2018, Algorithm 4).
    fn select_neighbors_heuristic(&self, candidates: &[Candidate], max_links: usize) -> Vec<usize> {
        let mut selected: Vec<usize> = Vec::with_capacity(max_links);
        let mut discarded: Vec<usize> = Vec::new();

        for cand in candidates {
            if selected.len() >= max_links {
                break;
            }
            let cand_vec = &self.nodes[cand.node_idx].vector;
            let closer_to_existing = selected
                .iter()
                .any(|&sel_idx| self.distance(cand_vec, &self.nodes[sel_idx].vector) < cand.dist);
            if !closer_to_existing {
                selected.push(cand.node_idx);
            } else {
                discarded.push(cand.node_idx);
            }
        }

        for idx in discarded {
            if selected.len() >= max_links {
                break;
            }
            selected.push(idx);
        }
        selected
    }

    fn search_hnsw(
        &self,
        query: &[f32],
        limit: usize,
        ef: usize,
        filter: Option<&SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Vec<(String, f64)> {
        let Some(mut curr) = self.entry_point else {
            return Vec::new();
        };
        let mut curr_dist = self.distance(query, &self.nodes[curr].vector);
        for layer in (1..=self.max_level).rev() {
            (curr, curr_dist) = self.greedy_search_layer(query, curr, curr_dist, layer);
        }
        let expanded_ef = if filter.is_some() {
            ef.saturating_mul(4).max(limit.saturating_mul(8))
        } else {
            ef
        }
        .min(self.nodes.len().max(1));
        let candidates = self.search_layer(query, curr, expanded_ef, 0);

        let mut scored: Vec<(String, f64)> = candidates
            .into_iter()
            .filter_map(|cand| {
                let node = &self.nodes[cand.node_idx];
                if !node.alive {
                    return None;
                }
                if let Some(f) = filter
                    && !node.meta.matches_filter(f, normalized_prefix)
                {
                    return None;
                }
                Some((node.doc_id.clone(), self.similarity(query, &node.vector)))
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(limit);
        scored
    }

    fn search_exact(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&SearchFilter>,
        normalized_prefix: Option<&str>,
    ) -> Vec<(String, f64)> {
        let mut scored: Vec<(String, f64)> = self
            .nodes
            .iter()
            .filter(|node| {
                node.alive && filter.is_none_or(|f| node.meta.matches_filter(f, normalized_prefix))
            })
            .map(|node| (node.doc_id.clone(), self.similarity(query, &node.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(limit);
        scored
    }

    #[inline]
    fn similarity(&self, a: &[f32], b: &[f32]) -> f64 {
        match self.config.metric {
            VectorMetric::Cosine => {
                let raw = if self.config.normalize {
                    dot_product(a, b)
                } else {
                    cosine_similarity(a, b)
                };
                raw.clamp(-1.0, 1.0)
            },
            VectorMetric::Dot => dot_product(a, b),
            VectorMetric::L2 => 1.0 / (1.0 + squared_l2(a, b)),
        }
    }

    #[inline]
    fn distance(&self, a: &[f32], b: &[f32]) -> f64 {
        match self.config.metric {
            VectorMetric::Cosine => 1.0 - self.similarity(a, b),
            VectorMetric::Dot => -dot_product(a, b),
            VectorMetric::L2 => squared_l2(a, b),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    dist: f64,
    node_idx: usize,
}

#[derive(Debug, Clone, Copy)]
struct MinCandidate {
    dist: f64,
    node_idx: usize,
}

impl PartialEq for MinCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.node_idx == other.node_idx && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for MinCandidate {}

impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node_idx.cmp(&self.node_idx))
    }
}

#[derive(Debug, Clone, Copy)]
struct MaxCandidate {
    dist: f64,
    node_idx: usize,
}

impl PartialEq for MaxCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.node_idx == other.node_idx && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for MaxCandidate {}

impl PartialOrd for MaxCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node_idx.cmp(&other.node_idx))
    }
}

fn prepare_vector(mut v: Vec<f32>, normalize: bool) -> Vec<f32> {
    if !normalize {
        return v;
    }
    let norm = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    if norm > 0.0 {
        // Divide each component in f64 before narrowing to f32 so subnormal vectors
        // cannot overflow `(1.0 / norm) as f32` into `Inf` / `NaN`.
        for x in &mut v {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    v
}

#[inline]
fn dot_product(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

#[inline]
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

#[inline]
fn squared_l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum()
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u32::try_from(s.len())
        .map_err(|_| SearchError::InvalidArgument("string exceeds u32 length limit".to_owned()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

struct SliceCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| SearchError::CorruptIndex("vector payload offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(SearchError::CorruptIndex(
                "unexpected EOF while decoding vector store".to_owned(),
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|err| SearchError::CorruptIndex(format!("invalid UTF-8 in vector store: {err}")))
    }
}

/// Computes standard IEEE 802.3 CRC32 without external dependencies.
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_config(metric: VectorMetric) -> VectorConfig {
        VectorConfig {
            dimension: Some(4),
            metric,
            normalize: metric == VectorMetric::Cosine,
            hnsw_m: 8,
            ef_construction: 40,
            ef_search: 32,
        }
    }

    #[test]
    fn hnsw_and_exact_agree_on_nearest_neighbors_and_persist_atomically() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("vectors.bin");

        let mut store = VectorStore::new(default_config(VectorMetric::Cosine)).expect("new store");
        for i in 0..320usize {
            let angle = (i as f32) * 0.02;
            let vec = vec![angle.cos(), angle.sin(), (i as f32) / 320.0, 0.1];
            store
                .upsert(
                    format!("doc-{i:03}"),
                    vec,
                    VectorMetadata {
                        tags: vec![if i % 2 == 0 {
                            "even".to_owned()
                        } else {
                            "odd".to_owned()
                        }],
                        category: Some(if i < 160 {
                            "/docs/core".to_owned()
                        } else {
                            "/docs/extra".to_owned()
                        }),
                        timestamp: Some(1_700_000_000 + i as i64),
                    },
                )
                .expect("upsert");
        }
        store.save_atomic(&path).expect("save atomic");

        let reloaded = VectorStore::load(&path, default_config(VectorMetric::Cosine)).expect("load");
        assert_eq!(reloaded.len(), 320);
        assert_eq!(reloaded.dimension(), Some(4));

        let query = vec![1.0, 0.0, 0.0, 0.1];
        let exact = reloaded
            .search(&query, 5, None, VectorSearchMode::Exact, None)
            .expect("exact");
        let hnsw = reloaded
            .search(&query, 5, None, VectorSearchMode::Hnsw, Some(64))
            .expect("hnsw");
        assert_eq!(exact[0].0, "doc-000");
        assert_eq!(hnsw[0].0, "doc-000");

        let filtered = reloaded
            .search(
                &query,
                5,
                Some(&SearchFilter {
                    tags: Some(vec!["odd".to_owned()]),
                    category_prefix: Some("/docs/extra".to_owned()),
                    timestamp_min: Some(1_700_000_160),
                    timestamp_max: Some(1_700_000_200),
                }),
                VectorSearchMode::Auto,
                None,
            )
            .expect("filtered search");
        assert!(!filtered.is_empty());
        for (id, _) in &filtered {
            let num: usize = id.strip_prefix("doc-").unwrap().parse().unwrap();
            assert!(num % 2 == 1);
            assert!((160..=200).contains(&num));
        }
    }

    #[test]
    fn corrupt_vector_file_is_rejected_by_checksum() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("vectors.bin");

        let mut store = VectorStore::new(default_config(VectorMetric::L2)).expect("new store");
        store
            .upsert("d1".to_owned(), vec![1.0, 2.0, 3.0, 4.0], VectorMetadata::default())
            .expect("upsert");
        store.save_atomic(&path).expect("save");

        let mut bytes = std::fs::read(&path).expect("read");
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&path, bytes).expect("corrupt");

        let err = VectorStore::load(&path, default_config(VectorMetric::L2)).expect_err("must reject");
        assert_eq!(err.code(), "ERR_INDEX_CORRUPT");
    }

    #[test]
    fn repeated_upserts_compact_tombstones_and_preserve_exact_results() {
        let mut store = VectorStore::new(default_config(VectorMetric::Cosine)).expect("new store");
        for round in 0..300u32 {
            for slot in 0..5u32 {
                let angle = (round as f32) * 0.01 + (slot as f32) * 0.5;
                store
                    .upsert(
                        format!("id-{slot}"),
                        vec![angle.cos(), angle.sin(), 0.25, 0.75],
                        VectorMetadata::default(),
                    )
                    .expect("upsert");
            }
        }
        assert_eq!(store.len(), 5);
        assert!(
            store.nodes.len() <= 70,
            "tombstones were not compacted: allocated {} nodes for 5 live vectors",
            store.nodes.len()
        );
        let query = vec![0.5, 0.5, 0.25, 0.75];
        let exact = store
            .search(&query, 5, None, VectorSearchMode::Exact, None)
            .expect("exact");
        let hnsw = store
            .search(&query, 5, None, VectorSearchMode::Hnsw, Some(32))
            .expect("hnsw");
        assert_eq!(exact.len(), 5);
        assert_eq!(hnsw[0].0, exact[0].0);
    }
}
