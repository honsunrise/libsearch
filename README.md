# libsearch

Multi-engine embedded local (`tantivy`, `sqlite-fts5`, `memory-bm25`, `hnsw`) and remote HTTP (`meilisearch`, `qdrant`) hybrid search workspace for standalone Rust applications (`libsearch`) and Native Shell (`nsh-search`).

Repository: <https://github.com/honsunrise/libsearch>

## Workspace Crates

- [`libsearch`](Cargo.toml) (root crate): Standalone pure-Rust multi-engine search library (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`) with modular Cargo features (`tantivy`, `sqlite-fts5`, `memory-bm25`, `hnsw`, `remote`, optional `nsh`).
- [`nsh-search`](crates/nsh-search): Native Shell (`nshm`) sub-crate wrapper enforcing NSH filesystem, network, and application capability sandboxes and exporting `engineInfo()`, `fuseRankings()`, `SearchIndex`, `MeilisearchClient`, and `QdrantClient` under `"nsh-search"`, plus the interactive [`hybrid-search`](crates/nsh-search/examples/hybrid-search) example app.

## Local & Remote Engines

| Engine | Feature Flag | Storage / Transport | Highlights |
| --- | --- | --- | --- |
| `tantivy` | `tantivy` | On-disk (`meta.json` + segments) or RAM | High-throughput BM25, CJK + Snowball stemming, `FacetCollector`, `SnippetGenerator` |
| `sqliteFts5` | `sqlite-fts5` | Bundled SQLite (`fts5.sqlite3`) or `:memory:` | Zero external SQLite install, transactional commits, FTS5 BM25 + fuzzy vocab expansion |
| `memoryBm25` | `memory-bm25` (always compiled) | RAM or atomic `memory_index.json` | Zero external engine dependency, Okapi BM25, phrase/prefix/fuzzy/facets/snippets |
| `hnsw` + `exact` | `hnsw` (always compiled) | Atomic CRC32-verified `vectors.bin` | Cosine / Dot / L2 ANN + exact search, seamless RRF & linear hybrid fusion with all local engines |
| `meilisearch` | `remote` | Pure-Rust rustls HTTP/HTTPS REST | `/health`, document upsert/delete, search with facets, highlights, and hybrid params |
| `qdrant` | `remote` | Pure-Rust rustls HTTP/HTTPS REST | `/healthz`, collection setup, point upsert/delete, vector search + cross-engine RRF fusion |

## Usage (TSX)

```tsx
import {
  SearchIndex,
  MeilisearchClient,
  QdrantClient,
  engineInfo,
  fuseRankings,
} from "nsh-search";

const info = engineInfo();
const index = SearchIndex.open("${dataDir}/knowledge-base", {
  engine: "sqliteFts5", // "tantivy" | "sqliteFts5" | "memoryBm25"
  vectorDimension: 384,
  vectorMetric: "cosine",
});

index.upsert({
  id: "doc-1",
  title: "本地混合搜索引擎",
  body: "Multi-engine BM25 full-text search combined with HNSW vector recall.",
  tags: ["rust", "cjk"],
  category: "/docs/search",
  timestamp: 1700000000,
  vector: embedding384,
});
index.commit();

const result = index.hybridSearch("混合搜索 BM25", queryEmbedding384, {
  limit: 10,
  fusion: "rrf",
  rrfK: 60,
  facetPrefix: "/docs",
  includeSnippets: true,
});
```

## Capabilities Manifest (`nsh.json`)

For persistent on-disk indexes:

```json
{
  "capabilities": {
    "fs": {
      "read": ["${dataDir}"],
      "write": ["${dataDir}"]
    }
  }
}
```

For remote Meilisearch / Qdrant clients:

```json
{
  "capabilities": {
    "network": {
      "hosts": ["search.example.com", "qdrant.example.com"]
    }
  }
}
```

For ephemeral in-memory indexes (`":memory:"` or `SearchIndex.inMemory()`):

```json
{
  "capabilities": {
    "application": true
  }
}
```

## Development

```bash
devenv shell -- bash -lc '
  export CARGO_BUILD_JOBS=3
  taplo format --check
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo clippy -p libsearch --no-default-features --all-targets -- -D warnings
  cargo clippy -p libsearch --all-features --all-targets -- -D warnings
  cargo test --workspace
  cargo test -p libsearch --no-default-features
  cargo test -p libsearch --no-default-features --features sqlite-fts5
  cargo test -p libsearch --no-default-features --features tantivy
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
'
```

## License

Apache-2.0. See [LICENSE-APACHE](LICENSE-APACHE).
