//! Zero-mock integration tests for `libsearch` across all compiled local engines
//! (`tantivy`, `sqlite-fts5`, `memory-bm25`) plus real loopback HTTP Meilisearch & Qdrant servers.

use libsearch::{
    DocumentInput, FusionStrategy, HybridSearchOptions, IndexOptions, SearchEngineKind, SearchFilter,
    SearchIndex, SearchMode, SearchOptions, VectorMetric, VectorSearchMode, VectorSearchOptions, engine_info,
};

fn compiled_engines() -> Vec<SearchEngineKind> {
    vec![
        #[cfg(feature = "tantivy")]
        SearchEngineKind::Tantivy,
        #[cfg(feature = "sqlite-fts5")]
        SearchEngineKind::SqliteFts5,
        SearchEngineKind::MemoryBm25,
    ]
}

fn doc(
    id: &str,
    title: &str,
    body: &str,
    tags: &[&str],
    category: &str,
    timestamp: i64,
    vector: Vec<f32>,
) -> DocumentInput {
    DocumentInput {
        id: id.to_owned(),
        title: title.to_owned(),
        body: body.to_owned(),
        tags: Some(tags.iter().map(|s| (*s).to_owned()).collect()),
        category: Some(category.to_owned()),
        timestamp: Some(timestamp),
        metadata_json: Some(format!(r#"{{"source":"test","doc":"{id}"}}"#)),
        vector: Some(vector),
    }
}

#[test]
fn persistent_disk_index_reloads_full_text_and_vectors_across_all_engines() {
    for engine in compiled_engines() {
        let dir = tempfile::tempdir().expect("create tempdir");
        let index_dir = dir.path().join(format!("store-{}", engine.as_str()));

        {
            let mut idx = SearchIndex::open(
                &index_dir,
                IndexOptions {
                    engine: Some(engine),
                    vector_dimension: Some(4),
                    vector_metric: Some(VectorMetric::Cosine),
                    ..IndexOptions::default()
                },
            )
            .expect("create persistent index");
            assert_eq!(idx.engine(), engine);

            let staged = idx
                .upsert_batch(vec![
                    doc(
                        "rust-search",
                        "Tantivy Full-Text Engine",
                        "Rust powers high-throughput BM25 full-text indexing and fast phrase search.",
                        &["rust", "search"],
                        "/docs/engine/lexical",
                        1_700_000_100,
                        vec![0.9, 0.1, 0.0, 0.0],
                    ),
                    doc(
                        "cjk-hybrid",
                        "本地混合搜索引擎",
                        "支持中文、日本語ローカル検索与한국어 하이브리드 向量检索，零外部词典依赖。",
                        &["cjk", "hybrid", "vector"],
                        "/docs/engine/hybrid",
                        1_700_000_200,
                        vec![0.1, 0.9, 0.0, 0.0],
                    ),
                    doc(
                        "hnsw-guide",
                        "HNSW Graph Approximate Nearest Neighbors",
                        "Hierarchical Navigable Small World graphs enable logarithmic vector recall.",
                        &["vector", "hnsw"],
                        "/docs/algorithms/vector",
                        1_700_000_300,
                        vec![0.0, 0.1, 0.95, 0.05],
                    ),
                ])
                .expect("upsert batch");
            assert_eq!(staged, 3);
            idx.commit().expect("commit");

            let stats = idx.stats().expect("stats");
            assert_eq!(stats.engine, engine);
            assert_eq!(stats.document_count, 3);
            assert_eq!(stats.vector_count, 3);
            assert_eq!(stats.vector_dimension, Some(4));
            assert!(stats.is_persistent);
            assert!(!stats.read_only);
            assert!(stats.disk_bytes > 0);
            assert!(stats.segment_count >= 1);
        }

        // Reopen in read-only mode WITHOUT specifying `engine` to verify auto-detection on disk.
        let mut ro = SearchIndex::open(
            &index_dir,
            IndexOptions {
                read_only: Some(true),
                ..IndexOptions::default()
            },
        )
        .expect("reopen read-only with auto-detect");
        assert_eq!(ro.engine(), engine);
        let ro_stats = ro.stats().expect("ro stats");
        assert_eq!(ro_stats.engine, engine);
        assert_eq!(ro_stats.document_count, 3);
        assert_eq!(ro_stats.vector_count, 3);
        assert!(ro_stats.read_only);

        let ro_err = ro.delete("rust-search").expect_err("read-only rejects delete");
        assert_eq!(ro_err.code(), "ERR_READ_ONLY");

        let fetched = ro.get("cjk-hybrid").expect("get").expect("doc exists");
        assert_eq!(fetched.title, "本地混合搜索引擎");
        assert_eq!(fetched.category.as_deref(), Some("/docs/engine/hybrid"));
        assert!(fetched.has_vector);
        assert_eq!(fetched.vector_dimension, Some(4));

        let vec_hits = ro
            .vector_search(&[0.0, 0.1, 1.0, 0.0], VectorSearchOptions::default())
            .expect("vector search after reopen");
        assert_eq!(vec_hits.hits[0].id, "hnsw-guide");
        assert!(vec_hits.hits[0].vector_score.unwrap() > 0.95);

        // Reopen writable, update one doc, delete another, commit, and verify
        drop(ro);
        let mut rw = SearchIndex::open(&index_dir, IndexOptions::default()).expect("reopen writable");
        assert_eq!(rw.engine(), engine);
        rw.upsert(doc(
            "rust-search",
            "Tantivy Updated Title",
            "Updated body with stemming examples: running indexes quickly.",
            &["rust", "updated"],
            "/docs/engine/lexical",
            1_700_000_400,
            vec![0.8, 0.2, 0.0, 0.0],
        ))
        .expect("upsert update");
        rw.delete("hnsw-guide").expect("delete");
        rw.commit().expect("commit update");

        let updated_stats = rw.stats().expect("updated stats");
        assert_eq!(updated_stats.document_count, 2);
        assert_eq!(updated_stats.vector_count, 2);
        assert!(rw.get("hnsw-guide").expect("get deleted").is_none());
        assert_eq!(
            rw.get("rust-search").expect("get updated").unwrap().title,
            "Tantivy Updated Title"
        );

        rw.clear().expect("clear");
        let empty_stats = rw.stats().expect("empty stats");
        assert_eq!(empty_stats.document_count, 0);
        assert_eq!(empty_stats.vector_count, 0);
    }
}

#[test]
fn multilingual_cjk_english_stemming_and_highlighted_snippets_across_all_engines() {
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory index");
        idx.upsert_batch(vec![
            doc(
                "zh-1",
                "本地向量搜索引擎设计",
                "在边缘设备上运行高性能中文全文检索与语义向量混合搜索，无需外部词典。",
                &["zh", "search"],
                "/guides/zh",
                100,
                vec![1.0, 0.0],
            ),
            doc(
                "en-1",
                "Stemming and Tokenization",
                "Developers building local engines benefit from stemming running queries cleanly.",
                &["en", "search"],
                "/guides/en",
                200,
                vec![0.0, 1.0],
            ),
            doc(
                "jp-kr-1",
                "日本語と한국어検索",
                "ローカル検索エンジンと 하이브리드 벡터 검색을 단일 바이너리로 제공합니다.",
                &["jp", "kr"],
                "/guides/cjk",
                300,
                vec![0.7, 0.7],
            ),
        ])
        .expect("upsert batch");
        idx.commit().expect("commit");

        // Multi-char Chinese query + snippet highlighting
        let zh = idx
            .search("全文检索", SearchOptions::default())
            .expect("chinese search");
        assert_eq!(zh.hits.len(), 1, "engine={engine:?}");
        assert_eq!(zh.hits[0].id, "zh-1");
        let snip = zh.hits[0].snippet.as_ref().expect("chinese snippet");
        assert!(
            snip.html.contains("<b>全文检索</b>"),
            "engine={engine:?} unexpected html: {}",
            snip.html
        );
        assert!(snip.highlights.iter().any(|h| h.text == "全文检索"));

        // Single-char Chinese recall
        let single_zh = idx
            .search("词", SearchOptions::default())
            .expect("single char zh");
        assert_eq!(single_zh.hits[0].id, "zh-1", "engine={engine:?}");

        // Japanese and Korean recall
        let jp = idx
            .search("ローカル検索", SearchOptions::default())
            .expect("jp search");
        assert_eq!(jp.hits[0].id, "jp-kr-1", "engine={engine:?}");

        let kr = idx
            .search("하이브리드", SearchOptions::default())
            .expect("kr search");
        assert_eq!(kr.hits[0].id, "jp-kr-1", "engine={engine:?}");

        // English stemming: "developer" matches "Developers", "run" matches "running"
        let en = idx
            .search("developer run", SearchOptions::default())
            .expect("stemmed english");
        assert_eq!(en.hits[0].id, "en-1", "engine={engine:?}");
        let en_snip = en.hits[0].snippet.as_ref().expect("english snippet");
        assert!(
            en_snip.html.contains("<b>"),
            "engine={engine:?} expected highlight tag in {}",
            en_snip.html
        );
    }
}

#[test]
fn boolean_phrase_fuzzy_prefix_range_and_facet_queries_across_all_engines() {
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert_batch(vec![
            doc(
                "d1",
                "Distributed Consensus Protocol",
                "Raft consensus replicates deterministic state machines across cluster nodes.",
                &["systems", "raft"],
                "/engineering/distributed/consensus",
                1_000,
                vec![1.0, 0.0, 0.0],
            ),
            doc(
                "d2",
                "Storage Engine Internals",
                "Log-structured merge trees accelerate sequential writes on NVMe drives.",
                &["systems", "storage"],
                "/engineering/storage/lsm",
                2_000,
                vec![0.0, 1.0, 0.0],
            ),
            doc(
                "d3",
                "Consensus Failure Modes",
                "Split brain prevention relies on strict quorum intersection in Raft clusters.",
                &["systems", "raft", "reliability"],
                "/engineering/distributed/reliability",
                3_000,
                vec![0.8, 0.2, 0.0],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // Boolean + / - query
        let bool_res = idx
            .search("+raft -quorum", SearchOptions::default())
            .expect("boolean query");
        assert_eq!(bool_res.hits.len(), 1, "engine={engine:?}");
        assert_eq!(bool_res.hits[0].id, "d1");

        // Exact phrase mode
        let phrase_hit = idx
            .search(
                "deterministic state machines",
                SearchOptions {
                    mode: Some(SearchMode::Phrase),
                    ..SearchOptions::default()
                },
            )
            .expect("phrase hit");
        assert_eq!(phrase_hit.hits.len(), 1, "engine={engine:?}");
        assert_eq!(phrase_hit.hits[0].id, "d1");

        let phrase_miss = idx
            .search(
                "deterministic cluster machines",
                SearchOptions {
                    mode: Some(SearchMode::Phrase),
                    ..SearchOptions::default()
                },
            )
            .expect("phrase miss");
        assert!(phrase_miss.hits.is_empty(), "engine={engine:?}");

        // Fuzzy Levenshtein query (typo "consensuz" -> "consensus")
        let fuzzy = idx
            .search(
                "consensuz",
                SearchOptions {
                    mode: Some(SearchMode::Fuzzy),
                    fuzzy_distance: Some(1),
                    ..SearchOptions::default()
                },
            )
            .expect("fuzzy query");
        assert!(fuzzy.hits.len() >= 2, "engine={engine:?}");

        // Prefix / autocomplete query ("sequen" -> "sequential")
        let prefix = idx
            .search(
                "sequen",
                SearchOptions {
                    mode: Some(SearchMode::Prefix),
                    ..SearchOptions::default()
                },
            )
            .expect("prefix query");
        assert_eq!(prefix.hits.len(), 1, "engine={engine:?}");
        assert_eq!(prefix.hits[0].id, "d2");

        // Timestamp range + tag + hierarchical facet filtering + facet aggregation
        let filtered = idx
            .search(
                "",
                SearchOptions {
                    filter: Some(SearchFilter {
                        tags: Some(vec!["systems".to_owned()]),
                        category_prefix: Some("/engineering".to_owned()),
                        timestamp_min: Some(1_000),
                        timestamp_max: Some(2_500),
                    }),
                    facet_prefix: Some("/engineering".to_owned()),
                    ..SearchOptions::default()
                },
            )
            .expect("filtered facet search");
        assert_eq!(filtered.total_hits, 2, "engine={engine:?}");
        assert!(
            filtered
                .facets
                .iter()
                .any(|f| f.path == "/engineering/distributed" && f.count == 1),
            "engine={engine:?} facets={:?}",
            filtered.facets
        );
        assert!(
            filtered
                .facets
                .iter()
                .any(|f| f.path == "/engineering/storage" && f.count == 1),
            "engine={engine:?} facets={:?}",
            filtered.facets
        );
    }
}

#[test]
fn hybrid_rrf_and_linear_fusion_and_vector_validation_across_all_engines() {
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            vector_dimension: Some(3),
            vector_metric: Some(VectorMetric::Cosine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        idx.upsert_batch(vec![
            doc(
                "lex-strong",
                "Rust Compiler Optimization",
                "LLVM optimization passes for Rust codegen and zero-cost abstractions.",
                &["rust"],
                "/blog/rust",
                10,
                vec![0.1, 0.9, 0.0],
            ),
            doc(
                "hybrid-best",
                "Rust Semantic Search",
                "Rust hybrid search combines BM25 lexical matching with dense semantic embeddings.",
                &["rust", "ai"],
                "/blog/search",
                20,
                vec![0.95, 0.05, 0.0],
            ),
            doc(
                "vec-strong",
                "Neural Retrieval Concepts",
                "Dense embeddings encode conceptual similarity across synonyms without shared keywords.",
                &["ai"],
                "/blog/ai",
                30,
                vec![0.99, 0.01, 0.0],
            ),
            doc(
                "vec-near",
                "Semantic Embedding Index",
                "Vector similarity enables semantic retrieval across multilingual document collections.",
                &["ai"],
                "/blog/ai",
                40,
                vec![0.85, 0.15, 0.0],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        let rrf = idx
            .hybrid_search(
                "Rust",
                &[1.0, 0.0, 0.0],
                HybridSearchOptions {
                    fusion: Some(FusionStrategy::Rrf),
                    rrf_k: Some(60.0),
                    ..HybridSearchOptions::default()
                },
            )
            .expect("rrf hybrid");
        assert_eq!(rrf.hits[0].id, "hybrid-best", "engine={engine:?}");
        assert!(rrf.hits[0].lexical_score.is_some());
        assert!(rrf.hits[0].vector_score.is_some());
        assert!(rrf.hits[0].snippet.is_some());

        let linear = idx
            .hybrid_search(
                "Rust",
                &[1.0, 0.0, 0.0],
                HybridSearchOptions {
                    fusion: Some(FusionStrategy::Linear),
                    lexical_weight: Some(0.1),
                    vector_weight: Some(0.9),
                    vector_mode: Some(VectorSearchMode::Exact),
                    ..HybridSearchOptions::default()
                },
            )
            .expect("linear hybrid");
        assert_ne!(linear.hits[0].id, "lex-strong", "engine={engine:?}");

        let dim_err = idx
            .vector_search(&[1.0, 0.0], VectorSearchOptions::default())
            .expect_err("must reject wrong dim");
        assert_eq!(dim_err.code(), "ERR_DIMENSION_MISMATCH");
    }

    let info = engine_info();
    assert_eq!(info.name, "libsearch");
    assert!(info.cjk_support);
    assert!(info.local_engines.contains(&"memoryBm25".to_owned()));
}

#[cfg(feature = "remote")]
mod remote_http_integration {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use libsearch::{
        DocumentInput, FusionStrategy, MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions,
        QdrantClient, QdrantConfig, QdrantPoint, QdrantSearchOptions, RemoteHybridOptions, RemoteSearch,
        VectorMetric, hybrid_fuse_remote,
    };
    use serde_json::{Value, json};

    struct HttpReq {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: String,
    }

    fn read_http_request(stream: &mut TcpStream) -> Option<HttpReq> {
        let mut reader = BufReader::new(stream.try_clone().ok()?);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).ok()? == 0 {
            return None;
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next()?.to_owned();
        let path = parts.next()?.to_owned();

        let mut headers = HashMap::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().to_owned();
                if key == "content-length" {
                    content_length = val.parse().unwrap_or(0);
                }
                headers.insert(key, val);
            }
        }

        let mut body_buf = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body_buf).ok()?;
        }
        let body = String::from_utf8_lossy(&body_buf).into_owned();
        Some(HttpReq {
            method,
            path,
            headers,
            body,
        })
    }

    fn write_http_response(stream: &mut TcpStream, status: u16, reason: &str, body: &str) {
        let resp = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    }

    pub(super) fn spawn_meilisearch_server(expected_api_key: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind meili");
        let addr = listener.local_addr().expect("meili addr");
        let store: Arc<Mutex<HashMap<String, Value>>> = Arc::new(Mutex::new(HashMap::new()));

        thread::spawn(move || {
            for incoming in listener.incoming().flatten() {
                let mut stream = incoming;
                let Some(req) = read_http_request(&mut stream) else {
                    continue;
                };
                let auth_ok = req
                    .headers
                    .get("authorization")
                    .is_some_and(|v| v == &format!("Bearer {expected_api_key}"));
                if !auth_ok {
                    write_http_response(
                        &mut stream,
                        401,
                        "Unauthorized",
                        r#"{"message":"The provided API key is invalid."}"#,
                    );
                    continue;
                }

                let path_only = req.path.split('?').next().unwrap_or(&req.path);
                if req.method == "GET" && path_only == "/health" {
                    write_http_response(&mut stream, 200, "OK", r#"{"status":"available"}"#);
                } else if req.method == "POST" && path_only == "/indexes/docs/documents" {
                    let docs: Vec<Value> = serde_json::from_str(&req.body).unwrap_or_default();
                    let mut guard = store.lock().unwrap();
                    for d in docs {
                        if let Some(id) = d.get("id").and_then(Value::as_str) {
                            guard.insert(id.to_owned(), d);
                        }
                    }
                    write_http_response(
                        &mut stream,
                        202,
                        "Accepted",
                        r#"{"taskUid":101,"status":"enqueued"}"#,
                    );
                } else if req.method == "DELETE" && path_only.starts_with("/indexes/docs/documents/") {
                    let id = path_only.trim_start_matches("/indexes/docs/documents/");
                    store.lock().unwrap().remove(id);
                    write_http_response(
                        &mut stream,
                        202,
                        "Accepted",
                        r#"{"taskUid":102,"status":"enqueued"}"#,
                    );
                } else if req.method == "POST" && path_only == "/indexes/docs/search" {
                    let payload: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let q = payload
                        .get("q")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_lowercase();
                    let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
                    let guard = store.lock().unwrap();
                    let mut scored: Vec<(f64, Value)> = Vec::new();
                    let mut cat_counts: HashMap<String, u64> = HashMap::new();

                    for doc in guard.values() {
                        let title = doc.get("title").and_then(Value::as_str).unwrap_or("");
                        let body = doc.get("body").and_then(Value::as_str).unwrap_or("");
                        let mut score: f64 = 0.0;
                        if q.is_empty() {
                            score = 0.5;
                        } else {
                            for term in q.split_whitespace() {
                                if title.to_lowercase().contains(term) {
                                    score += 0.6;
                                }
                                if body.to_lowercase().contains(term) {
                                    score += 0.35;
                                }
                            }
                        }
                        if score > 0.0 {
                            if let Some(cat) = doc.get("category").and_then(Value::as_str) {
                                *cat_counts.entry(cat.to_owned()).or_insert(0) += 1;
                            }
                            let mut hit = doc.clone();
                            if let Some(obj) = hit.as_object_mut() {
                                obj.insert("_rankingScore".to_owned(), json!(score.min(1.0)));
                                if payload.get("showMatchesPosition").and_then(Value::as_bool) == Some(true)
                                    && !q.is_empty()
                                {
                                    let find_positions = |text: &str| -> Vec<Value> {
                                        let mut pos = Vec::new();
                                        let lower = text.to_lowercase();
                                        for term in q.split_whitespace() {
                                            if term.is_empty() {
                                                continue;
                                            }
                                            let mut search_from = 0usize;
                                            while let Some(rel) = lower[search_from..].find(term) {
                                                let abs = search_from + rel;
                                                let end = abs + term.len();
                                                if text.is_char_boundary(abs) && text.is_char_boundary(end) {
                                                    pos.push(json!({ "start": abs, "length": term.len() }));
                                                }
                                                search_from = abs + term.len();
                                            }
                                        }
                                        pos
                                    };
                                    let mut mp = serde_json::Map::new();
                                    let body_pos = find_positions(body);
                                    if !body_pos.is_empty() {
                                        mp.insert("body".to_owned(), Value::Array(body_pos));
                                    }
                                    let title_pos = find_positions(title);
                                    if !title_pos.is_empty() {
                                        mp.insert("title".to_owned(), Value::Array(title_pos));
                                    }
                                    obj.insert("_matchesPosition".to_owned(), Value::Object(mp));
                                }
                                let highlighted_body = if !q.is_empty() {
                                    body.replace("Rust", "<em>Rust</em>")
                                } else {
                                    body.to_owned()
                                };
                                obj.insert(
                                    "_formatted".to_owned(),
                                    json!({ "title": title, "body": highlighted_body }),
                                );
                            }
                            scored.push((score, hit));
                        }
                    }
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let total = scored.len();
                    let hits: Vec<Value> = scored.into_iter().take(limit).map(|(_, v)| v).collect();
                    let resp = json!({
                        "hits": hits,
                        "estimatedTotalHits": total,
                        "processingTimeMs": 1,
                        "facetDistribution": { "category": cat_counts },
                    });
                    write_http_response(&mut stream, 200, "OK", &resp.to_string());
                } else {
                    write_http_response(&mut stream, 404, "Not Found", r#"{"message":"not found"}"#);
                }
            }
        });

        format!("http://{addr}")
    }

    pub(super) fn spawn_qdrant_server(expected_api_key: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind qdrant");
        let addr = listener.local_addr().expect("qdrant addr");
        let points: Arc<Mutex<HashMap<String, (Vec<f32>, Value)>>> = Arc::new(Mutex::new(HashMap::new()));
        let collection_spec: Arc<Mutex<Option<(u64, String)>>> = Arc::new(Mutex::new(None));

        thread::spawn(move || {
            for incoming in listener.incoming().flatten() {
                let mut stream = incoming;
                let Some(req) = read_http_request(&mut stream) else {
                    continue;
                };
                let auth_ok = req.headers.get("api-key").is_some_and(|v| v == expected_api_key);
                if !auth_ok {
                    write_http_response(
                        &mut stream,
                        403,
                        "Forbidden",
                        r#"{"status":{"error":"Invalid api-key"}}"#,
                    );
                    continue;
                }

                let path_only = req.path.split('?').next().unwrap_or(&req.path);
                if req.method == "GET" && path_only == "/healthz" {
                    write_http_response(&mut stream, 200, "OK", r#"{"title":"qdrant - ok"}"#);
                } else if req.method == "GET" && path_only == "/collections/docs" {
                    let (size, dist) = collection_spec
                        .lock()
                        .unwrap()
                        .clone()
                        .unwrap_or((3, "Cosine".to_owned()));
                    let resp = json!({
                        "result": {
                            "config": {
                                "params": {
                                    "vectors": { "size": size, "distance": dist }
                                }
                            }
                        },
                        "status": "ok"
                    });
                    write_http_response(&mut stream, 200, "OK", &resp.to_string());
                } else if req.method == "PUT" && path_only == "/collections/docs" {
                    let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let mut spec_guard = collection_spec.lock().unwrap();
                    if spec_guard.is_some() {
                        write_http_response(
                            &mut stream,
                            409,
                            "Conflict",
                            r#"{"status":{"error":"Collection `docs` already exists!"}}"#,
                        );
                    } else {
                        let size = body
                            .get("vectors")
                            .and_then(|v| v.get("size"))
                            .and_then(Value::as_u64)
                            .unwrap_or(3);
                        let dist = body
                            .get("vectors")
                            .and_then(|v| v.get("distance"))
                            .and_then(Value::as_str)
                            .unwrap_or("Cosine")
                            .to_owned();
                        *spec_guard = Some((size, dist));
                        write_http_response(&mut stream, 200, "OK", r#"{"result":true,"status":"ok"}"#);
                    }
                } else if req.method == "PUT" && path_only == "/collections/docs/points" {
                    let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let mut guard = points.lock().unwrap();
                    let mut invalid_id = false;
                    if let Some(arr) = body.get("points").and_then(Value::as_array) {
                        for pt in arr {
                            let id = match pt.get("id") {
                                Some(Value::Number(n)) if n.is_u64() => n.to_string(),
                                Some(Value::String(s))
                                    if s.len() == 36 && s.chars().filter(|&c| c == '-').count() == 4 =>
                                {
                                    s.clone()
                                },
                                _ => {
                                    invalid_id = true;
                                    break;
                                },
                            };
                            let vec: Vec<f32> = pt
                                .get("vector")
                                .and_then(Value::as_array)
                                .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect())
                                .unwrap_or_default();
                            let payload = pt.get("payload").cloned().unwrap_or(Value::Null);
                            guard.insert(id, (vec, payload));
                        }
                    }
                    if invalid_id {
                        write_http_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            r#"{"status":{"error":"Invalid point id: expected u64 or UUID"}}"#,
                        );
                    } else {
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            r#"{"result":{"operation_id":7,"status":"completed"},"status":"ok"}"#,
                        );
                    }
                } else if req.method == "POST" && path_only == "/collections/docs/points/delete" {
                    let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let mut guard = points.lock().unwrap();
                    if let Some(arr) = body.get("points").and_then(Value::as_array) {
                        for id_val in arr {
                            let key = match id_val {
                                Value::Number(n) => n.to_string(),
                                Value::String(s) => s.clone(),
                                _ => continue,
                            };
                            guard.remove(&key);
                        }
                    }
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        r#"{"result":{"operation_id":8,"status":"completed"},"status":"ok"}"#,
                    );
                } else if req.method == "POST" && path_only == "/collections/docs/points/search" {
                    let body: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                    let query: Vec<f32> = body
                        .get("vector")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect())
                        .unwrap_or_default();
                    let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(10) as usize;
                    let threshold = body.get("score_threshold").and_then(Value::as_f64);
                    let dist_kind = collection_spec
                        .lock()
                        .unwrap()
                        .as_ref()
                        .map_or_else(|| "Cosine".to_owned(), |(_, d)| d.clone());
                    let guard = points.lock().unwrap();
                    let mut scored: Vec<(f64, String, Value)> = Vec::new();
                    for (id, (vec, payload)) in guard.iter() {
                        let score = if dist_kind == "Euclid" {
                            euclid(&query, vec)
                        } else {
                            cosine(&query, vec)
                        };
                        // Match real Qdrant `Distance::check_threshold`: strict `<` for Euclid!
                        let passes = if dist_kind == "Euclid" {
                            threshold.is_none_or(|t| score < t)
                        } else {
                            threshold.is_none_or(|t| score >= t)
                        };
                        if passes {
                            scored.push((score, id.clone(), payload.clone()));
                        }
                    }
                    if dist_kind == "Euclid" {
                        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                    } else {
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                    }
                    let result: Vec<Value> = scored
                        .into_iter()
                        .take(limit)
                        .map(|(score, id, payload)| json!({ "id": id, "score": score, "payload": payload }))
                        .collect();
                    let resp = json!({ "result": result, "status": "ok", "time": 0.001 });
                    write_http_response(&mut stream, 200, "OK", &resp.to_string());
                } else {
                    write_http_response(&mut stream, 404, "Not Found", r#"{"status":{"error":"not found"}}"#);
                }
            }
        });

        format!("http://{addr}")
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom > 0.0 { dot / denom } else { 0.0 }
    }

    fn euclid(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn remote_meilisearch_qdrant_and_cross_engine_rrf_fusion_end_to_end() {
        let meili_url = spawn_meilisearch_server("meili-secret");
        let qdrant_url = spawn_qdrant_server("qdrant-secret");
        let shared_id = "550e8400-e29b-41d4-a716-446655440001";
        let vec_only_id = "550e8400-e29b-41d4-a716-446655440002";
        let temp_u64_id = "42";

        // Verify bad API key is rejected with ERR_REMOTE
        let bad_meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url.clone(),
            api_key: Some("wrong-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("construct bad meili");
        assert_eq!(bad_meili.health().expect_err("must reject 401").code(), "ERR_REMOTE");

        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("meili-secret".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili client");
        assert!(meili.health().expect("meili health").ok);

        let qdrant = QdrantClient::new(QdrantConfig {
            base_url: qdrant_url,
            api_key: Some("qdrant-secret".to_owned()),
            collection: "docs".to_owned(),
            timeout_ms: Some(5_000),
            metric: None,
        })
        .expect("qdrant client");
        assert!(qdrant.health().expect("qdrant health").ok);
        assert!(
            qdrant
                .ensure_collection(3, VectorMetric::Cosine)
                .expect("ensure collection")
        );

        let upsert_task = meili
            .upsert_documents(&[
                DocumentInput {
                    id: shared_id.to_owned(),
                    title: "Rust Distributed Search".to_owned(),
                    body: "<i>Fast</i> Rust hybrid full-text and dense semantic search.".to_owned(),
                    tags: Some(vec!["rust".to_owned(), "hybrid".to_owned()]),
                    category: Some("/docs/hybrid".to_owned()),
                    timestamp: Some(1_700_000_001),
                    metadata_json: None,
                    vector: None,
                },
                DocumentInput {
                    id: "lex-only".to_owned(),
                    title: "Rust Parser Notes".to_owned(),
                    body: "Rust syntax parser benchmarks.".to_owned(),
                    tags: Some(vec!["rust".to_owned()]),
                    category: Some("/docs/lang".to_owned()),
                    timestamp: Some(1_700_000_002),
                    metadata_json: None,
                    vector: None,
                },
                DocumentInput {
                    id: "to-delete".to_owned(),
                    title: "Temporary Rust Draft".to_owned(),
                    body: "Will be deleted via REST API.".to_owned(),
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                    vector: None,
                },
            ])
            .expect("meili upsert");
        assert!(upsert_task.accepted);
        assert_eq!(upsert_task.task_uid, Some(101));

        let del_task = meili.delete_document("to-delete").expect("meili delete");
        assert!(del_task.accepted);

        // Arbitrary non-UUID/non-integer Qdrant point IDs must be rejected before sending
        let bad_id_err = qdrant
            .upsert_points(&[QdrantPoint {
                id: "not-a-uuid".to_owned(),
                vector: vec![1.0, 0.0, 0.0],
                ..QdrantPoint::default()
            }])
            .expect_err("must reject arbitrary non-UUID point id");
        assert_eq!(bad_id_err.code(), "EINVAL");

        // Non-canonical leading-zero integer and uppercase UUID Qdrant IDs must also be rejected
        assert_eq!(
            qdrant
                .upsert_points(&[QdrantPoint {
                    id: "001".to_owned(),
                    vector: vec![1.0, 0.0, 0.0],
                    ..QdrantPoint::default()
                }])
                .expect_err("reject leading-zero integer id")
                .code(),
            "EINVAL"
        );
        assert_eq!(
            qdrant
                .upsert_points(&[QdrantPoint {
                    id: "550E8400-E29B-41D4-A716-446655440001".to_owned(),
                    vector: vec![1.0, 0.0, 0.0],
                    ..QdrantPoint::default()
                }])
                .expect_err("reject uppercase UUID id")
                .code(),
            "EINVAL"
        );

        let q_upsert = qdrant
            .upsert_points(&[
                QdrantPoint {
                    id: shared_id.to_owned(),
                    vector: vec![0.95, 0.05, 0.0],
                    title: Some("Rust Distributed Search".to_owned()),
                    body: Some("Rust hybrid full-text and dense semantic search.".to_owned()),
                    tags: Some(vec!["rust".to_owned(), "hybrid".to_owned()]),
                    category: Some("/docs/hybrid".to_owned()),
                    timestamp: Some(1_700_000_001),
                    metadata_json: None,
                },
                QdrantPoint {
                    id: vec_only_id.to_owned(),
                    vector: vec![0.99, 0.01, 0.0],
                    title: Some("Semantic Vector Embeddings".to_owned()),
                    body: Some("Dense vector recall without shared keywords.".to_owned()),
                    tags: Some(vec!["vector".to_owned()]),
                    category: Some("/docs/vector".to_owned()),
                    timestamp: Some(1_700_000_003),
                    metadata_json: None,
                },
                QdrantPoint {
                    id: temp_u64_id.to_owned(),
                    vector: vec![0.0, 0.0, 1.0],
                    ..QdrantPoint::default()
                },
            ])
            .expect("qdrant upsert");
        assert!(q_upsert.accepted);
        assert!(
            qdrant
                .delete_points(&[temp_u64_id.to_owned()])
                .expect("qdrant delete")
                .accepted
        );

        // Standalone Meilisearch search check (escaped HTML highlights + facets)
        let meili_res = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    limit: Some(10),
                    facets: Some(vec!["category".to_owned()]),
                    attributes_to_highlight: Some(vec!["body".to_owned()]),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("meili search");
        assert_eq!(meili_res.hits.len(), 2);
        assert!(!meili_res.facets.is_empty());
        let shared_hit = meili_res
            .hits
            .iter()
            .find(|h| h.id == shared_id)
            .expect("shared hit present");
        let shared_snip = shared_hit.snippet.as_ref().expect("shared snippet");
        assert!(
            shared_snip.html.contains("&lt;i&gt;Fast&lt;/i&gt; <b>Rust</b>"),
            "literal document HTML must be escaped while highlights use <b>: {}",
            shared_snip.html
        );
        assert_eq!(shared_snip.highlights[0].text, "Rust");

        // Standalone Qdrant search check
        let q_res = qdrant
            .search(
                &[1.0, 0.0, 0.0],
                QdrantSearchOptions {
                    top_k: Some(5),
                    score_threshold: Some(0.5),
                    with_payload: Some(true),
                    ..QdrantSearchOptions::default()
                },
            )
            .expect("qdrant search");
        assert_eq!(q_res.hits.len(), 2);
        assert_eq!(q_res.hits[0].id, vec_only_id);

        // Cross-engine RRF fusion promotes `shared_id` (high in BOTH Meilisearch & Qdrant)
        let remote = RemoteSearch::new(meili.clone(), qdrant.clone());
        let fused = remote
            .hybrid_search(
                "Rust",
                &[1.0, 0.0, 0.0],
                RemoteHybridOptions {
                    limit: Some(5),
                    fusion: Some(FusionStrategy::Rrf),
                    rrf_k: Some(60.0),
                    ..RemoteHybridOptions::default()
                },
            )
            .expect("remote hybrid rrf");
        assert_eq!(fused.hits[0].id, shared_id);
        assert!(fused.hits[0].lexical_score.is_some());
        assert!(fused.hits[0].vector_score.is_some());

        // Standalone `hybrid_fuse_remote` helper produces consistent fusion
        let fused2 =
            hybrid_fuse_remote(&meili, &qdrant, "Rust", &[1.0, 0.0, 0.0], RemoteHybridOptions::default())
                .expect("hybrid_fuse_remote");
        assert_eq!(fused2.hits[0].id, shared_id);

        // Qdrant Euclid (L2) distance must be inverted into higher-is-better similarity for Linear fusion
        let qdrant_l2_url = spawn_qdrant_server("qdrant-l2");
        let qdrant_l2 = QdrantClient::new(QdrantConfig {
            base_url: qdrant_l2_url.clone(),
            api_key: Some("qdrant-l2".to_owned()),
            collection: "docs".to_owned(),
            timeout_ms: Some(5_000),
            metric: None,
        })
        .expect("qdrant l2");
        assert!(
            qdrant_l2
                .ensure_collection(3, VectorMetric::L2)
                .expect("l2 collection")
        );
        qdrant_l2
            .upsert_points(&[
                QdrantPoint {
                    id: "1".to_owned(),
                    vector: vec![0.0, 0.0, 0.0],
                    ..QdrantPoint::default()
                },
                QdrantPoint {
                    id: "2".to_owned(),
                    vector: vec![10.0, 0.0, 0.0],
                    ..QdrantPoint::default()
                },
            ])
            .expect("l2 upsert");
        // Re-open fresh client without calling ensure_collection to verify GET /collections/:name detection
        let qdrant_l2_reader = QdrantClient::new(QdrantConfig {
            base_url: qdrant_l2_url.clone(),
            api_key: Some("qdrant-l2".to_owned()),
            collection: "docs".to_owned(),
            timeout_ms: Some(5_000),
            metric: None,
        })
        .expect("qdrant l2 reader");
        // Explicit QdrantConfig.metric works when collection_info_url is None (POST-only grant)
        let qdrant_l2_explicit = QdrantClient::new(QdrantConfig {
            base_url: qdrant_l2_url,
            api_key: Some("qdrant-l2".to_owned()),
            collection: "docs".to_owned(),
            timeout_ms: Some(5_000),
            metric: Some(VectorMetric::L2),
        })
        .expect("qdrant l2 explicit");
        let explicit_res = qdrant_l2_explicit
            .search_at_url(
                &qdrant_l2_explicit.points_search_url(),
                None,
                &[0.1, 0.0, 0.0],
                QdrantSearchOptions::default(),
            )
            .expect("explicit metric search without GET");
        assert_eq!(explicit_res.hits[0].id, "1");
        assert!(explicit_res.hits[0].score > explicit_res.hits[1].score);

        // Unknown metric without GET access must fail loudly instead of treating distance as similarity
        assert_eq!(
            qdrant_l2_reader
                .search_at_url(
                    &qdrant_l2_reader.points_search_url(),
                    None,
                    &[0.1, 0.0, 0.0],
                    QdrantSearchOptions::default(),
                )
                .expect_err("must reject unknown metric without GET")
                .code(),
            "ERR_REMOTE"
        );
        let l2_fused = hybrid_fuse_remote(
            &meili,
            &qdrant_l2_reader,
            "",
            &[0.1, 0.0, 0.0],
            RemoteHybridOptions {
                fusion: Some(FusionStrategy::Linear),
                lexical_weight: Some(0.0),
                vector_weight: Some(1.0),
                ..RemoteHybridOptions::default()
            },
        )
        .expect("l2 linear fusion");
        assert_eq!(l2_fused.hits[0].id, "1", "closer Euclid point must rank first in linear fusion");
        assert!(l2_fused.hits[0].vector_score.unwrap() > l2_fused.hits[1].vector_score.unwrap());

        // HTTP 200 HTML proxy error page must be rejected across Meilisearch and Qdrant endpoints
        let html_listener = TcpListener::bind("127.0.0.1:0").expect("bind html proxy");
        let html_addr = html_listener.local_addr().expect("html addr");
        thread::spawn(move || {
            for mut stream in html_listener.incoming().flatten().take(8) {
                let _ = read_http_request(&mut stream);
                let body = "<html><body>Sign in required</body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        let html_url = format!("http://{html_addr}");
        let html_meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: html_url.clone(),
            api_key: None,
            index_uid: "docs".to_owned(),
            timeout_ms: Some(3_000),
        })
        .expect("html meili");
        assert_eq!(html_meili.health().expect_err("reject 200 HTML health").code(), "ERR_REMOTE");
        assert_eq!(
            html_meili
                .search("rust", MeilisearchSearchOptions::default())
                .expect_err("reject 200 HTML search")
                .code(),
            "ERR_REMOTE"
        );
        assert_eq!(
            html_meili
                .upsert_documents(&[])
                .expect_err("reject 200 HTML upsert")
                .code(),
            "ERR_REMOTE"
        );
        let html_qdrant = QdrantClient::new(QdrantConfig {
            base_url: html_url,
            api_key: None,
            collection: "docs".to_owned(),
            timeout_ms: Some(3_000),
            metric: Some(VectorMetric::Cosine),
        })
        .expect("html qdrant");
        assert_eq!(
            html_qdrant
                .health()
                .expect_err("reject 200 HTML qdrant health")
                .code(),
            "ERR_REMOTE"
        );
        assert_eq!(
            html_qdrant
                .search(&[1.0, 0.0, 0.0], QdrantSearchOptions::default())
                .expect_err("reject 200 HTML qdrant search")
                .code(),
            "ERR_REMOTE"
        );
    }
}

#[test]
fn cjk_single_char_all_positions_and_separator_phrase_boundaries_across_all_engines() {
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert_batch(vec![
            doc(
                "bj-cont",
                "北京市",
                "欢迎来到北京市中心。",
                &["cjk"],
                "/geo/cn",
                1,
                vec![1.0, 0.0],
            ),
            doc(
                "bj-gap",
                "分隔测试",
                "北京 京市 不是连续词。",
                &["cjk"],
                "/geo/cn",
                2,
                vec![0.0, 1.0],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // Single-char CJK at last position ("京" in "北京" / "心" in "中心") must match all engines + highlight
        let last_char = idx.search("心", SearchOptions::default()).expect("last cjk char");
        assert_eq!(last_char.hits.len(), 1, "engine={engine:?}");
        assert_eq!(last_char.hits[0].id, "bj-cont");
        let snip = last_char.hits[0].snippet.as_ref().expect("single cjk snippet");
        assert!(snip.html.contains("<b>心</b>"), "engine={engine:?} html={}", snip.html);

        // Single-char "京" matches both docs
        let mid_char = idx.search("京", SearchOptions::default()).expect("mid cjk char");
        assert_eq!(mid_char.hits.len(), 2, "engine={engine:?}");

        // Absent single-char CJK returns 0 hits
        let miss = idx.search("粤", SearchOptions::default()).expect("absent cjk");
        assert!(miss.hits.is_empty(), "engine={engine:?}");

        // Phrase "北京市" matches continuous "北京市" ONLY, NOT separated "北京 京市"
        let phrase = idx
            .search(
                "北京市",
                SearchOptions {
                    mode: Some(SearchMode::Phrase),
                    ..SearchOptions::default()
                },
            )
            .expect("cjk phrase");
        assert_eq!(phrase.hits.len(), 1, "engine={engine:?} hits={:?}", phrase.hits);
        assert_eq!(phrase.hits[0].id, "bj-cont");
    }
}

#[test]
fn boolean_must_with_optional_should_and_snippet_bounds_across_all_engines() {
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert_batch(vec![
            doc(
                "raft-only",
                "Raft Overview",
                "Raft replicates logs reliably across nodes.",
                &["sys"],
                "/sys",
                1,
                vec![1.0, 0.0],
            ),
            doc(
                "raft-consensus",
                "Raft Consensus",
                "Raft consensus protocol guarantees linearizability and sequential ordering.",
                &["sys"],
                "/sys",
                2,
                vec![0.5, 0.5],
            ),
            doc(
                "long-word",
                "Supercalifragilisticexpialidocious",
                "Prefix 🚀 supercalifragilisticexpialidocious 中文测试 suffix.",
                &["text"],
                "/text",
                3,
                vec![0.0, 1.0],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // `+raft consensus` must include `raft-only` (Should is optional booster), while ranking `raft-consensus` first
        let opt = idx
            .search("+raft consensus", SearchOptions::default())
            .expect("+raft consensus");
        assert_eq!(opt.hits.len(), 2, "engine={engine:?}");
        assert_eq!(opt.hits[0].id, "raft-consensus", "engine={engine:?}");

        // `raft AND consensus` must require both terms
        let req = idx
            .search("raft AND consensus", SearchOptions::default())
            .expect("raft AND consensus");
        assert_eq!(req.hits.len(), 1, "engine={engine:?}");
        assert_eq!(req.hits[0].id, "raft-consensus");

        // Prefix and Fuzzy modes must produce highlighted snippets across all engines (including Tantivy)
        let pref = idx
            .search(
                "sequen",
                SearchOptions {
                    mode: Some(SearchMode::Prefix),
                    ..SearchOptions::default()
                },
            )
            .expect("prefix");
        assert_eq!(pref.hits.len(), 1, "engine={engine:?}");
        assert!(
            pref.hits[0]
                .snippet
                .as_ref()
                .is_some_and(|s| !s.highlights.is_empty() && s.html.contains("<b>")),
            "engine={engine:?} prefix snippet missing highlights: {:?}",
            pref.hits[0].snippet
        );

        let fuz = idx
            .search(
                "consensuz",
                SearchOptions {
                    mode: Some(SearchMode::Fuzzy),
                    fuzzy_distance: Some(1),
                    ..SearchOptions::default()
                },
            )
            .expect("fuzzy");
        assert_eq!(fuz.hits.len(), 1, "engine={engine:?}");
        assert!(
            fuz.hits[0]
                .snippet
                .as_ref()
                .is_some_and(|s| !s.highlights.is_empty() && s.html.contains("<b>")),
            "engine={engine:?} fuzzy snippet missing highlights: {:?}",
            fuz.hits[0].snippet
        );

        // Explicit snippet_max_chars < 20 must be respected strictly in Unicode chars (even for 34-char words + emoji)
        let bounded = idx
            .search(
                "supercalifragilisticexpialidocious",
                SearchOptions {
                    snippet_max_chars: Some(12),
                    ..SearchOptions::default()
                },
            )
            .expect("bounded snippet");
        let bsnip = bounded.hits[0].snippet.as_ref().expect("bounded snippet present");
        assert!(
            bsnip.fragment.chars().count() <= 12,
            "engine={engine:?} fragment exceeded 12 chars: {:?}",
            bsnip.fragment
        );

        // snippet_max_chars == Some(0) must be rejected
        let zero_err = idx
            .search(
                "raft",
                SearchOptions {
                    snippet_max_chars: Some(0),
                    ..SearchOptions::default()
                },
            )
            .expect_err("zero snippet_max_chars");
        assert_eq!(zero_err.code(), "EINVAL");
    }
}

#[test]
fn vector_subnormal_tombstones_ef_overflow_root_category_and_clear_persistence() {
    use libsearch::{FusionConfig, VectorConfig, VectorMetadata, VectorStore, fuse_rankings};

    // 1. Subnormal finite vector must normalize cleanly without Inf/NaN and persist/reload
    let dir = tempfile::tempdir().expect("tempdir");
    let vec_path = dir.path().join("vectors.bin");
    let mut store = VectorStore::new(VectorConfig {
        dimension: None,
        metric: VectorMetric::Cosine,
        normalize: true,
        hnsw_m: 8,
        ef_construction: 32,
        ef_search: 16,
    })
    .expect("new store");
    store
        .upsert("subnormal".to_owned(), vec![f32::from_bits(1), 0.0], VectorMetadata::default())
        .expect("subnormal upsert");
    store.save_atomic(&vec_path).expect("save subnormal");
    let reloaded = VectorStore::load(
        &vec_path,
        VectorConfig {
            dimension: None,
            metric: VectorMetric::Cosine,
            normalize: true,
            hnsw_m: 8,
            ef_construction: 32,
            ef_search: 16,
        },
    )
    .expect("reload subnormal");
    let sub_hits = reloaded
        .search(&[1.0, 0.0], 1, None, VectorSearchMode::Exact, None)
        .expect("search subnormal");
    assert_eq!(sub_hits[0].0, "subnormal");
    assert!(sub_hits[0].1.is_finite() && sub_hits[0].1 > 0.99);

    // 2. Reopened inferred-dimension store allows changing dimension after clear()
    let mut reloaded_mut = reloaded;
    reloaded_mut.clear();
    reloaded_mut
        .upsert("dim3".to_owned(), vec![1.0, 0.0, 0.0], VectorMetadata::default())
        .expect("inferred dimension resets on clear after reopen");

    // 3. Tombstoned HNSW node with ef_search=1 must not hide remaining live node
    let mut tomb = VectorStore::new(VectorConfig {
        dimension: Some(2),
        metric: VectorMetric::Cosine,
        normalize: true,
        hnsw_m: 4,
        ef_construction: 16,
        ef_search: 1,
    })
    .expect("tomb store");
    tomb.upsert("dead".to_owned(), vec![1.0, 0.0], VectorMetadata::default())
        .expect("dead");
    tomb.upsert("alive".to_owned(), vec![0.0, 1.0], VectorMetadata::default())
        .expect("alive");
    assert!(tomb.delete("dead"));
    let hnsw_hit = tomb
        .search(&[1.0, 0.0], 1, None, VectorSearchMode::Hnsw, Some(1))
        .expect("hnsw with tombstone");
    assert_eq!(hnsw_hit.len(), 1);
    assert_eq!(hnsw_hit[0].0, "alive");

    // 4. Extreme ef_search_override must not overflow capacity
    let extreme = tomb
        .search(&[0.0, 1.0], 1, None, VectorSearchMode::Hnsw, Some(usize::MAX / 2))
        .expect("extreme ef_search");
    assert_eq!(extreme[0].0, "alive");

    // 5. Root category filter "/" must treat uncategorized docs identically in lexical, vector, and hybrid
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert(DocumentInput {
            id: "uncat".to_owned(),
            title: "Uncategorized Doc".to_owned(),
            body: "No category facet set.".to_owned(),
            tags: None,
            category: None,
            timestamp: Some(100),
            metadata_json: None,
            vector: Some(vec![1.0, 0.0]),
        })
        .expect("upsert");
        idx.commit().expect("commit");
        let root_filter = Some(SearchFilter {
            category_prefix: Some("/".to_owned()),
            ..SearchFilter::default()
        });
        let lex = idx
            .search(
                "Uncategorized",
                SearchOptions {
                    filter: root_filter.clone(),
                    ..SearchOptions::default()
                },
            )
            .expect("lex root filter");
        let vec_exact = idx
            .vector_search(
                &[1.0, 0.0],
                VectorSearchOptions {
                    filter: root_filter.clone(),
                    mode: Some(VectorSearchMode::Exact),
                    ..VectorSearchOptions::default()
                },
            )
            .expect("vec exact root filter");
        let vec_hnsw = idx
            .vector_search(
                &[1.0, 0.0],
                VectorSearchOptions {
                    filter: root_filter,
                    mode: Some(VectorSearchMode::Hnsw),
                    ..VectorSearchOptions::default()
                },
            )
            .expect("vec hnsw root filter");
        assert_eq!(lex.hits.len(), 1, "engine={engine:?}");
        assert_eq!(vec_exact.hits.len(), 1, "engine={engine:?}");
        assert_eq!(vec_hnsw.hits.len(), 1, "engine={engine:?}");
    }

    // 6. Fusion transitivity + extreme linear scores + non-finite rejection
    let lex_tied = vec![("z".to_owned(), 10.0), ("a".to_owned(), 5.0)];
    let vec_tied = vec![
        ("a".to_owned(), 1.0),
        ("m".to_owned(), 1.0),
        ("z".to_owned(), 1.0),
    ];
    let vec_tied_rev = vec![
        ("z".to_owned(), 1.0),
        ("m".to_owned(), 1.0),
        ("a".to_owned(), 1.0),
    ];
    let linear_cfg = FusionConfig {
        strategy: FusionStrategy::Linear,
        rrf_k: 60.0,
        lexical_weight: 0.0,
        vector_weight: 1.0,
    };
    let r1 = fuse_rankings(&lex_tied, &vec_tied, linear_cfg).expect("tied 1");
    let r2 = fuse_rankings(&lex_tied, &vec_tied_rev, linear_cfg).expect("tied 2");
    let ids1: Vec<&str> = r1.iter().map(|c| c.id.as_str()).collect();
    let ids2: Vec<&str> = r2.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids1, ids2, "tied sort must be deterministic and transitive");
    assert_eq!(ids1, vec!["z", "a", "m"]);

    let extreme_lin = fuse_rankings(
        &[("hi".to_owned(), f64::MAX), ("lo".to_owned(), -f64::MAX)],
        &[],
        FusionConfig {
            strategy: FusionStrategy::Linear,
            rrf_k: 60.0,
            lexical_weight: 1.0,
            vector_weight: 0.0,
        },
    )
    .expect("extreme finite linear");
    assert!(extreme_lin.iter().all(|c| c.score.is_finite()));
    assert_eq!(extreme_lin[0].id, "hi");

    let nan_err = fuse_rankings(
        &[("bad".to_owned(), f64::NAN)],
        &[],
        FusionConfig {
            strategy: FusionStrategy::Linear,
            rrf_k: 60.0,
            lexical_weight: 1.0,
            vector_weight: 0.0,
        },
    )
    .expect_err("reject NaN ranking score");
    assert_eq!(nan_err.code(), "EINVAL");
}

#[test]
fn staging_dim_clear_buffered_writer_lock_readonly_dir_and_hybrid_limit_overflow() {
    for engine in compiled_engines() {
        let dir = tempfile::tempdir().expect("tempdir");
        let index_dir = dir.path().join(format!("lifecycle-{}", engine.as_str()));

        let mut idx = SearchIndex::open(
            &index_dir,
            IndexOptions {
                engine: Some(engine),
                ..IndexOptions::default()
            },
        )
        .expect("open writable");

        // 1. Staging mismatched vector dimensions across separate upserts fails immediately on 2nd call
        idx.upsert(doc("d1", "Doc One", "Alpha beta", &["t"], "/a", 1, vec![1.0, 0.0]))
            .expect("upsert 2d");
        let dim_err = idx
            .upsert(doc("d2", "Doc Two", "Gamma delta", &["t"], "/a", 2, vec![1.0, 0.0, 0.0]))
            .expect_err("staged 3d must fail immediately");
        assert_eq!(dim_err.code(), "ERR_DIMENSION_MISMATCH");

        // 2. clear() immediately after uncommitted upsert clears both committed and buffered docs
        idx.clear().expect("clear with buffered doc");
        assert_eq!(idx.stats().expect("stats").document_count, 0, "engine={engine:?}");
        assert!(idx.get("d1").expect("get d1").is_none(), "engine={engine:?}");

        // Commit a fresh 2D doc
        idx.upsert(doc(
            "live",
            "Live Doc",
            "Searchable body text",
            &["t"],
            "/a",
            10,
            vec![1.0, 0.0],
        ))
        .expect("upsert live");
        idx.commit().expect("commit live");

        // 3. Large hybrid limit (1 << 30) must not wrap candidate_limit u32 to 0
        let big = idx
            .hybrid_search(
                "Searchable",
                &[],
                HybridSearchOptions {
                    limit: Some(1 << 30),
                    ..HybridSearchOptions::default()
                },
            )
            .expect("large hybrid limit");
        assert_eq!(big.hits.len(), 1, "engine={engine:?}");

        // 4. Second concurrent writable open on same directory must be rejected
        assert!(
            SearchIndex::open(
                &index_dir,
                IndexOptions {
                    engine: Some(engine),
                    ..IndexOptions::default()
                },
            )
            .is_err(),
            "engine={engine:?} second writable open must be rejected"
        );

        idx.close().expect("close writer");

        // 5. Read-only open on 0555 directory (and missing Tantivy meta lock) succeeds without writing
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta_lock = index_dir.join(".tantivy-meta.lock");
            if meta_lock.exists() {
                let _ = std::fs::remove_file(&meta_lock);
            }
            let prev_perms = std::fs::metadata(&index_dir).expect("meta").permissions();
            std::fs::set_permissions(&index_dir, std::fs::Permissions::from_mode(0o555)).expect("chmod 555");
            let ro = SearchIndex::open(
                &index_dir,
                IndexOptions {
                    read_only: Some(true),
                    ..IndexOptions::default()
                },
            );
            let res = ro.and_then(|r| r.search("Searchable", SearchOptions::default()));
            // Restore permissions before asserting so tempdir cleanup always succeeds
            std::fs::set_permissions(&index_dir, prev_perms).expect("restore perms");
            let hits = res.expect("read-only search on 0555 directory");
            assert_eq!(hits.hits.len(), 1, "engine={engine:?}");
            assert!(!meta_lock.exists(), "read-only open must not create .tantivy-meta.lock");
        }

        // 6. Crash recovery: vectors.bin.pending matching committed generation is recovered even on read-only open;
        //    stale vectors.bin.pending with wrong generation is ignored cleanly.
        {
            let vec_path = index_dir.join("vectors.bin");
            let pending_path = index_dir.join("vectors.bin.pending");
            std::fs::copy(&vec_path, &pending_path).expect("simulate crash before rename");
            std::fs::remove_file(&vec_path).expect("remove old vectors.bin");
            let ro_recovered = SearchIndex::open(
                &index_dir,
                IndexOptions {
                    read_only: Some(true),
                    ..IndexOptions::default()
                },
            )
            .expect("read-only recovers matching pending vectors");
            assert_eq!(ro_recovered.stats().expect("stats").vector_count, 1, "engine={engine:?}");
            drop(ro_recovered);

            // Reopen writable promotes vectors.bin.pending -> vectors.bin
            let mut rw_recovered =
                SearchIndex::open(&index_dir, IndexOptions::default()).expect("rw recover");
            assert_eq!(rw_recovered.stats().expect("stats").vector_count, 1, "engine={engine:?}");
            assert!(vec_path.is_file(), "pending vectors promoted to vectors.bin");
            assert!(!pending_path.exists(), "pending file consumed after promotion");
            rw_recovered.close().expect("close");
        }

        // 7. Opening existing index directory with a DIFFERENT engine must be rejected before creating files
        let other_engine = match engine {
            SearchEngineKind::MemoryBm25 => None,
            _ => Some(SearchEngineKind::MemoryBm25),
        };
        if let Some(other) = other_engine {
            let mismatch_err = SearchIndex::open(
                &index_dir,
                IndexOptions {
                    engine: Some(other),
                    ..IndexOptions::default()
                },
            )
            .err()
            .expect("must reject mismatched engine");
            assert_eq!(mismatch_err.code(), "EINVAL");
            assert!(
                !index_dir.join("memory_index.json").exists(),
                "must not create second backend file on mismatch"
            );
        }
    }
}

#[test]
fn round2_boolean_precedence_cjk_field_ext_h_stemmer_fusion_and_validation_regressions() {
    use libsearch::{FusionConfig, VectorConfig, fuse_rankings, normalize_facet_path};

    // 1. Backslash in facet path rejected uniformly
    assert_eq!(
        normalize_facet_path(r"/a\b/c")
            .expect_err("reject backslash facet")
            .code(),
        "EINVAL"
    );

    // 2. Subnormal linear fusion preserves exact order (no 0.5 underflow) & f64::MAX overflow rejected
    let delta = f64::from_bits(1);
    let sub = fuse_rankings(
        &[("a".to_owned(), delta), ("b".to_owned(), 0.0)],
        &[("b".to_owned(), 1.0)],
        FusionConfig {
            strategy: FusionStrategy::Linear,
            rrf_k: 60.0,
            lexical_weight: 1.0,
            vector_weight: 0.5,
        },
    )
    .expect("subnormal linear");
    assert_eq!(sub[0].id, "a", "subnormal A=delta must beat B=0 + 0.5*vec");

    assert_eq!(
        fuse_rankings(
            &[("both".to_owned(), 1.0)],
            &[("both".to_owned(), 1.0)],
            FusionConfig {
                strategy: FusionStrategy::Linear,
                rrf_k: 60.0,
                lexical_weight: f64::MAX,
                vector_weight: f64::MAX,
            },
        )
        .expect_err("reject infinite fused score")
        .code(),
        "EINVAL"
    );

    // 3. 64-bit VectorConfig dimension > u32::MAX rejected cleanly
    #[cfg(target_pointer_width = "64")]
    {
        let huge_cfg = VectorConfig {
            dimension: Some(1usize << 32),
            metric: VectorMetric::Cosine,
            normalize: true,
            hnsw_m: 8,
            ef_construction: 32,
            ef_search: 16,
        };
        assert_eq!(huge_cfg.validate().expect_err("reject >u32::MAX dim").code(), "EINVAL");
    }

    // 4. Across all compiled engines: mixed AND/OR precedence, filtered-out required term,
    //    field-qualified single-char CJK (`title:京`), Han Ext H, `this` prefix snippet,
    //    disjoint SQLite gap encoding (`g` / `libsearchcjkgap0`), and oversized ID rejection.
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        // Oversized ID > 65_530 bytes rejected before staging
        let huge_id = "x".repeat(65_531);
        assert_eq!(
            idx.upsert(doc(&huge_id, "t", "b", &[], "/a", 1, vec![1.0, 0.0]))
                .expect_err("reject oversized id")
                .code(),
            "EINVAL"
        );

        idx.upsert_batch(vec![
            doc(
                "alpha-only",
                "Alpha Topic",
                "Only alpha appears here.",
                &["a"],
                "/a",
                1,
                vec![1.0, 0.0],
            ),
            doc(
                "beta-only",
                "Beta Topic",
                "Only beta appears here.",
                &["b"],
                "/b",
                2,
                vec![0.0, 1.0],
            ),
            doc(
                "beta-gamma",
                "Beta Gamma",
                "Both beta and gamma appear together.",
                &["bg"],
                "/bg",
                3,
                vec![0.5, 0.5],
            ),
            doc(
                "cjk-field",
                "北京",
                "这里有 𱍐𱍑 以及 libsearchcjkgap0 和 this 测试。",
                &["cjk"],
                "/cjk",
                4,
                vec![0.2, 0.8],
            ),
            doc("cjk-gap", "分隔", "北京 京市", &["cjk"], "/cjk", 5, vec![0.8, 0.2]),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // `alpha OR beta AND gamma` matches `alpha-only` and `beta-gamma`, NOT `beta-only`
        let mixed = idx
            .search("alpha OR beta AND gamma", SearchOptions::default())
            .expect("mixed boolean");
        let mixed_ids: Vec<&str> = mixed.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(mixed_ids.contains(&"alpha-only"), "engine={engine:?} ids={mixed_ids:?}");
        assert!(mixed_ids.contains(&"beta-gamma"), "engine={engine:?} ids={mixed_ids:?}");
        assert!(!mixed_ids.contains(&"beta-only"), "engine={engine:?} ids={mixed_ids:?}");

        // Filtered-out required term (>128 bytes) must NOT silently match all/other docs
        let overlong = format!("+{} alpha", "a".repeat(140));
        let req_over = idx
            .search(&overlong, SearchOptions::default())
            .expect("overlong must");
        assert!(req_over.hits.is_empty(), "engine={engine:?} hits={:?}", req_over.hits);

        // Field-qualified single-char CJK (`title:京`) recalls `cjk-field` (title="北京"), NOT `cjk-gap` (title="分隔")
        let title_cjk = idx
            .search("title:京", SearchOptions::default())
            .expect("title:京");
        assert_eq!(title_cjk.hits.len(), 1, "engine={engine:?} hits={:?}", title_cjk.hits);
        assert_eq!(title_cjk.hits[0].id, "cjk-field");

        // Han Extension H single-char recall (`𱍑` is second char of `𱍐𱍑`)
        let ext_h = idx.search("𱍑", SearchOptions::default()).expect("ext H cjk");
        assert_eq!(ext_h.hits.len(), 1, "engine={engine:?}");
        assert_eq!(ext_h.hits[0].id, "cjk-field");

        // Searching bare `"g"` must NOT hit the CJK separator gap in `cjk-gap`
        let bare_g = idx.search("g", SearchOptions::default()).expect("bare g");
        assert!(
            !bare_g.hits.iter().any(|h| h.id == "cjk-gap"),
            "engine={engine:?} gap sentinel leaked into search"
        );

        // Literal `libsearchcjkgap0` in document must still be searchable in both Standard & Fuzzy
        let lit = idx
            .search("libsearchcjkgap0", SearchOptions::default())
            .expect("literal token");
        assert_eq!(lit.hits.len(), 1, "engine={engine:?}");
        assert_eq!(lit.hits[0].id, "cjk-field");

        // Prefix search for `"this"` must produce highlighted snippet on ALL engines (including Tantivy Snowball)
        let this_pref = idx
            .search(
                "this",
                SearchOptions {
                    mode: Some(SearchMode::Prefix),
                    ..SearchOptions::default()
                },
            )
            .expect("prefix this");
        assert_eq!(this_pref.hits.len(), 1, "engine={engine:?}");
        assert!(
            this_pref.hits[0]
                .snippet
                .as_ref()
                .is_some_and(|s| !s.highlights.is_empty()),
            "engine={engine:?} prefix snippet missing for `this`"
        );
    }
}

#[test]
fn round3_audit_regression_suite() {
    use libsearch::{FusionConfig, fuse_rankings};

    // 1. Oversized facet category (> 65_530 bytes) rejected before staging on both upsert & upsert_batch.
    let huge_cat = format!("/{}", "c".repeat(65_531));
    {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(SearchEngineKind::MemoryBm25),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        assert_eq!(
            idx.upsert(doc("big-cat", "t", "b", &[], &huge_cat, 1, vec![1.0, 0.0]))
                .expect_err("reject oversized category")
                .code(),
            "EINVAL"
        );
        assert_eq!(
            idx.upsert_batch(vec![doc("big-cat-2", "t", "b", &[], &huge_cat, 1, vec![1.0, 0.0])])
                .expect_err("reject oversized category in batch")
                .code(),
            "EINVAL"
        );
    }

    // 2. Cosine similarity for normalized [1, 1, 2] clamped to <= 1.0 (never > 1.0 or negative HNSW distance).
    {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(SearchEngineKind::MemoryBm25),
            vector_metric: Some(VectorMetric::Cosine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert(doc("cos", "Cosine", "unit vector", &[], "/v", 1, vec![1.0, 1.0, 2.0]))
            .expect("upsert");
        idx.commit().expect("commit");
        for mode in [VectorSearchMode::Exact, VectorSearchMode::Hnsw] {
            let res = idx
                .vector_search(
                    &[1.0, 1.0, 2.0],
                    VectorSearchOptions {
                        mode: Some(mode),
                        ..VectorSearchOptions::default()
                    },
                )
                .expect("vector search");
            assert_eq!(res.hits.len(), 1);
            assert!(
                res.hits[0].score <= 1.0 && res.hits[0].score >= -1.0,
                "mode={mode:?} cosine score out of [-1, 1]: {}",
                res.hits[0].score
            );
        }
    }

    // 3. Linear fusion ignores duplicate trailing scores when computing min-max normalization bounds.
    {
        let lex_with_dup = vec![
            ("a".to_owned(), 10.0),
            ("b".to_owned(), 9.0),
            ("a".to_owned(), 0.0),
        ];
        let lex_no_dup = vec![("a".to_owned(), 10.0), ("b".to_owned(), 9.0)];
        let vec_list = vec![("b".to_owned(), 2.0), ("c".to_owned(), 1.0)];
        let cfg = FusionConfig {
            strategy: FusionStrategy::Linear,
            rrf_k: 60.0,
            lexical_weight: 1.0,
            vector_weight: 0.2,
        };
        let fused_dup = fuse_rankings(&lex_with_dup, &vec_list, cfg).expect("fused dup");
        let fused_clean = fuse_rankings(&lex_no_dup, &vec_list, cfg).expect("fused clean");
        assert_eq!(fused_dup[0].id, "a");
        assert_eq!(fused_clean[0].id, "a");
        assert!((fused_dup[0].score - fused_clean[0].score).abs() < 1e-12);
    }

    // 4. Vector publish failure blocks mixed-generation reads until commit() retries and completes,
    //    missing `vectors.bin` for gen > 0 fails as ECORRUPT, and `stats()` rejects replaced symlink root.
    for engine in compiled_engines() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut idx = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(engine),
                ..IndexOptions::default()
            },
        )
        .expect("open");
        idx.upsert(doc("v1", "Init", "First committed doc", &[], "/a", 1, vec![1.0, 0.0]))
            .expect("upsert v1");
        idx.commit().expect("commit v1");

        // Replace `vectors.bin` with a directory so rename fails during publish.
        let vec_path = dir.path().join("vectors.bin");
        std::fs::remove_file(&vec_path).expect("remove vec");
        std::fs::create_dir(&vec_path).expect("create blocking dir");

        idx.upsert(doc("v2", "Second", "Unpublished vectors", &[], "/a", 2, vec![0.0, 1.0]))
            .expect("upsert v2");
        assert!(idx.commit().is_err(), "engine={engine:?} commit must fail when rename blocked");

        // Reads MUST be blocked until pending publish is completed (no mixed-generation reads).
        assert!(idx.get("v2").is_err(), "engine={engine:?} get must fail while publish pending");
        assert!(
            idx.search("Second", SearchOptions::default()).is_err(),
            "engine={engine:?} search must fail while publish pending"
        );

        // Unblock `vectors.bin` and retry commit; pending publish completes and v2 has its vector.
        std::fs::remove_dir(&vec_path).expect("remove blocking dir");
        idx.commit().expect("retry publish");
        let v2 = idx.get("v2").expect("get v2").expect("v2 exists");
        assert!(v2.has_vector, "engine={engine:?} v2 vector must be published");
        idx.close().expect("close");

        // Deleting `vectors.bin` on a committed gen > 0 index MUST fail open with ECORRUPT.
        std::fs::remove_file(&vec_path).expect("remove vectors.bin");
        let missing_err = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(engine),
                ..IndexOptions::default()
            },
        )
        .err()
        .expect("missing vectors.bin on gen > 0 must fail");
        assert_eq!(missing_err.code(), "ERR_INDEX_CORRUPT", "engine={engine:?}");
    }

    // 5. Long-lived SQLite read-only handle must NOT block concurrent writer commits,
    //    and Kangxi Radicals U+2F00 / U+2F01 must remain distinct in SQLite FTS5.
    #[cfg(feature = "sqlite-fts5")]
    {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut writer = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::SqliteFts5),
                ..IndexOptions::default()
            },
        )
        .expect("open writer");
        writer
            .upsert_batch(vec![
                doc("rad1", "部首一", "⼀", &[], "/r", 1, vec![1.0, 0.0]),
                doc("rad2", "部首二", "⼁", &[], "/r", 2, vec![0.0, 1.0]),
            ])
            .expect("upsert radicals");
        writer.commit().expect("commit gen 1");

        // Hold a long-lived read-only handle open and execute queries on it.
        let reader = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::SqliteFts5),
                read_only: Some(true),
                ..IndexOptions::default()
            },
        )
        .expect("open readonly");
        let r1 = reader
            .search("⼀", SearchOptions::default())
            .expect("search U+2F00");
        assert_eq!(r1.hits.len(), 1, "U+2F00 must not collide with U+2F01: {:?}", r1.hits);
        assert_eq!(r1.hits[0].id, "rad1");

        // Writer MUST commit gen 2 immediately without SQLITE_BUSY while `reader` is still alive.
        writer
            .upsert(doc("rad3", "New", "committed while reader alive", &[], "/r", 3, vec![0.5, 0.5]))
            .expect("upsert rad3");
        writer
            .commit()
            .expect("writer commit succeeds while reader is open");
        assert!(writer.get("rad3").expect("writer get").is_some());
        // Reader remains pinned to gen 1 snapshot.
        assert!(reader.get("rad3").expect("reader get").is_none());
    }

    // 6. Query parsing, Tantivy Snowball single-CJK, and field-scoped snippets across ALL engines.
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");
        idx.upsert_batch(vec![
            doc("a-doc", "Alpha", "only alpha here", &[], "/q", 1, vec![1.0, 0.0]),
            doc("b-doc", "Beta", "only beta here", &[], "/q", 2, vec![0.0, 1.0]),
            doc("this-cjk", "Title", "this 北京 example", &[], "/q", 3, vec![0.5, 0.5]),
            doc("scope-cjk", "北京", "京都旅游指南", &[], "/q", 4, vec![0.2, 0.8]),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        let overlong = "a".repeat(140);
        // `alpha OR <overlong> AND beta` must keep `alpha` intact and drop the unsatisfiable AND branch.
        let or_and = idx
            .search(&format!("alpha OR {overlong} AND beta"), SearchOptions::default())
            .expect("alpha OR overlong AND beta");
        let ids: Vec<&str> = or_and.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, vec!["a-doc"], "engine={engine:?} ids={ids:?}");

        // `<overlong> AND beta` must be unsatisfiable (empty), NOT match `b-doc`.
        let and_unsat = idx
            .search(&format!("{overlong} AND beta"), SearchOptions::default())
            .expect("overlong AND beta");
        assert!(and_unsat.hits.is_empty(), "engine={engine:?} hits={:?}", and_unsat.hits);

        // `+this AND 京` must match `this-cjk` on ALL engines (including Tantivy Snowball).
        let this_and_cjk = idx
            .search("+this AND 京", SearchOptions::default())
            .expect("+this AND 京");
        assert_eq!(this_and_cjk.hits.len(), 1, "engine={engine:?}");
        assert_eq!(this_and_cjk.hits[0].id, "this-cjk");

        // `title:京` snippet MUST highlight `title` ("北京"), NEVER unqueried `body` ("京都旅游指南").
        let scoped = idx
            .search("title:京", SearchOptions::default())
            .expect("title:京 scoped snippet");
        assert_eq!(scoped.hits.len(), 1, "engine={engine:?}");
        assert_eq!(scoped.hits[0].id, "scope-cjk");
        let snip = scoped.hits[0].snippet.as_ref().expect("snippet present");
        assert!(
            snip.fragment.contains("北京") && !snip.fragment.contains("京都"),
            "engine={engine:?} snippet leaked body field: {:?}",
            snip
        );
    }

    // 7. `stats()` rejects root directory replaced by symlink after open (Unix).
    #[cfg(unix)]
    {
        let outer = tempfile::tempdir().expect("outer");
        let target = tempfile::tempdir().expect("target");
        std::fs::write(target.path().join("secret.txt"), "secret-data").expect("write target");
        let idx_dir = outer.path().join("idx");
        let mut idx = SearchIndex::open(
            &idx_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                ..IndexOptions::default()
            },
        )
        .expect("open");
        idx.upsert(doc("s1", "S", "B", &[], "/s", 1, vec![1.0, 0.0]))
            .expect("upsert");
        idx.commit().expect("commit");
        std::fs::remove_dir_all(&idx_dir).expect("remove real dir");
        std::os::unix::fs::symlink(target.path(), &idx_dir).expect("symlink root");
        let err = idx.stats().expect_err("stats must reject symlinked root");
        assert_eq!(err.code(), "ERR_ACCESS_DENIED");
    }

    // 8. Remote Qdrant Euclid `score_threshold` inversion & Meilisearch private-use char preservation.
    #[cfg(feature = "remote")]
    {
        use libsearch::{
            MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions, QdrantClient, QdrantConfig,
            QdrantPoint, QdrantSearchOptions,
        };

        let qdrant_url = remote_http_integration::spawn_qdrant_server("r3-qdrant-key");
        let qdrant = QdrantClient::new(QdrantConfig {
            base_url: qdrant_url,
            api_key: Some("r3-qdrant-key".to_owned()),
            collection: "docs".to_owned(),
            metric: Some(VectorMetric::L2),
            timeout_ms: Some(5_000),
        })
        .expect("qdrant");
        qdrant
            .ensure_collection(3, VectorMetric::L2)
            .expect("ensure euclid");
        qdrant
            .upsert_points(&[
                QdrantPoint {
                    id: "10".to_owned(),
                    vector: vec![1.0, 0.0, 0.0], // dist 1.0 from [0,0,0] -> similarity 0.5
                    title: Some("Near".to_owned()),
                    body: Some("dist 1".to_owned()),
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
                QdrantPoint {
                    id: "20".to_owned(),
                    vector: vec![4.0, 0.0, 0.0], // dist 4.0 from [0,0,0] -> similarity 0.2
                    title: Some("Far".to_owned()),
                    body: Some("dist 4".to_owned()),
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
            ])
            .expect("upsert points");

        let res = qdrant
            .search(
                &[0.0, 0.0, 0.0],
                QdrantSearchOptions {
                    top_k: Some(10),
                    score_threshold: Some(0.4), // max dist = (1/0.4) - 1 = 1.5 -> includes id "10", excludes "20"
                    ..QdrantSearchOptions::default()
                },
            )
            .expect("euclid threshold search");
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].id, "10");
        assert!((res.hits[0].score - 0.5).abs() < 1e-6);

        // Threshold > 1.0 for L2 similarity is impossible -> returns empty cleanly.
        let empty = qdrant
            .search(
                &[0.0, 0.0, 0.0],
                QdrantSearchOptions {
                    top_k: Some(10),
                    score_threshold: Some(1.5),
                    ..QdrantSearchOptions::default()
                },
            )
            .expect("euclid impossible threshold");
        assert!(empty.hits.is_empty());

        // Meilisearch literal U+E000 / U+E001 preservation with and without highlighting.
        let meili_url = remote_http_integration::spawn_meilisearch_server("r3-meili-key");
        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("r3-meili-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili");
        let pua_body = "\u{E000}literal\u{E001} Rust search <ok>";
        meili
            .upsert_documents(&[doc("pua-1", "PUA", pua_body, &[], "/p", 1, vec![1.0, 0.0])])
            .expect("upsert pua");

        // Without `attributes_to_highlight` or `attributes_to_crop`, snippet is None.
        let plain = meili
            .search("Rust", MeilisearchSearchOptions::default())
            .expect("meili plain");
        assert_eq!(plain.hits.len(), 1);
        assert!(plain.hits[0].snippet.is_none());

        // With `attributes_to_crop` ONLY (no highlight), returns unhighlighted cropped snippet
        // preserving literal U+E000 / U+E001 verbatim without parsing them as highlight tags.
        let no_hl = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_crop: Some(vec!["body".to_owned()]),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("meili crop only");
        assert_eq!(no_hl.hits.len(), 1);
        let crop_snip = no_hl.hits[0].snippet.as_ref().expect("crop-only snippet");
        assert!(crop_snip.highlights.is_empty());
        assert_eq!(crop_snip.fragment, pua_body);

        // With `attributes_to_highlight`, `_matchesPosition` highlights `Rust` while preserving U+E000/U+E001!
        let with_hl = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_highlight: Some(vec!["body".to_owned()]),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("meili with highlight");
        assert_eq!(with_hl.hits.len(), 1);
        let snip = with_hl.hits[0].snippet.as_ref().expect("highlight snippet");
        assert_eq!(snip.fragment, pua_body);
        assert_eq!(snip.highlights.len(), 1);
        assert_eq!(snip.highlights[0].text, "Rust");
        assert!(
            snip.html
                .contains("\u{E000}literal\u{E001} <b>Rust</b> search &lt;ok&gt;")
        );
    }
}

#[test]
fn round4_audit_regression_suite() {
    // 1. Tantivy `.managed.json` out-of-root entry must be rejected on open and NEVER delete outside files.
    #[cfg(feature = "tantivy")]
    {
        let outer = tempfile::tempdir().expect("outer");
        let idx_dir = outer.path().join("idx");
        let victim = outer.path().join("victim.txt");
        std::fs::write(&victim, "must survive").expect("write victim");

        {
            let mut idx = SearchIndex::open(
                &idx_dir,
                IndexOptions {
                    engine: Some(SearchEngineKind::Tantivy),
                    ..IndexOptions::default()
                },
            )
            .expect("create tantivy");
            idx.upsert(doc("t1", "Hello", "world", &[], "/t", 1, vec![1.0, 0.0]))
                .expect("upsert");
            idx.commit().expect("commit");
        }

        // Inject `../victim.txt` into `.managed.json`.
        let managed_path = idx_dir.join(".managed.json");
        let mut entries: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(&managed_path).expect("read managed"))
                .expect("parse managed");
        entries.push("../victim.txt".to_owned());
        std::fs::write(&managed_path, serde_json::to_string(&entries).expect("ser"))
            .expect("write crafted managed");

        let err = SearchIndex::open(
            &idx_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::Tantivy),
                ..IndexOptions::default()
            },
        )
        .err()
        .expect("crafted .managed.json must be rejected");
        assert_eq!(err.code(), "ERR_ACCESS_DENIED");
        assert!(victim.is_file(), "victim file outside index root must remain intact");
    }

    // 2. Old writer handle A must NOT overwrite a new index B created at the same path after A's dir moved.
    #[cfg(unix)]
    {
        let outer = tempfile::tempdir().expect("outer");
        let active = outer.path().join("active");
        let moved = outer.path().join("moved");

        let mut idx_a = SearchIndex::open(
            &active,
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                ..IndexOptions::default()
            },
        )
        .expect("open A");
        idx_a
            .upsert(doc("from-a", "A", "initial A", &[], "/a", 1, vec![1.0, 0.0]))
            .expect("upsert A");
        idx_a.commit().expect("commit A");

        std::fs::rename(&active, &moved).expect("move A dir");

        let mut idx_b = SearchIndex::open(
            &active,
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                ..IndexOptions::default()
            },
        )
        .expect("open B");
        idx_b
            .upsert(doc("from-b", "B", "committed B", &[], "/b", 2, vec![0.0, 1.0]))
            .expect("upsert B");
        idx_b.commit().expect("commit B");

        idx_a
            .upsert(doc("clobber", "Clobber", "stale writer", &[], "/a", 3, vec![1.0, 0.0]))
            .expect("stage on A");
        assert!(idx_a.commit().is_err(), "stale writer A must fail commit after dir replacement");

        assert!(idx_b.get("from-b").expect("get B").is_some());
        assert!(idx_b.get("clobber").expect("get clobber").is_none());
        idx_b.close().expect("close B");

        let reopened_b = SearchIndex::open(
            &active,
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                read_only: Some(true),
                ..IndexOptions::default()
            },
        )
        .expect("reopen B");
        assert!(reopened_b.get("from-b").expect("reopen get B").is_some());
        assert!(reopened_b.get("clobber").expect("reopen get clobber").is_none());
    }

    // 3. SQLite directory name starting with `file:` must NOT be parsed as a SQLite URI (Unix).
    #[cfg(all(feature = "sqlite-fts5", unix))]
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        let plain_dir = tmp.path().join("idx_uri_test");
        let file_prefixed = tmp.path().join("file:idx_uri_test");
        std::fs::create_dir_all(&plain_dir).expect("create plain");
        std::fs::create_dir_all(&file_prefixed).expect("create file: dir");

        let mut plain = SearchIndex::open(
            &plain_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::SqliteFts5),
                ..IndexOptions::default()
            },
        )
        .expect("open plain");
        plain
            .upsert(doc("plain-doc", "Plain", "inside plain dir", &[], "/p", 1, vec![1.0, 0.0]))
            .expect("upsert plain");
        plain.commit().expect("commit plain");

        let mut prefixed = SearchIndex::open(
            &file_prefixed,
            IndexOptions {
                engine: Some(SearchEngineKind::SqliteFts5),
                ..IndexOptions::default()
            },
        )
        .expect("open file: dir");
        prefixed
            .upsert(doc("uri-doc", "Uri", "inside file: dir", &[], "/u", 2, vec![0.0, 1.0]))
            .expect("upsert uri");
        prefixed.commit().expect("commit uri");

        assert!(file_prefixed.join("fts5.sqlite3").is_file());
        assert!(plain.get("uri-doc").expect("plain isolation").is_none());
        assert!(prefixed.get("plain-doc").expect("prefixed isolation").is_none());
    }

    // 4. Across ALL compiled engines:
    //    - `alpha AND +beta` requires BOTH `alpha` and `beta`
    //    - `京 AND (alpha OR beta)` preserves parenthesis grouping (excludes bare `beta`)
    //    - Non-empty unindexable `🚀` returns 0 hits in Phrase, Prefix, and Fuzzy modes
    //    - Strict CJK phrase `"北京 京市"` matches separated `"北京 京市"`, excludes contiguous `"北京京市"`
    //    - Phrase snippet on `(title="alpha beta", body="beta alpha")` highlights `title`, not reversed `body`
    //    - Out-of-range query boost `title:alpha^1e40` is rejected with EINVAL
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        idx.upsert_batch(vec![
            doc("both-ab", "AB", "alpha and beta together", &[], "/q", 1, vec![1.0, 0.0]),
            doc("beta-only", "B", "only beta without first", &[], "/q", 2, vec![0.0, 1.0]),
            doc("cjk-beta", "CjkBeta", "北京 beta 例子", &[], "/q", 3, vec![0.5, 0.5]),
            doc("cjk-sep", "Sep", "北京 京市 路线", &[], "/q", 4, vec![0.2, 0.8]),
            doc("cjk-contig", "Contig", "北京京市 路线", &[], "/q", 5, vec![0.8, 0.2]),
            doc(
                "phrase-order",
                "alpha beta",
                "beta alpha reversed",
                &[],
                "/q",
                6,
                vec![0.3, 0.7],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        let and_plus = idx
            .search("alpha AND +beta", SearchOptions::default())
            .expect("alpha AND +beta");
        let and_plus_ids: Vec<&str> = and_plus.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(and_plus_ids.contains(&"both-ab"), "engine={engine:?} ids={and_plus_ids:?}");
        assert!(!and_plus_ids.contains(&"beta-only"), "engine={engine:?} ids={and_plus_ids:?}");

        let paren_cjk = idx
            .search("京 AND (alpha OR beta)", SearchOptions::default())
            .expect("paren cjk");
        let paren_ids: Vec<&str> = paren_cjk.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(paren_ids, vec!["cjk-beta"], "engine={engine:?} ids={paren_ids:?}");

        for mode in [SearchMode::Phrase, SearchMode::Prefix, SearchMode::Fuzzy] {
            let empty_res = idx
                .search(
                    "🚀",
                    SearchOptions {
                        mode: Some(mode),
                        ..SearchOptions::default()
                    },
                )
                .expect("emoji query");
            assert!(
                empty_res.hits.is_empty(),
                "engine={engine:?} mode={mode:?} returned match-all for 🚀: {:?}",
                empty_res.hits
            );
        }

        let sep_phrase = idx
            .search(
                "北京 京市",
                SearchOptions {
                    mode: Some(SearchMode::Phrase),
                    ..SearchOptions::default()
                },
            )
            .expect("cjk sep phrase");
        let sep_ids: Vec<&str> = sep_phrase.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(sep_ids, vec!["cjk-sep"], "engine={engine:?} ids={sep_ids:?}");

        let std_sep_phrase = idx
            .search("\"北京 京市\"", SearchOptions::default())
            .expect("standard quoted cjk sep phrase");
        let std_sep_ids: Vec<&str> = std_sep_phrase.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(std_sep_ids, vec!["cjk-sep"], "engine={engine:?} ids={std_sep_ids:?}");

        for (q, mode) in [
            ("alpha beta", SearchMode::Phrase),
            ("\"alpha beta\"", SearchMode::Standard),
        ] {
            let phrase_res = idx
                .search(
                    q,
                    SearchOptions {
                        mode: Some(mode),
                        ..SearchOptions::default()
                    },
                )
                .expect("phrase snippet");
            assert_eq!(phrase_res.hits.len(), 1, "engine={engine:?} mode={mode:?}");
            assert_eq!(phrase_res.hits[0].id, "phrase-order");
            let snip = phrase_res.hits[0]
                .snippet
                .as_ref()
                .expect("phrase snippet present");
            assert_eq!(
                snip.fragment, "alpha beta",
                "engine={engine:?} mode={mode:?} highlighted wrong field: {:?}",
                snip
            );
        }

        if engine == SearchEngineKind::Tantivy {
            let boost_q = format!("title:alpha^1{}", "0".repeat(40));
            let err = idx
                .search(&boost_q, SearchOptions::default())
                .expect_err("extreme boost must be rejected");
            assert_eq!(err.code(), "EINVAL");
        }
    }

    // 5. Remote Qdrant Euclid L2 `1/(1+d^2)` scale + threshold inversion & Meilisearch per-field crop.
    #[cfg(feature = "remote")]
    {
        use libsearch::{
            MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions, QdrantClient, QdrantConfig,
            QdrantPoint, QdrantSearchOptions,
        };

        let qdrant_url = remote_http_integration::spawn_qdrant_server("r4-qdrant-key");
        let qdrant = QdrantClient::new(QdrantConfig {
            base_url: qdrant_url,
            api_key: Some("r4-qdrant-key".to_owned()),
            collection: "docs".to_owned(),
            metric: Some(VectorMetric::L2),
            timeout_ms: Some(5_000),
        })
        .expect("qdrant");
        qdrant
            .ensure_collection(3, VectorMetric::L2)
            .expect("ensure euclid");
        qdrant
            .upsert_points(&[
                QdrantPoint {
                    id: "1".to_owned(),
                    vector: vec![1.0, 0.0, 0.0], // d=1 -> 1/(1+1)=0.5
                    title: Some("D1".to_owned()),
                    body: None,
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
                QdrantPoint {
                    id: "2".to_owned(),
                    vector: vec![2.0, 0.0, 0.0], // d=2 -> 1/(1+4)=0.2
                    title: Some("D2".to_owned()),
                    body: None,
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
            ])
            .expect("upsert points");

        // Public threshold 0.25 -> max Euclid distance sqrt(3) ≈ 1.732 -> excludes d=2 (sim=0.2)!
        let res = qdrant
            .search(
                &[0.0, 0.0, 0.0],
                QdrantSearchOptions {
                    top_k: Some(10),
                    score_threshold: Some(0.25),
                    ..QdrantSearchOptions::default()
                },
            )
            .expect("euclid L2 threshold");
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].id, "1");
        assert!((res.hits[0].score - 0.5).abs() < 1e-6);

        let all = qdrant
            .search(&[0.0, 0.0, 0.0], QdrantSearchOptions::default())
            .expect("euclid all");
        assert_eq!(all.hits.len(), 2);
        assert!((all.hits[1].score - 0.2).abs() < 1e-6);

        // Meilisearch `attributes_to_crop: ["title"]` must NOT crop highlighted `body`.
        let meili_url = remote_http_integration::spawn_meilisearch_server("r4-meili-key");
        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("r4-meili-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili");
        let long_body = "This is a fairly long body containing Rust and plenty of surrounding context words.";
        meili
            .upsert_documents(&[doc(
                "crop-1",
                "Long Title Here",
                long_body,
                &[],
                "/c",
                1,
                vec![1.0, 0.0],
            )])
            .expect("upsert crop-1");

        let title_crop_only = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_highlight: Some(vec!["body".to_owned()]),
                    attributes_to_crop: Some(vec!["title".to_owned()]),
                    crop_length: Some(1),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("title crop only");
        let body_snip = title_crop_only.hits[0].snippet.as_ref().expect("body snippet");
        assert_eq!(
            body_snip.fragment, long_body,
            "body must NOT be cropped when only title is in attributes_to_crop"
        );

        let body_crop = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_highlight: Some(vec!["body".to_owned()]),
                    attributes_to_crop: Some(vec!["body".to_owned()]),
                    crop_length: Some(1),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("body crop");
        let cropped_snip = body_crop.hits[0].snippet.as_ref().expect("cropped body snippet");
        assert_eq!(cropped_snip.fragment, "Rust");
    }
}

#[test]
fn round5_audit_regression_suite() {
    // 1. Tantivy `.managed.json` listing `vectors.bin` / `vectors.bin.pending` must be rejected
    //    on open and never deleted by GC; `clear()` rollback failure must poison cleanly without panic;
    //    old Tantivy handle cannot write segments into a replaced directory during `upsert()`.
    #[cfg(feature = "tantivy")]
    {
        let outer = tempfile::tempdir().expect("outer");
        let idx_dir = outer.path().join("idx");
        {
            let mut idx = SearchIndex::open(
                &idx_dir,
                IndexOptions {
                    engine: Some(SearchEngineKind::Tantivy),
                    ..IndexOptions::default()
                },
            )
            .expect("create tantivy");
            idx.upsert(doc("t1", "T1", "body", &[], "/t", 1, vec![1.0, 0.0]))
                .expect("upsert");
            idx.commit().expect("commit");
        }
        assert!(idx_dir.join("vectors.bin").is_file());

        // Inject `vectors.bin` into `.managed.json`.
        let managed_path = idx_dir.join(".managed.json");
        let orig_managed = std::fs::read_to_string(&managed_path).expect("read managed");
        let mut entries: Vec<String> = serde_json::from_str(&orig_managed).expect("parse managed");
        entries.push("vectors.bin".to_owned());
        std::fs::write(&managed_path, serde_json::to_string(&entries).expect("ser"))
            .expect("write crafted managed");

        let err = SearchIndex::open(
            &idx_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::Tantivy),
                ..IndexOptions::default()
            },
        )
        .err()
        .expect(".managed.json listing vectors.bin must be rejected");
        assert_eq!(err.code(), "ERR_ACCESS_DENIED");
        assert!(idx_dir.join("vectors.bin").is_file(), "vectors.bin must survive");

        // Restore `.managed.json` and verify `clear()` rollback failure poisons instead of panicking.
        std::fs::write(&managed_path, orig_managed).expect("restore managed");
        let mut idx = SearchIndex::open(
            &idx_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::Tantivy),
                ..IndexOptions::default()
            },
        )
        .expect("reopen tantivy");
        let meta = idx_dir.join("meta.json");
        let meta_bak = outer.path().join("meta.json.bak");
        std::fs::rename(&meta, &meta_bak).expect("move meta.json away");
        assert!(idx.clear().is_err(), "clear must fail when meta.json is missing");
        std::fs::rename(&meta_bak, &meta).expect("restore meta.json");
        // Second `clear()` must return Err (poisoned), NEVER panic inside Tantivy!
        assert!(idx.clear().is_err(), "second clear on poisoned writer must return Err cleanly");
        idx.close().expect("close poisoned");

        // Old Tantivy handle A must not write segment files into replaced directory B at same path.
        #[cfg(unix)]
        {
            let active = outer.path().join("t_active");
            let moved = outer.path().join("t_moved");
            let mut idx_a = SearchIndex::open(
                &active,
                IndexOptions {
                    engine: Some(SearchEngineKind::Tantivy),
                    ..IndexOptions::default()
                },
            )
            .expect("open A");
            idx_a
                .upsert(doc("a1", "A1", "from A", &[], "/a", 1, vec![1.0, 0.0]))
                .expect("upsert A");
            idx_a.commit().expect("commit A");

            std::fs::rename(&active, &moved).expect("move A");
            let mut idx_b = SearchIndex::open(
                &active,
                IndexOptions {
                    engine: Some(SearchEngineKind::Tantivy),
                    ..IndexOptions::default()
                },
            )
            .expect("open B");
            idx_b
                .upsert(doc("b1", "B1", "from B", &[], "/b", 2, vec![0.0, 1.0]))
                .expect("upsert B");
            idx_b.commit().expect("commit B");
            let b_files_before: std::collections::BTreeSet<String> = std::fs::read_dir(&active)
                .expect("ls B")
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();

            // Even calling `upsert` + `commit` on stale A must NOT pollute B or clobber B.
            let _ = idx_a.upsert(doc("a2", "A2", "stale", &[], "/a", 3, vec![1.0, 0.0]));
            assert!(idx_a.commit().is_err(), "stale Tantivy A commit must fail");
            let b_files_after: std::collections::BTreeSet<String> = std::fs::read_dir(&active)
                .expect("ls B after")
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            assert_eq!(b_files_before, b_files_after, "stale Tantivy A must not write files into B");
            assert!(idx_b.get("b1").expect("B intact").is_some());
        }
    }

    // 2. Across ALL compiled engines:
    //    - `京 AND title:alpha^2` preserves boost instead of treating `^2` as phrase `"alpha 2"`
    //    - `title:(京 OR alpha)` and `title:("alpha beta" OR "gamma delta")` propagate field scope
    //      for BOTH search AND snippet highlighting
    //    - `京 AND (alpha AND -beta)` evaluates inner negation accurately
    //    - Overlong filtered word (`北京 <140 a's> 京市`) is NOT mistaken for a CJK separator gap
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        let long_word = "a".repeat(140);
        idx.upsert_batch(vec![
            doc("boost-doc", "alpha", "北京 介绍", &[], "/q", 1, vec![1.0, 0.0]),
            doc("body-only-cjk", "other", "北京 only in body", &[], "/q", 2, vec![0.0, 1.0]),
            doc(
                "title-phrase",
                "alpha beta",
                "unrelated prefix alpha beta in body too",
                &[],
                "/q",
                3,
                vec![0.5, 0.5],
            ),
            doc("neg-keep", "K", "北京 alpha 保留", &[], "/q", 4, vec![0.2, 0.8]),
            doc("neg-drop", "D", "北京 alpha beta 排除", &[], "/q", 5, vec![0.8, 0.2]),
            doc("real-cjk-sep", "Sep", "北京 京市 路线", &[], "/q", 6, vec![0.3, 0.7]),
            doc(
                "filtered-hole",
                "Hole",
                &format!("北京 {long_word} 京市"),
                &[],
                "/q",
                7,
                vec![0.7, 0.3],
            ),
            doc(
                "title-sep-body-hole",
                "北京 京市",
                &format!("北京 {long_word} 京市"),
                &[],
                "/q",
                8,
                vec![0.4, 0.6],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // `京 AND title:alpha^2` must match `boost-doc` (title="alpha", body="北京 介绍").
        let boosted = idx
            .search("京 AND title:alpha^2", SearchOptions::default())
            .expect("boosted cjk");
        let boosted_ids: Vec<&str> = boosted.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(boosted_ids, vec!["boost-doc"], "engine={engine:?} ids={boosted_ids:?}");

        // `title:(京 OR alpha)` must NOT match `body-only-cjk` (which only has 北京 in body).
        let scoped_group = idx
            .search("title:(京 OR alpha)", SearchOptions::default())
            .expect("title:(京 OR alpha)");
        let scoped_ids: Vec<&str> = scoped_group.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(scoped_ids.contains(&"boost-doc"), "engine={engine:?} ids={scoped_ids:?}");
        assert!(!scoped_ids.contains(&"body-only-cjk"), "engine={engine:?} ids={scoped_ids:?}");

        // `title:("alpha beta" OR "gamma delta")` must highlight `title` ("alpha beta"), NOT `body`.
        let scoped_phrase = idx
            .search("title:(\"alpha beta\" OR \"gamma delta\")", SearchOptions::default())
            .expect("scoped group phrase");
        assert_eq!(scoped_phrase.hits.len(), 1, "engine={engine:?}");
        let sp_snip = scoped_phrase.hits[0].snippet.as_ref().expect("snippet");
        assert_eq!(
            sp_snip.fragment, "alpha beta",
            "engine={engine:?} highlighted body instead of title: {:?}",
            sp_snip
        );

        // `京 AND (alpha AND -beta)` must include `neg-keep` and exclude `neg-drop`.
        let inner_neg = idx
            .search("京 AND (alpha AND -beta)", SearchOptions::default())
            .expect("inner neg");
        let neg_ids: Vec<&str> = inner_neg.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(neg_ids.contains(&"neg-keep"), "engine={engine:?} ids={neg_ids:?}");
        assert!(!neg_ids.contains(&"neg-drop"), "engine={engine:?} ids={neg_ids:?}");

        // Strict phrase `"北京 京市"` must match `real-cjk-sep` and `title-sep-body-hole`,
        // MUST NOT match `filtered-hole`, and `title-sep-body-hole` snippet must come from `title`.
        for (q, mode) in [
            ("北京 京市", SearchMode::Phrase),
            ("\"北京 京市\"", SearchMode::Standard),
        ] {
            let res = idx
                .search(
                    q,
                    SearchOptions {
                        mode: Some(mode),
                        ..SearchOptions::default()
                    },
                )
                .expect("cjk filtered hole phrase");
            let ids: Vec<&str> = res.hits.iter().map(|h| h.id.as_str()).collect();
            assert!(ids.contains(&"real-cjk-sep"), "engine={engine:?} mode={mode:?} ids={ids:?}");
            assert!(
                ids.contains(&"title-sep-body-hole"),
                "engine={engine:?} mode={mode:?} ids={ids:?}"
            );
            assert!(
                !ids.contains(&"filtered-hole"),
                "engine={engine:?} mode={mode:?} false-matched filtered overlong word: {ids:?}"
            );
            let hole_hit = res
                .hits
                .iter()
                .find(|h| h.id == "title-sep-body-hole")
                .expect("title-sep-body-hole hit");
            let hole_snip = hole_hit.snippet.as_ref().expect("snippet");
            assert_eq!(
                hole_snip.fragment, "北京 京市",
                "engine={engine:?} mode={mode:?} highlighted body overlong hole instead of title: {:?}",
                hole_snip
            );
        }
    }

    // 3. Remote Qdrant 409 validation + strict-`<` exact boundary threshold, and Meilisearch word cropping.
    #[cfg(feature = "remote")]
    {
        use libsearch::{
            MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions, QdrantClient, QdrantConfig,
            QdrantPoint, QdrantSearchOptions,
        };

        let qdrant_url = remote_http_integration::spawn_qdrant_server("r5-qdrant-key");
        let qdrant = QdrantClient::new(QdrantConfig {
            base_url: qdrant_url,
            api_key: Some("r5-qdrant-key".to_owned()),
            collection: "docs".to_owned(),
            metric: None,
            timeout_ms: Some(5_000),
        })
        .expect("qdrant");
        // Create 3-dim Euclid collection.
        assert!(
            qdrant
                .ensure_collection(3, VectorMetric::L2)
                .expect("create euclid")
        );
        // Calling ensure_collection again with SAME (3, L2) receives 409 -> verifies -> Ok(true).
        assert!(
            qdrant
                .ensure_collection(3, VectorMetric::L2)
                .expect("409 matching spec succeeds")
        );
        // Calling ensure_collection with MISMATCHED metric or dimension receives 409 -> MUST fail!
        assert!(
            qdrant.ensure_collection(3, VectorMetric::Cosine).is_err(),
            "409 mismatched metric must fail"
        );
        assert!(
            qdrant.ensure_collection(8, VectorMetric::L2).is_err(),
            "409 mismatched dimension must fail"
        );

        qdrant
            .upsert_points(&[
                QdrantPoint {
                    id: "1".to_owned(),
                    vector: vec![1.0, 0.0, 0.0], // exact d=1.0 -> similarity 0.5
                    title: Some("Exact".to_owned()),
                    body: None,
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
                QdrantPoint {
                    id: "2".to_owned(),
                    vector: vec![1.01, 0.0, 0.0], // d=1.01 -> similarity < 0.5
                    title: Some("SlightlyFar".to_owned()),
                    body: None,
                    tags: None,
                    category: None,
                    timestamp: None,
                    metadata_json: None,
                },
            ])
            .expect("upsert points");

        // Exact boundary threshold 0.5 must include `id="1"` (d=1.0, sim=0.5) even under Qdrant's strict `<`!
        let boundary = qdrant
            .search(
                &[0.0, 0.0, 0.0],
                QdrantSearchOptions {
                    top_k: Some(10),
                    score_threshold: Some(0.5),
                    ..QdrantSearchOptions::default()
                },
            )
            .expect("boundary threshold 0.5");
        assert_eq!(boundary.hits.len(), 1);
        assert_eq!(boundary.hits[0].id, "1");
        assert!((boundary.hits[0].score - 0.5).abs() < 1e-6);

        // Meilisearch per-field word crop override (`body:3` -> 3 words centered on `Rust`).
        let meili_url = remote_http_integration::spawn_meilisearch_server("r5-meili-key");
        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("r5-meili-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili");
        let text = "one two three Rust four five six";
        meili
            .upsert_documents(&[doc("w-1", "Title", text, &[], "/w", 1, vec![1.0, 0.0])])
            .expect("upsert w-1");

        let three_words = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_highlight: Some(vec!["body".to_owned()]),
                    attributes_to_crop: Some(vec!["body:3".to_owned()]),
                    crop_length: Some(10),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("body:3 crop");
        let snip3 = three_words.hits[0].snippet.as_ref().expect("snip3");
        assert_eq!(snip3.fragment, "three Rust four");
        assert_eq!(snip3.highlights[0].text, "Rust");
    }
}

#[test]
fn round6_audit_regression_suite() {
    // 1. Failed recovery with mismatched `vector_dimension` must preserve `vectors.bin.pending`
    //    so reopening with the matching dimension recovers cleanly.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let mut idx = SearchIndex::open(
                dir.path(),
                IndexOptions {
                    engine: Some(SearchEngineKind::MemoryBm25),
                    ..IndexOptions::default()
                },
            )
            .expect("open");
            idx.upsert(doc("p1", "Pending", "doc", &[], "/p", 1, vec![1.0, 0.0]))
                .expect("upsert");
            idx.commit().expect("commit");
        }
        // Simulate crash right after lexical commit while vectors are still in `vectors.bin.pending`.
        let vec_path = dir.path().join("vectors.bin");
        let pending_path = dir.path().join("vectors.bin.pending");
        std::fs::rename(&vec_path, &pending_path).expect("move to pending");

        // Reopen with wrong explicit vector_dimension -> must fail AND keep `vectors.bin.pending`.
        let wrong = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                vector_dimension: Some(8),
                ..IndexOptions::default()
            },
        );
        assert!(wrong.is_err(), "mismatched vector_dimension must fail");
        assert!(
            pending_path.is_file(),
            "vectors.bin.pending must be preserved after failed dimension recovery"
        );

        // Reopen with correct options -> recovers `vectors.bin.pending` cleanly!
        let recovered = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                vector_dimension: Some(2),
                ..IndexOptions::default()
            },
        )
        .expect("recover with matching dimension");
        let p1 = recovered.get("p1").expect("get").expect("p1 present");
        assert!(p1.has_vector);
    }

    // 2. Across ALL compiled engines:
    //    - Deeply nested parentheses (>64) return EINVAL cleanly (no stack overflow)
    //    - `京 AND (alpha OR -beta)` includes `"北京 gamma"` and excludes `"北京 beta"`
    //    - `"alpha beta"^10` does NOT split `^10` into term `"10"`, and boosts phrase cleanly
    //    - `alpha^10 OR beta` vs `alpha OR beta^10` changes ranking across ALL engines (including SQLite)
    //    - `alpha^0` still matches documents containing `alpha`
    //    - Exact-128-byte token is indexed and exact phrase `<128-bytes> alpha` does not degrade to `alpha`
    //    - `vector_search` `total_hits` reports pre-limit count (2 when limit=1 or limit=0)
    let exact128 = "k".repeat(128);
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        idx.upsert_batch(vec![
            doc("a-only", "A", "alpha term", &[], "/q", 1, vec![1.0, 0.0]),
            doc("b-only", "B", "beta term", &[], "/q", 2, vec![0.0, 1.0]),
            doc("cjk-gamma", "G", "北京 gamma 正常", &[], "/q", 3, vec![0.5, 0.5]),
            doc("cjk-beta", "CB", "北京 beta 排除", &[], "/q", 4, vec![0.2, 0.8]),
            doc("num-only", "N", "only number 10 here", &[], "/q", 5, vec![0.8, 0.2]),
            doc("phrase-ab", "P", "alpha beta phrase", &[], "/q", 6, vec![0.3, 0.7]),
            doc(
                "exact-128",
                "E128",
                &format!("{exact128} alpha matched"),
                &[],
                "/q",
                7,
                vec![0.6, 0.4],
            ),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // Deeply nested parentheses must return EINVAL cleanly.
        let deep = format!("{}alpha{}", "(".repeat(200), ")".repeat(200));
        let deep_err = idx
            .search(&deep, SearchOptions::default())
            .expect_err("deep parens must fail");
        assert_eq!(deep_err.code(), "EINVAL", "engine={engine:?}");

        // Disjunctive negation: `京 AND (alpha OR -beta)` includes `cjk-gamma`, excludes `cjk-beta`.
        let disj_neg = idx
            .search("京 AND (alpha OR -beta)", SearchOptions::default())
            .expect("disjunctive negation");
        let dn_ids: Vec<&str> = disj_neg.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(dn_ids.contains(&"cjk-gamma"), "engine={engine:?} ids={dn_ids:?}");
        assert!(!dn_ids.contains(&"cjk-beta"), "engine={engine:?} ids={dn_ids:?}");

        // Quoted phrase boost `"alpha beta"^10` must NOT match `num-only` (body "only number 10 here").
        let phrase_boost = idx
            .search("\"alpha beta\"^10", SearchOptions::default())
            .expect("quoted phrase boost");
        let pb_ids: Vec<&str> = phrase_boost.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(pb_ids, vec!["phrase-ab"], "engine={engine:?} ids={pb_ids:?}");

        // Boost ranking: `alpha^10 OR beta` ranks an alpha doc #1; `alpha OR beta^10` ranks a beta doc #1.
        let boost_a = idx
            .search("alpha^10 OR beta", SearchOptions::default())
            .expect("boost alpha");
        assert!(
            boost_a.hits[0].document.body.contains("alpha"),
            "engine={engine:?} top hit should contain alpha: {:?}",
            boost_a.hits[0].id
        );
        let boost_b = idx
            .search("alpha OR beta^10", SearchOptions::default())
            .expect("boost beta");
        assert!(
            boost_b.hits[0].document.body.contains("beta"),
            "engine={engine:?} top hit should contain beta: {:?}",
            boost_b.hits[0].id
        );

        // Zero boost `alpha^0` still matches docs containing `alpha`.
        let zero_boost = idx
            .search("alpha^0", SearchOptions::default())
            .expect("zero boost");
        assert!(
            zero_boost.hits.iter().any(|h| h.id == "a-only"),
            "engine={engine:?} alpha^0 must retain matches"
        );

        // Exact-128-byte token phrase `<exact128> alpha` matches ONLY `exact-128`, NOT `a-only`.
        let exact128_res = idx
            .search(
                &format!("{exact128} alpha"),
                SearchOptions {
                    mode: Some(SearchMode::Phrase),
                    ..SearchOptions::default()
                },
            )
            .expect("128-byte phrase");
        let e128_ids: Vec<&str> = exact128_res.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(e128_ids, vec!["exact-128"], "engine={engine:?} ids={e128_ids:?}");

        // Vector search `total_hits` reports total matching vectors BEFORE `limit` truncation.
        let v_lim1 = idx
            .vector_search(
                &[1.0, 0.0],
                VectorSearchOptions {
                    limit: Some(1),
                    mode: Some(VectorSearchMode::Exact),
                    ..VectorSearchOptions::default()
                },
            )
            .expect("vector limit=1");
        assert_eq!(v_lim1.hits.len(), 1);
        assert_eq!(v_lim1.total_hits, 7, "engine={engine:?} total_hits must be pre-limit count");

        let v_lim0 = idx
            .vector_search(
                &[1.0, 0.0],
                VectorSearchOptions {
                    limit: Some(0),
                    mode: Some(VectorSearchMode::Exact),
                    ..VectorSearchOptions::default()
                },
            )
            .expect("vector limit=0");
        assert!(v_lim0.hits.is_empty());
        assert_eq!(v_lim0.total_hits, 7, "engine={engine:?} limit=0 must still report total_hits");
    }

    // 3. `close()` drops SQLite connection handle immediately so the directory can be removed
    //    while the closed `SearchIndex` struct is still alive in scope.
    #[cfg(feature = "sqlite-fts5")]
    {
        let outer = tempfile::tempdir().expect("outer");
        let idx_dir = outer.path().join("sql_close");
        let mut idx = SearchIndex::open(
            &idx_dir,
            IndexOptions {
                engine: Some(SearchEngineKind::SqliteFts5),
                ..IndexOptions::default()
            },
        )
        .expect("open sqlite");
        idx.upsert(doc("c1", "Close", "release handle", &[], "/c", 1, vec![1.0, 0.0]))
            .expect("upsert");
        idx.commit().expect("commit");
        idx.close().expect("close");
        std::fs::remove_dir_all(&idx_dir).expect("remove dir while closed handle still in scope");
        assert!(!idx.is_open());
    }
}

#[test]
fn round7_audit_regression_suite() {
    // 1. Reopening an existing index with a conflicting explicit `vector_dimension` must fail
    //    immediately on `open()` with `ERR_DIMENSION_MISMATCH`.
    {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let mut idx = SearchIndex::open(
                dir.path(),
                IndexOptions {
                    engine: Some(SearchEngineKind::MemoryBm25),
                    vector_dimension: Some(2),
                    ..IndexOptions::default()
                },
            )
            .expect("create dim=2");
            idx.upsert(doc("d1", "Dim2", "two dimensional", &[], "/d", 1, vec![1.0, 0.0]))
                .expect("upsert");
            idx.commit().expect("commit");
        }
        let conflict = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                vector_dimension: Some(8),
                ..IndexOptions::default()
            },
        )
        .err()
        .expect("conflicting explicit vector_dimension on reopen must fail");
        assert_eq!(conflict.code(), "ERR_DIMENSION_MISMATCH");

        // Omitting `vector_dimension` inherits persisted dimension cleanly.
        let inherited = SearchIndex::open(
            dir.path(),
            IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                ..IndexOptions::default()
            },
        )
        .expect("reopen omitting vector_dimension");
        assert_eq!(inherited.stats().expect("stats").vector_dimension, Some(2));
    }

    // 2. Across ALL compiled engines:
    //    - Top-level `alpha OR -beta` preserves disjunctive negation (`alpha beta` + `gamma`, excludes `beta`)
    //    - `alpha AND -beta` excludes `alpha beta`, includes `alpha`
    //    - `alpha OR "<140 a's> beta"` drops unsatisfiable phrase cleanly (excludes beta-only doc on Tantivy too!)
    //    - Single-branch `hybrid_search` (empty vector OR empty query) preserves pre-truncation `total_hits`
    let overlong = "a".repeat(140);
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        idx.upsert_batch(vec![
            doc("ab", "AB", "alpha beta", &[], "/q", 1, vec![1.0, 0.0]),
            doc("a-only", "A", "alpha only", &[], "/q", 2, vec![0.9, 0.1]),
            doc("gamma", "G", "gamma only", &[], "/q", 3, vec![0.0, 1.0]),
            doc("b-only", "B", "beta only", &[], "/q", 4, vec![0.1, 0.9]),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // `alpha OR -beta` -> matches `ab`, `a-only`, `gamma`; excludes `b-only`.
        let or_neg = idx
            .search("alpha OR -beta", SearchOptions::default())
            .expect("alpha OR -beta");
        let or_neg_ids: Vec<&str> = or_neg.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(or_neg_ids.contains(&"ab"), "engine={engine:?} ids={or_neg_ids:?}");
        assert!(or_neg_ids.contains(&"a-only"), "engine={engine:?} ids={or_neg_ids:?}");
        assert!(or_neg_ids.contains(&"gamma"), "engine={engine:?} ids={or_neg_ids:?}");
        assert!(!or_neg_ids.contains(&"b-only"), "engine={engine:?} ids={or_neg_ids:?}");

        // `alpha AND -beta` -> matches ONLY `a-only` (excludes `ab`, `b-only`, `gamma`).
        let and_neg = idx
            .search("alpha AND -beta", SearchOptions::default())
            .expect("alpha AND -beta");
        let and_neg_ids: Vec<&str> = and_neg.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(and_neg_ids, vec!["a-only"], "engine={engine:?} ids={and_neg_ids:?}");

        // `alpha OR "<140 a's> beta"` -> matches `ab` and `a-only`, MUST NOT match `b-only`.
        let dropped_phrase = idx
            .search(&format!("alpha OR \"{overlong} beta\""), SearchOptions::default())
            .expect("dropped overlong phrase");
        let dp_ids: Vec<&str> = dropped_phrase.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(dp_ids.contains(&"a-only"), "engine={engine:?} ids={dp_ids:?}");
        assert!(dp_ids.contains(&"ab"), "engine={engine:?} ids={dp_ids:?}");
        assert!(!dp_ids.contains(&"b-only"), "engine={engine:?} ids={dp_ids:?}");

        // Single-branch lexical `hybrid_search` with empty vector preserves pre-truncation `total_hits = 2`.
        let lex_hybrid = idx
            .hybrid_search(
                "alpha",
                &[],
                HybridSearchOptions {
                    limit: Some(1),
                    candidate_limit: Some(1),
                    ..HybridSearchOptions::default()
                },
            )
            .expect("lexical-only hybrid");
        assert_eq!(lex_hybrid.hits.len(), 1);
        assert_eq!(lex_hybrid.total_hits, 2, "engine={engine:?} lexical hybrid total_hits");

        // Single-branch vector `hybrid_search` with empty query preserves pre-truncation `total_hits = 4`.
        let vec_hybrid = idx
            .hybrid_search(
                "",
                &[1.0, 0.0],
                HybridSearchOptions {
                    limit: Some(1),
                    candidate_limit: Some(1),
                    ..HybridSearchOptions::default()
                },
            )
            .expect("vector-only hybrid");
        assert_eq!(vec_hybrid.hits.len(), 1);
        assert_eq!(vec_hybrid.total_hits, 4, "engine={engine:?} vector hybrid total_hits");
    }

    // 3. Meilisearch crop-only (`attributes_to_crop: ["body:3"]`, no `attributes_to_highlight`)
    //    returns an unhighlighted 3-word snippet while keeping `document.body` complete.
    #[cfg(feature = "remote")]
    {
        use libsearch::{MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions};

        let meili_url = remote_http_integration::spawn_meilisearch_server("r7-meili-key");
        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("r7-meili-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili");
        let full_body = "one two three Rust five six";
        meili
            .upsert_documents(&[doc("c-1", "Title", full_body, &[], "/c", 1, vec![1.0, 0.0])])
            .expect("upsert");

        let res = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_crop: Some(vec!["body:3".to_owned()]),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("crop only");
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].document.body, full_body);
        let snip = res.hits[0].snippet.as_ref().expect("crop-only snippet present");
        assert!(snip.highlights.is_empty());
        assert_eq!(snip.fragment, "one two three");
    }
}

#[test]
fn round8_audit_regression_suite() {
    let overlong = "a".repeat(140);

    // 1. Across ALL compiled engines:
    //    - `-beta OR alpha` matches same set as `alpha OR -beta` (negation stays in left branch)
    //    - `京 OR beta AND -gamma` matches `北京 gamma` (negation stays in right branch)
    //    - `+alpha OR -<140 a's>` retains required `+alpha` (does NOT short-circuit to match-all!)
    //    - `*` returns all docs; `* -beta` returns all docs without `beta`
    //    - Category `"/docs /"` normalizes idempotently so `get().category` filters back the same doc
    for engine in compiled_engines() {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory");

        idx.upsert_batch(vec![
            doc("ab", "AB", "alpha beta", &[], "/docs /", 1, vec![1.0, 0.0]),
            doc("gamma", "G", "gamma only", &[], "/docs/a b/", 2, vec![0.0, 1.0]),
            doc("b-only", "B", "beta only", &[], "/other", 3, vec![0.5, 0.5]),
            doc("cjk-gamma", "CG", "北京 gamma 路线", &[], "/other", 4, vec![0.2, 0.8]),
        ])
        .expect("batch");
        idx.commit().expect("commit");

        // `-beta OR alpha` == `alpha OR -beta`: includes `ab`, `gamma`, `cjk-gamma`; excludes `b-only`.
        let neg_left = idx
            .search("-beta OR alpha", SearchOptions::default())
            .expect("-beta OR alpha");
        let nl_ids: Vec<&str> = neg_left.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(nl_ids.contains(&"ab"), "engine={engine:?} ids={nl_ids:?}");
        assert!(nl_ids.contains(&"gamma"), "engine={engine:?} ids={nl_ids:?}");
        assert!(nl_ids.contains(&"cjk-gamma"), "engine={engine:?} ids={nl_ids:?}");
        assert!(!nl_ids.contains(&"b-only"), "engine={engine:?} ids={nl_ids:?}");

        // `京 OR beta AND -gamma` must include `cjk-gamma` (`北京 gamma`), `ab`, and `b-only`,
        // excluding `gamma`.
        let cjk_or_branch = idx
            .search("京 OR beta AND -gamma", SearchOptions::default())
            .expect("京 OR beta AND -gamma");
        let cb_ids: Vec<&str> = cjk_or_branch.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(cb_ids.contains(&"cjk-gamma"), "engine={engine:?} ids={cb_ids:?}");
        assert!(cb_ids.contains(&"b-only"), "engine={engine:?} ids={cb_ids:?}");
        assert!(!cb_ids.contains(&"gamma"), "engine={engine:?} ids={cb_ids:?}");

        // `+alpha OR -<140 a's>` must STILL require `alpha` (exclude `b-only` and `gamma`).
        let taut_with_must = idx
            .search(&format!("+alpha OR -{overlong}"), SearchOptions::default())
            .expect("+alpha OR -overlong");
        let tm_ids: Vec<&str> = taut_with_must.hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(tm_ids, vec!["ab"], "engine={engine:?} ids={tm_ids:?}");

        // `*` matches all 4 docs; `* -beta` matches `gamma` and `cjk-gamma`, excludes `ab` & `b-only`.
        let star_all = idx.search("*", SearchOptions::default()).expect("star all");
        assert_eq!(star_all.hits.len(), 4, "engine={engine:?}");
        let star_not_beta = idx.search("* -beta", SearchOptions::default()).expect("* -beta");
        let snb_ids: Vec<&str> = star_not_beta.hits.iter().map(|h| h.id.as_str()).collect();
        assert!(snb_ids.contains(&"gamma"), "engine={engine:?} ids={snb_ids:?}");
        assert!(snb_ids.contains(&"cjk-gamma"), "engine={engine:?} ids={snb_ids:?}");
        assert!(!snb_ids.contains(&"ab"), "engine={engine:?} ids={snb_ids:?}");
        assert!(!snb_ids.contains(&"b-only"), "engine={engine:?} ids={snb_ids:?}");

        // Stored category from `"/docs /"` and `"/docs/a b/"` must round-trip cleanly through filters.
        let stored_ab = idx.get("ab").expect("get ab").expect("ab exists");
        let cat_ab = stored_ab.category.clone().expect("category present");
        assert_eq!(cat_ab, "/docs");
        let lex_cat = idx
            .search(
                "alpha",
                SearchOptions {
                    filter: Some(SearchFilter {
                        category_prefix: Some(cat_ab.clone()),
                        ..SearchFilter::default()
                    }),
                    ..SearchOptions::default()
                },
            )
            .expect("filter by returned category");
        assert_eq!(lex_cat.hits.len(), 1, "engine={engine:?}");
        assert_eq!(lex_cat.hits[0].id, "ab");

        let vec_cat = idx
            .vector_search(
                &[1.0, 0.0],
                VectorSearchOptions {
                    filter: Some(SearchFilter {
                        category_prefix: Some(cat_ab),
                        ..SearchFilter::default()
                    }),
                    ..VectorSearchOptions::default()
                },
            )
            .expect("vector filter by returned category");
        assert_eq!(vec_cat.hits.len(), 2, "engine={engine:?}");

        // Internal space inside segment `"/docs/a b"` is preserved and filterable.
        let stored_gamma = idx.get("gamma").expect("get gamma").expect("gamma exists");
        let cat_gamma = stored_gamma.category.expect("gamma category");
        assert_eq!(cat_gamma, "/docs/a b");
        let inner_space_res = idx
            .search(
                "gamma",
                SearchOptions {
                    filter: Some(SearchFilter {
                        category_prefix: Some(cat_gamma),
                        ..SearchFilter::default()
                    }),
                    ..SearchOptions::default()
                },
            )
            .expect("filter internal space");
        assert_eq!(inner_space_res.hits.len(), 1, "engine={engine:?}");
        assert_eq!(inner_space_res.hits[0].id, "gamma");
    }

    // 2. Remote Meilisearch highlight+crop fallback & remote lexical-only hybrid total_hits.
    #[cfg(feature = "remote")]
    {
        use libsearch::{
            MeilisearchClient, MeilisearchConfig, MeilisearchSearchOptions, QdrantClient, QdrantConfig,
            RemoteHybridOptions, hybrid_fuse_remote,
        };

        let meili_url = remote_http_integration::spawn_meilisearch_server("r8-meili-key");
        let qdrant_url = remote_http_integration::spawn_qdrant_server("r8-qdrant-key");
        let meili = MeilisearchClient::new(MeilisearchConfig {
            base_url: meili_url,
            api_key: Some("r8-meili-key".to_owned()),
            index_uid: "docs".to_owned(),
            timeout_ms: Some(5_000),
        })
        .expect("meili");
        let qdrant = QdrantClient::new(QdrantConfig {
            base_url: qdrant_url,
            api_key: Some("r8-qdrant-key".to_owned()),
            collection: "docs".to_owned(),
            metric: Some(VectorMetric::Cosine),
            timeout_ms: Some(5_000),
        })
        .expect("qdrant");

        meili
            .upsert_documents(&[
                doc("m1", "Unrelated", "one two three Rust five six", &[], "/m", 1, vec![1.0, 0.0]),
                doc("m2", "Also", "another Rust document here", &[], "/m", 2, vec![0.0, 1.0]),
            ])
            .expect("upsert");

        // Highlight requested ONLY on `title` (no match in title) + crop on `body:3` -> falls back
        // to 3-word unhighlighted body crop instead of returning `snippet: None`.
        let fallback = meili
            .search(
                "Rust",
                MeilisearchSearchOptions {
                    attributes_to_highlight: Some(vec!["title".to_owned()]),
                    attributes_to_crop: Some(vec!["body:3".to_owned()]),
                    ..MeilisearchSearchOptions::default()
                },
            )
            .expect("highlight+crop fallback");
        let m1 = fallback.hits.iter().find(|h| h.id == "m1").expect("m1 hit");
        let snip = m1.snippet.as_ref().expect("fallback crop snippet");
        assert!(snip.highlights.is_empty());
        assert_eq!(snip.fragment, "one two three");

        // Remote lexical-only `hybrid_fuse_remote` with empty vector, limit=1, candidate_limit=1
        // must preserve Meilisearch's `estimatedTotalHits = 2`.
        let remote_lex = hybrid_fuse_remote(
            &meili,
            &qdrant,
            "Rust",
            &[],
            RemoteHybridOptions {
                limit: Some(1),
                candidate_limit: Some(1),
                ..RemoteHybridOptions::default()
            },
        )
        .expect("remote lexical-only hybrid");
        assert_eq!(remote_lex.hits.len(), 1);
        assert_eq!(remote_lex.total_hits, 2);
    }
}
