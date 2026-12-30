//! Integration tests for the `nsh-search` NSH module wrapper (zero mocks).
//!
//! Verifies capability sandboxing (`capabilities.fs.read`, `capabilities.fs.write`,
//! `capabilities.network`, `capabilities.application`, path traversal and symlink escape blocking),
//! multi-engine local indexes, remote HTTP client network sandboxing, and generated TypeScript
//! declarations.

use nsh_search::{DocumentInput, IndexOptions, SearchEngineKind, SearchIndex, SearchOptions, engine_info};

#[test]
fn reexported_libsearch_engines_work_standalone() {
    let info = engine_info();
    assert_eq!(info.name, "libsearch");
    assert!(info.cjk_support);
    assert!(info.local_engines.contains(&"memoryBm25".to_owned()));

    let engines = vec![
        SearchEngineKind::MemoryBm25,
        #[cfg(feature = "tantivy")]
        SearchEngineKind::Tantivy,
        #[cfg(feature = "sqlite-fts5")]
        SearchEngineKind::SqliteFts5,
    ];

    for engine in engines {
        let mut idx = SearchIndex::in_memory(IndexOptions {
            engine: Some(engine),
            ..IndexOptions::default()
        })
        .expect("in-memory index");
        assert_eq!(idx.engine(), engine);
        idx.upsert(DocumentInput {
            id: "standalone-1".to_owned(),
            title: "Hybrid Local Search".to_owned(),
            body: "Zero-mock standalone check for multi-engine libsearch + HNSW.".to_owned(),
            tags: Some(vec!["standalone".to_owned()]),
            category: Some("/tests/core".to_owned()),
            timestamp: Some(42),
            metadata_json: None,
            vector: Some(vec![1.0, 0.0, 0.0]),
        })
        .expect("upsert");
        idx.commit().expect("commit");

        let res = idx.search("libsearch", SearchOptions::default()).expect("search");
        assert_eq!(res.hits.len(), 1, "engine={engine:?}");
        assert_eq!(res.hits[0].id, "standalone-1");
    }
}

#[cfg(feature = "nsh")]
mod nsh_sandbox_tests {
    use std::path::Path;
    use std::sync::Arc;

    use nsh_core::access::{Access, Capabilities, FileGrants, HostPattern, NetworkGrants, TrustedPaths};
    use nsh_core::element::{Quotas, System, codes, declarations};
    use nsh_search::{
        DocumentInput, FuseRankingsOptions, FusionStrategy, IndexOptions, NshSearchIndex, RankedItem,
        SearchEngineKind, SearchModule, SearchOptions, VectorSearchOptions, authorize_disk_path,
        authorize_memory_access,
    };

    fn make_restricted_system(
        root: &Path,
        application: bool,
        read: Vec<&str>,
        write: Vec<&str>,
        hosts: Vec<&str>,
    ) -> System {
        let mut declared = Capabilities::default();
        declared.application = application;
        declared.fs = FileGrants::default();
        declared.fs.read = read.into_iter().map(str::to_owned).collect();
        declared.fs.write = write.into_iter().map(str::to_owned).collect();
        declared.network = NetworkGrants::default();
        declared.network.hosts = hosts
            .into_iter()
            .map(|h| HostPattern::new(h).expect("valid host pattern"))
            .collect();

        let mut paths = TrustedPaths::default();
        paths.plugin_dir = Some(root.to_path_buf());
        paths.home_dir = Some(root.to_path_buf());
        paths.cache_dir = Some(root.join("cache"));

        System::new(
            Arc::new(Access {
                declared,
                granted: None,
            }),
            Some(root.join("data")),
            paths,
            Quotas::default(),
        )
    }

    fn make_unrestricted_system(root: &Path) -> System {
        let mut paths = TrustedPaths::default();
        paths.plugin_dir = Some(root.to_path_buf());
        System::new(Arc::new(Access::all()), Some(root.join("data")), paths, Quotas::default())
    }

    #[test]
    fn memory_index_enforces_application_or_unrestricted_capability() {
        let tmp = tempfile::tempdir().expect("tempdir");

        let denied_sys = make_restricted_system(tmp.path(), false, vec![], vec![], vec![]);
        let err = authorize_memory_access(&denied_sys, "inMemory").expect_err("must deny");
        assert_eq!(err.code(), codes::ACCESS_DENIED);
        assert!(NshSearchIndex::in_memory(None, denied_sys).is_err());

        let app_sys = make_restricted_system(tmp.path(), true, vec![], vec![], vec![]);
        let mut idx = NshSearchIndex::in_memory(
            Some(IndexOptions {
                engine: Some(SearchEngineKind::MemoryBm25),
                ..IndexOptions::default()
            }),
            app_sys,
        )
        .expect("allow with application");
        assert!(idx.is_open());
        assert_eq!(idx.engine(), SearchEngineKind::MemoryBm25);
        assert_eq!(idx.path(), ":memory:");
        idx.close().expect("close");
        assert!(!idx.is_open());

        let unrestricted = make_unrestricted_system(tmp.path());
        let mem =
            NshSearchIndex::open(":memory:".to_owned(), None, unrestricted).expect("allow unrestricted");
        assert!(mem.is_open());
    }

    #[test]
    fn disk_index_enforces_fs_read_write_and_blocks_traversal_and_symlinks() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let readonly_dir = tmp.path().join("readonly");
        let outside_dir = tmp.path().join("outside");
        std::fs::create_dir_all(&data_dir).expect("create data");
        std::fs::create_dir_all(&readonly_dir).expect("create readonly");
        std::fs::create_dir_all(&outside_dir).expect("create outside");

        let sys_rw = make_restricted_system(
            tmp.path(),
            true,
            vec!["${dataDir}", "${homeDir}/readonly"],
            vec!["${dataDir}"],
            vec![],
        );

        let mut idx = NshSearchIndex::open(
            "${dataDir}/kb-index".to_owned(),
            Some(IndexOptions {
                vector_dimension: Some(3),
                ..IndexOptions::default()
            }),
            sys_rw.clone(),
        )
        .expect("open writable in dataDir");
        idx.upsert(DocumentInput {
            id: "doc-1".to_owned(),
            title: "沙箱索引持久化".to_owned(),
            body: "Verified on-disk index within capabilities.fs.write.".to_owned(),
            tags: Some(vec!["sandbox".to_owned()]),
            category: Some("/security/fs".to_owned()),
            timestamp: Some(1_700_000_001),
            metadata_json: None,
            vector: Some(vec![0.0, 1.0, 0.0]),
        })
        .expect("upsert");
        idx.commit().expect("commit");
        idx.close().expect("close");

        let sys_ro_only = make_restricted_system(tmp.path(), false, vec!["${dataDir}"], vec![], vec![]);
        assert!(
            NshSearchIndex::open("${dataDir}/kb-index".to_owned(), None, sys_ro_only.clone()).is_err(),
            "writable open must fail with only fs.read"
        );
        // Write-only (without fs.read) must ALSO be denied because writable handles read existing docs
        let sys_wo_only = make_restricted_system(tmp.path(), false, vec![], vec!["${dataDir}"], vec![]);
        assert!(
            NshSearchIndex::open("${dataDir}/kb-index".to_owned(), None, sys_wo_only).is_err(),
            "writable open must fail with only fs.write and no fs.read"
        );
        let ro_idx = NshSearchIndex::open(
            "${dataDir}/kb-index".to_owned(),
            Some(IndexOptions {
                read_only: Some(true),
                ..IndexOptions::default()
            }),
            sys_ro_only,
        )
        .expect("read-only open succeeds with fs.read");
        let hits = ro_idx
            .search("持久化".to_owned(), Some(SearchOptions::default()))
            .expect("search ro");
        assert_eq!(hits.hits.len(), 1);
        let vhits = ro_idx
            .vector_search(vec![0.0, 1.0, 0.0], Some(VectorSearchOptions::default()))
            .expect("vector search ro");
        assert_eq!(vhits.hits[0].id, "doc-1");

        assert!(authorize_disk_path(&sys_rw, "${homeDir}/readonly/idx", false).is_err());
        assert!(authorize_disk_path(&sys_rw, "${homeDir}/readonly/idx", true).is_ok());

        assert!(authorize_disk_path(&sys_rw, "${dataDir}/../outside/idx", false).is_err());
        assert!(authorize_disk_path(&sys_rw, "../outside/idx", false).is_err());
        assert!(
            authorize_disk_path(&sys_rw, &format!("{}/../outside/idx", data_dir.display()), false).is_err()
        );
        assert!(authorize_disk_path(&sys_rw, &outside_dir.display().to_string(), true).is_err());

        #[cfg(unix)]
        {
            let link_path = data_dir.join("escape-link");
            std::os::unix::fs::symlink(&outside_dir, &link_path).expect("create symlink");
            assert!(
                authorize_disk_path(&sys_rw, "${dataDir}/escape-link", false).is_err(),
                "direct symlink escaping root must be denied"
            );
            assert!(
                authorize_disk_path(&sys_rw, "${dataDir}/escape-link/nested-index", false).is_err(),
                "nested path under escaping symlink must be denied"
            );

            // Symlinked child file inside an authorized index directory must be rejected
            let poisoned_dir = data_dir.join("poisoned-mem");
            std::fs::create_dir_all(&poisoned_dir).expect("create poisoned dir");
            let secret_file = outside_dir.join("secret.json");
            std::fs::write(&secret_file, r#"{"version":1,"documents":[]}"#).expect("write outside secret");
            std::os::unix::fs::symlink(&secret_file, poisoned_dir.join("memory_index.json"))
                .expect("symlink child");
            assert!(
                authorize_disk_path(&sys_rw, "${dataDir}/poisoned-mem", true).is_err(),
                "symlinked child file inside index directory must be rejected"
            );
            assert!(
                NshSearchIndex::open(
                    "${dataDir}/poisoned-mem".to_owned(),
                    Some(IndexOptions {
                        engine: Some(SearchEngineKind::MemoryBm25),
                        read_only: Some(true),
                        ..IndexOptions::default()
                    }),
                    sys_rw.clone(),
                )
                .is_err()
            );
        }
    }

    #[cfg(feature = "remote")]
    #[test]
    fn remote_clients_enforce_network_capabilities_end_to_end() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::thread;

        use nsh_search::{
            MeilisearchConfig, NshMeilisearchClient, NshQdrantClient, QdrantConfig, authorize_network_url,
        };

        let tmp = tempfile::tempdir().expect("tempdir");
        let denied_sys = make_restricted_system(tmp.path(), true, vec![], vec![], vec![]);
        let wrong_host_sys = make_restricted_system(tmp.path(), true, vec![], vec![], vec!["example.com"]);
        let loopback_sys = make_restricted_system(tmp.path(), true, vec![], vec![], vec!["127.0.0.1"]);

        // Start a real loopback HTTP health responder
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");

        thread::spawn(move || {
            for stream in listener.incoming().flatten().take(4) {
                let mut stream = stream;
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                let _ = reader.read_line(&mut line);
                let body = if line.contains("/healthz") {
                    r#"{"title":"qdrant - ok"}"#
                } else {
                    r#"{"status":"available"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let meili_cfg = MeilisearchConfig {
            base_url: base_url.clone(),
            api_key: None,
            index_uid: "docs".to_owned(),
            timeout_ms: Some(3_000),
        };
        let qdrant_cfg = QdrantConfig {
            base_url: base_url.clone(),
            api_key: None,
            collection: "docs".to_owned(),
            timeout_ms: Some(3_000),
            metric: None,
        };

        // No network grants -> denied
        assert!(NshMeilisearchClient::new(meili_cfg.clone(), denied_sys.clone()).is_err());
        assert!(NshQdrantClient::new(qdrant_cfg.clone(), denied_sys).is_err());

        // Different host grant -> denied
        assert!(NshMeilisearchClient::new(meili_cfg.clone(), wrong_host_sys.clone()).is_err());
        assert!(NshQdrantClient::new(qdrant_cfg.clone(), wrong_host_sys.clone()).is_err());
        assert_eq!(
            authorize_network_url(&wrong_host_sys.access, "GET", &format!("{base_url}/health"))
                .expect_err("wrong host denied")
                .code(),
            codes::ACCESS_DENIED
        );

        // Granted loopback host -> succeeds and talks to real loopback server
        let meili = NshMeilisearchClient::new(meili_cfg, loopback_sys.clone()).expect("meili allowed");
        assert!(meili.health().expect("meili health").ok);

        // Dot-segment base_url must be rejected
        assert!(
            NshMeilisearchClient::new(
                MeilisearchConfig {
                    base_url: format!("{base_url}/a/../b"),
                    api_key: None,
                    index_uid: "docs".to_owned(),
                    timeout_ms: Some(3_000),
                },
                loopback_sys.clone(),
            )
            .is_err()
        );

        // Fine-grained exact single-document DELETE grant must allow constructing client & deleting only that ID
        let mut fine_caps = Capabilities::default();
        let mut del_grant = nsh_core::access::HttpGrant::default();
        del_grant.host = HostPattern::new("127.0.0.1").expect("host");
        del_grant.methods = vec!["DELETE".to_owned()];
        del_grant.paths = vec!["/indexes/docs/documents/doc-exact".to_owned()];
        fine_caps.network.http.push(del_grant);
        let fine_sys = System::new(
            Arc::new(Access {
                declared: fine_caps,
                granted: None,
            }),
            Some(tmp.path().join("data")),
            TrustedPaths::default(),
            Quotas::default(),
        );
        let fine_meili = NshMeilisearchClient::new(
            MeilisearchConfig {
                base_url: base_url.clone(),
                api_key: None,
                index_uid: "docs".to_owned(),
                timeout_ms: Some(3_000),
            },
            fine_sys,
        )
        .expect("exact single-document DELETE grant must allow client construction");
        // Other document IDs and other methods remain denied
        assert!(fine_meili.delete_document("other-doc".to_owned()).is_err());
        assert!(fine_meili.health().is_err());

        let qdrant = NshQdrantClient::new(qdrant_cfg, loopback_sys).expect("qdrant allowed");
        assert!(qdrant.health().expect("qdrant health").ok);
    }

    #[test]
    fn fuse_rankings_module_helper_fuses_inputs() {
        let fused = SearchModule::fuse_rankings(
            vec![
                RankedItem {
                    id: "a".to_owned(),
                    score: 9.0,
                },
                RankedItem {
                    id: "shared".to_owned(),
                    score: 8.0,
                },
            ],
            vec![
                RankedItem {
                    id: "b".to_owned(),
                    score: 0.99,
                },
                RankedItem {
                    id: "shared".to_owned(),
                    score: 0.95,
                },
            ],
            Some(FuseRankingsOptions {
                strategy: Some(FusionStrategy::Rrf),
                rrf_k: Some(60.0),
                lexical_weight: Some(1.0),
                vector_weight: Some(1.0),
            }),
        )
        .expect("fuse rankings");
        assert_eq!(fused[0].id, "shared");
    }

    #[test]
    fn typescript_declarations_export_multi_engine_and_remote_api() {
        let ui_set = nsh_search::registry();
        let dts = declarations(&ui_set, &[]);
        for symbol in [
            "engineInfo",
            "fuseRankings",
            "SearchIndex",
            "SearchEngineKind",
            "inMemory",
            "upsertBatch",
            "vectorSearch",
            "hybridSearch",
            "SearchOptions",
            "HybridSearchOptions",
            "VectorSearchOptions",
            "SearchResponse",
            "IndexStats",
            "SnippetInfo",
        ] {
            assert!(dts.contains(symbol), "generated declarations must export `{symbol}`:\n{dts}");
        }
        #[cfg(feature = "remote")]
        for symbol in [
            "MeilisearchClient",
            "QdrantClient",
            "MeilisearchConfig",
            "QdrantConfig",
            "ensureCollection",
            "upsertPoints",
        ] {
            assert!(dts.contains(symbol), "generated declarations must export `{symbol}`:\n{dts}");
        }
    }
}
