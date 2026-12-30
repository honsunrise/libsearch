import { expect, open, test } from "nsh/test";

test("multi-engine workbench switches engines, fusion modes, facets, live composer, compare, and remote adapters", async () => {
  const app = await open("./App.tsx", { platform: "linux", width: 1080, height: 740 });

  await app.waitFor("text:Hybrid Search Workbench");
  await app.waitUntil(
    () => app.texts().some((line) => line.includes("Active: tantivy · Docs: 4 · Vectors: 4")),
    { timeout: 5000 },
  );

  // Initial Chinese hybrid query on Tantivy highlights matches
  await app.waitUntil(
    () => app.texts().some((line) => line === "本地混合搜索引擎架构"),
    { timeout: 5000 },
  );
  expect(app.texts().some((line) => line.includes("<b>") && line.includes("混合"))).toBe(true);

  // Switch engine to SQLite FTS5 and verify hybrid + CJK highlight parity
  await app.press("Engine: sqliteFts5");
  await app.waitUntil(
    () => app.texts().some((line) => line.includes("Active: sqliteFts5 · Docs: 4 · Vectors: 4")),
    { timeout: 5000 },
  );
  expect(app.texts().some((line) => line === "本地混合搜索引擎架构")).toBe(true);

  // Switch fusion strategy to Linear
  await app.press("Fusion: linear");
  await app.waitUntil(
    () => app.texts().some((line) => line === "LINEAR"),
    { timeout: 5000 },
  );

  // Switch engine to pure-Rust memoryBm25 and run English lexical search
  await app.press("Engine: memoryBm25");
  await app.waitUntil(
    () => app.texts().some((line) => line.includes("Active: memoryBm25 · Docs: 4 · Vectors: 4")),
    { timeout: 5000 },
  );
  await app.press("Mode: lexical");
  await app.press("Clear");
  await app.type("id:search-input", "Tantivy");
  await app.waitUntil(
    () => app.texts().some((line) => line === "Multi-Engine Full-Text Indexing"),
    { timeout: 5000 },
  );
  expect(app.texts().some((line) => line.includes("<b>Tantivy</b>"))).toBe(true);

  // Filter by facet category /docs/algorithms in vector mode
  await app.press("Mode: vector");
  await app.press("/docs/algorithms");
  await app.waitUntil(
    () => app.texts().some((line) => line === "HNSW Dense Vector Persistence"),
    { timeout: 5000 },
  );
  expect(app.texts().some((line) => line === "Multi-Engine Full-Text Indexing")).toBe(false);

  // Reset category and add a quick live document
  await app.press("/docs");
  await app.press("Add Live Doc");
  await app.waitUntil(
    () => app.texts().some((line) => line.includes("Active: memoryBm25 · Docs: 5 · Vectors: 5")),
    { timeout: 5000 },
  );

  // Navigate to Live Composer and commit another document
  await app.press("Live Composer");
  await app.waitFor("text:Live Document Composer");
  await app.press("Index & Commit");
  await app.waitUntil(
    () => app.texts().some((line) => line.includes("Active: memoryBm25 · Docs: 6 · Vectors: 6")),
    { timeout: 5000 },
  );

  // Navigate to Engine Compare tab
  await app.press("Engine Compare");
  await app.waitFor("text:Cross-Engine Parity Benchmark");

  // Navigate to Remote Adapters tab
  await app.press("Remote Adapters");
  await app.waitFor("text:Cross-Engine Fusion Lab (Meilisearch + Qdrant)");
  expect(app.texts().some((line) => line === "MeilisearchClient")).toBe(true);
  expect(app.texts().some((line) => line === "QdrantClient")).toBe(true);
});
