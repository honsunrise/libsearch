import { cleanup, computed, mount, platform, Scroll, signal, Text, View, windowSize } from "nsh";
import { Input } from "nsh/base";
import { Window } from "nsh/desktop";
import {
  SearchIndex,
  engineInfo,
  fuseRankings,
  type DocumentInput,
  type FusionStrategy,
  type IndexStats,
  type SearchEngineKind,
  type SearchHit,
  type SearchMode,
  type SearchResponse,
} from "nsh-search";
import {
  Badge,
  EmptyState,
  KeyValueRow,
  KpiCard,
  MeterBar,
  NavItem,
  PillButton,
  SearchHitCard,
  SectionCard,
} from "./components";

type TabId = "workbench" | "composer" | "compare" | "remote";
type QueryKind = "hybrid" | "lexical" | "vector";
type VectorPreset = "hybrid" | "lexical" | "vector" | "cjk";

const ENGINES: SearchEngineKind[] = ["tantivy", "sqliteFts5", "memoryBm25"];
const CATEGORIES = ["/docs", "/docs/architecture", "/docs/algorithms", "/docs/guides"];
const PRESET_QUERIES = ["混合搜索", "Tantivy", "+rust -vector", "HNSW"];

const VECTOR_PRESETS: Record<VectorPreset, { label: string; vec: number[] }> = {
  hybrid: { label: "Hybrid / RRF", vec: [0.95, 0.3, 0.1, 0.1] },
  lexical: { label: "Lexical / BM25", vec: [0.4, 0.92, 0.1, 0.05] },
  vector: { label: "Dense / HNSW", vec: [0.15, 0.2, 0.96, 0.1] },
  cjk: { label: "Multilingual CJK", vec: [0.82, 0.45, 0.2, 0.35] },
};

const SEED_DOCS: DocumentInput[] = [
  {
    id: "doc-hybrid-zh",
    title: "本地混合搜索引擎架构",
    body: "结合 Tantivy、SQLite FTS5 与内存 BM25 全文检索以及 HNSW 稠密向量检索，通过 RRF 融合算法实现中英文混合排序。",
    tags: ["zh", "hybrid", "rust"],
    category: "/docs/architecture",
    timestamp: 1700000100,
    metadataJson: JSON.stringify({ lang: "zh", team: "search" }),
    vector: [0.95, 0.25, 0.05, 0.05],
  },
  {
    id: "doc-tantivy-en",
    title: "Multi-Engine Full-Text Indexing",
    body: "Fast BM25 scoring across Tantivy, SQLite FTS5, and pure-Rust memoryBm25 with phrase, fuzzy, and highlighted snippets.",
    tags: ["en", "lexical", "rust"],
    category: "/docs/architecture",
    timestamp: 1700000200,
    metadataJson: JSON.stringify({ lang: "en", team: "search" }),
    vector: [0.45, 0.88, 0.1, 0.05],
  },
  {
    id: "doc-vector-hnsw",
    title: "HNSW Dense Vector Persistence",
    body: "Pure-Rust Hierarchical Navigable Small World graph with cosine similarity and atomic vectors.bin reload.",
    tags: ["en", "vector"],
    category: "/docs/algorithms",
    timestamp: 1700000300,
    metadataJson: JSON.stringify({ lang: "en", team: "ml" }),
    vector: [0.15, 0.2, 0.96, 0.1],
  },
  {
    id: "doc-cjk-multilingual",
    title: "多语言 CJK 分词与片段高亮",
    body: "零外部词典支持中文、日本語ローカル検索与한국어 하이브리드 检索，自动输出高亮片段。",
    tags: ["zh", "cjk", "lexical"],
    category: "/docs/guides",
    timestamp: 1700000400,
    metadataJson: JSON.stringify({ lang: "cjk", team: "nlp" }),
    vector: [0.82, 0.45, 0.2, 0.3],
  },
];

function queryVectorFor(text: string): number[] {
  const lower = text.toLowerCase();
  const hasHybrid = lower.includes("hybrid") || lower.includes("混合") || lower.includes("rrf");
  const hasLexical = lower.includes("bm25") || lower.includes("tantivy") || lower.includes("fts5");
  const hasVector = lower.includes("vector") || lower.includes("hnsw") || lower.includes("向量");
  const hasCjk = lower.includes("cjk") || lower.includes("中文") || lower.includes("分词");
  return [
    hasHybrid ? 0.95 : 0.35,
    hasLexical ? 0.9 : 0.25,
    hasVector ? 0.95 : 0.2,
    hasCjk ? 0.85 : 0.1,
  ];
}

function buildSeededIndex(engine: SearchEngineKind): SearchIndex {
  const idx = SearchIndex.inMemory({
    engine,
    vectorDimension: 4,
    vectorMetric: "cosine",
  });
  idx.upsertBatch(SEED_DOCS);
  idx.commit();
  return idx;
}

function runQuerySafe(
  index: SearchIndex,
  q: string,
  kind: QueryKind,
  mode: SearchMode,
  fusion: FusionStrategy,
  category: string,
): { response: SearchResponse; error: string | null } {
  const filter = category === "/docs" ? undefined : { categoryPrefix: category };
  try {
    if (kind === "hybrid") {
      return {
        response: index.hybridSearch(q, queryVectorFor(q), {
          limit: 10,
          fusion,
          rrfK: 60,
          lexicalWeight: fusion === "rrf" ? 1.0 : 0.55,
          vectorWeight: fusion === "rrf" ? 1.0 : 0.45,
          lexicalMode: mode,
          filter,
          facetPrefix: "/docs",
          includeSnippets: true,
        }),
        error: null,
      };
    }
    if (kind === "lexical") {
      return {
        response: index.search(q, {
          limit: 10,
          mode,
          filter,
          facetPrefix: "/docs",
          includeSnippets: true,
        }),
        error: null,
      };
    }
    return {
      response: index.vectorSearch(queryVectorFor(q), {
        limit: 10,
        filter,
      }),
      error: null,
    };
  } catch (err) {
    return {
      response: { hits: [], totalHits: 0, facets: [], tookMs: 0 },
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function WorkbenchTab(props: {
  stats: IndexStats;
  activeEngine: SearchEngineKind;
  query: string;
  queryKind: QueryKind;
  lexicalMode: SearchMode;
  fusion: FusionStrategy;
  selectedCategory: string;
  response: SearchResponse;
  error: string | null;
  onEngineChange: (eng: SearchEngineKind) => void;
  onQueryChange: (q: string) => void;
  onQueryKindChange: (kind: QueryKind) => void;
  onLexicalModeChange: (mode: SearchMode) => void;
  onFusionChange: (fusion: FusionStrategy) => void;
  onCategoryChange: (cat: string) => void;
}) {
  const facetMap = new Map(props.response.facets.map((f) => [f.path, f.count]));
  const maxScore = props.response.hits.reduce((acc, h) => Math.max(acc, h.score), 0);
  const maxLex = props.response.hits.reduce((acc, h) => Math.max(acc, h.lexicalScore ?? 0), 0);

  return (
    <View class="gap-4">
      <View class="flex-row flex-wrap gap-3">
        <KpiCard
          title="Engine"
          value={props.stats.engine}
          subtitle="CJK bigram + English stemmer"
          badge="Local"
          badgeTone="accent"
        />
        <KpiCard
          title="Docs"
          value={`${props.stats.documentCount}`}
          subtitle={`${props.stats.segmentCount} segment(s) · ${props.stats.isPersistent ? "disk" : "in-memory"}`}
          badge="BM25"
          badgeTone="good"
        />
        <KpiCard
          title="Vectors"
          value={`${props.stats.vectorCount}`}
          subtitle={`${props.stats.vectorDimension ?? 0}d ${props.stats.vectorMetric} · ${props.stats.hnswLayers} HNSW layer(s)`}
          badge="HNSW"
          badgeTone="warn"
          meterPercent={
            props.stats.documentCount > 0
              ? (props.stats.vectorCount / props.stats.documentCount) * 100
              : 0
          }
          meterTone="warn"
        />
        <KpiCard
          title="Fusion Mode"
          value={props.queryKind === "hybrid" ? props.fusion.toUpperCase() : props.queryKind}
          subtitle={`${props.response.tookMs.toFixed(2)} ms · ${props.response.totalHits} match(es)`}
          badge={props.lexicalMode}
          badgeTone="neutral"
        />
      </View>

      <SectionCard
        title="Query & Engine Controls"
        subtitle="Switch embedded engines, query strategies, and hierarchical facet filters live"
        badge={`Active: ${props.activeEngine}`}
        badgeTone="accent"
      >
        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Engine:</Text>
          {ENGINES.map((eng) => (
            <PillButton
              label={`Engine: ${eng}`}
              active={props.activeEngine === eng}
              tone="accent"
              onPress={() => props.onEngineChange(eng)}
            />
          ))}
        </View>

        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Pipeline:</Text>
          {(["hybrid", "lexical", "vector"] as QueryKind[]).map((kind) => (
            <PillButton
              label={`Mode: ${kind}`}
              active={props.queryKind === kind}
              tone="primary"
              onPress={() => props.onQueryKindChange(kind)}
            />
          ))}
          {props.queryKind === "hybrid"
            ? (["rrf", "linear"] as FusionStrategy[]).map((f) => (
                <PillButton
                  label={`Fusion: ${f}`}
                  active={props.fusion === f}
                  tone="accent"
                  onPress={() => props.onFusionChange(f)}
                />
              ))
            : null}
          {props.queryKind !== "vector"
            ? (["standard", "fuzzy", "phrase", "prefix"] as SearchMode[]).map((m) => (
                <PillButton
                  label={`Lex: ${m}`}
                  active={props.lexicalMode === m}
                  onPress={() => props.onLexicalModeChange(m)}
                />
              ))
            : null}
        </View>

        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Facets:</Text>
          {CATEGORIES.map((cat) => {
            const count = cat === "/docs" ? undefined : facetMap.get(cat);
            return (
              <PillButton
                label={cat}
                count={count !== undefined ? `${count}` : undefined}
                active={props.selectedCategory === cat}
                tone="good"
                onPress={() => props.onCategoryChange(cat)}
              />
            );
          })}
        </View>

        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Presets:</Text>
          {PRESET_QUERIES.map((preset) => (
            <PillButton
              label={preset}
              active={props.query === preset}
              onPress={() => props.onQueryChange(preset)}
            />
          ))}
        </View>
      </SectionCard>

      {props.error ? <EmptyState message={`Query error: ${props.error}`} tone="danger" /> : null}

      <View class="flex-row items-center justify-between">
        <Text class="text-xs font-medium text-muted-foreground">
          {`Results: ${props.response.hits.length} of ${props.response.totalHits} · ${props.response.tookMs.toFixed(2)} ms`}
        </Text>
        <Badge label={`${props.activeEngine} · ${props.queryKind}`} tone="neutral" />
      </View>

      {props.response.hits.length === 0 ? (
        <EmptyState message="No documents matched the current query and facet filter." />
      ) : (
        <View class="gap-2.5">
          {props.response.hits.map((hit: SearchHit, idx: number) => (
            <SearchHitCard hit={hit} rank={idx + 1} maxScore={maxScore} maxLexicalScore={maxLex} />
          ))}
        </View>
      )}
    </View>
  );
}

function ComposerTab(props: {
  activeEngine: SearchEngineKind;
  stats: IndexStats;
  title: string;
  body: string;
  tagsText: string;
  category: string;
  preset: VectorPreset;
  notice: string | null;
  corpusDocs: SearchHit[];
  onTitleChange: (v: string) => void;
  onBodyChange: (v: string) => void;
  onTagsChange: (v: string) => void;
  onCategoryChange: (v: string) => void;
  onPresetChange: (v: VectorPreset) => void;
  onSubmit: () => void;
  onDeleteDoc: (id: string) => void;
  onResetCorpus: () => void;
}) {
  return (
    <View class="gap-4">
      <SectionCard
        title="Live Document Composer"
        subtitle={`Upsert and commit a new document directly into the active ${props.activeEngine} index`}
        badge={`${props.stats.documentCount} docs`}
        badgeTone="good"
      >
        <View class="gap-2">
          <Text class="text-xs font-medium text-muted-foreground">Title</Text>
          <Input
            testID="composer-title"
            value={props.title}
            placeholder="e.g. Zero-Copy Streaming Search Pipeline"
            onChange={({ value }) => props.onTitleChange(value)}
            class="h-9 rounded-lg border border-border bg-background px-3 text-xs text-foreground"
          />
          <Text class="text-xs font-medium text-muted-foreground">Body</Text>
          <Input
            testID="composer-body"
            value={props.body}
            placeholder="Document text (English / 中文 / 日本語 / 한국어)..."
            onChange={({ value }) => props.onBodyChange(value)}
            class="h-9 rounded-lg border border-border bg-background px-3 text-xs text-foreground"
          />
          <Text class="text-xs font-medium text-muted-foreground">Tags (comma-separated)</Text>
          <Input
            testID="composer-tags"
            value={props.tagsText}
            placeholder="rust, hybrid, live"
            onChange={({ value }) => props.onTagsChange(value)}
            class="h-9 rounded-lg border border-border bg-background px-3 text-xs text-foreground"
          />
        </View>

        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Category:</Text>
          {CATEGORIES.filter((c) => c !== "/docs").map((cat) => (
            <PillButton
              label={cat}
              active={props.category === cat}
              tone="good"
              onPress={() => props.onCategoryChange(cat)}
            />
          ))}
        </View>

        <View class="flex-row flex-wrap items-center gap-1.5">
          <Text class="text-[11px] font-medium text-muted-foreground pr-1">Embedding Profile:</Text>
          {(["hybrid", "lexical", "vector", "cjk"] as VectorPreset[]).map((key) => (
            <PillButton
              label={VECTOR_PRESETS[key].label}
              active={props.preset === key}
              tone="accent"
              onPress={() => props.onPresetChange(key)}
            />
          ))}
        </View>

        <View class="flex-row flex-wrap items-center gap-2 pt-1">
          <View role="button" onPress={props.onSubmit} class="rounded-lg bg-primary px-4 py-2">
            <Text class="text-xs font-semibold text-primary-foreground">Index & Commit</Text>
          </View>
          <View
            role="button"
            onPress={props.onResetCorpus}
            class="rounded-lg border border-border bg-secondary px-3 py-2"
          >
            <Text class="text-xs font-medium text-secondary-foreground">Reset Seed Corpus</Text>
          </View>
        </View>

        {props.notice ? <EmptyState message={props.notice} /> : null}
      </SectionCard>

      <SectionCard
        title={`Committed Corpus (${props.corpusDocs.length})`}
        subtitle={`Live snapshot of all documents currently committed in ${props.activeEngine}`}
      >
        {props.corpusDocs.length === 0 ? (
          <EmptyState message="Index is empty. Add a document above or click Reset Seed Corpus." />
        ) : (
          props.corpusDocs.map((hit) => (
            <View class="flex-row flex-wrap items-center justify-between gap-2 rounded-lg border border-border/60 bg-secondary/30 p-3">
              <View class="gap-0.5 flex-1 min-w-[200px]">
                <Text class="text-xs font-semibold text-foreground">{hit.document.title}</Text>
                <Text class="text-[11px] text-muted-foreground">
                  {`${hit.id} · ${hit.document.category ?? "/"} · tags: ${hit.document.tags.join(", ") || "none"}`}
                </Text>
              </View>
              <View
                role="button"
                onPress={() => props.onDeleteDoc(hit.id)}
                class="rounded-md border border-rose-500/35 bg-rose-500/15 px-2.5 py-1"
              >
                <Text class="text-[11px] font-medium text-rose-600">{`Delete ${hit.id}`}</Text>
              </View>
            </View>
          ))
        )}
      </SectionCard>
    </View>
  );
}

function CompareTab(props: {
  query: string;
  queryKind: QueryKind;
  lexicalMode: SearchMode;
  fusion: FusionStrategy;
  comparisons: Array<{ engine: SearchEngineKind; stats: IndexStats; response: SearchResponse }>;
}) {
  return (
    <View class="gap-4">
      <SectionCard
        title="Cross-Engine Parity Benchmark"
        subtitle={`Executing "${props.query || "(match-all)"}" (${props.queryKind} / ${props.fusion}) across all 3 local engines`}
        badge="3 Engines"
        badgeTone="accent"
      >
        <View class="flex-row flex-wrap gap-3">
          {props.comparisons.map((entry) => {
            const top = entry.response.hits[0];
            return (
              <View class="min-w-[220px] flex-1 rounded-xl border border-border bg-secondary/30 p-3.5 gap-2">
                <View class="flex-row items-center justify-between">
                  <Text class="text-sm font-semibold text-foreground">{entry.engine}</Text>
                  <Badge label={`${entry.response.tookMs.toFixed(2)} ms`} tone="good" />
                </View>
                <KeyValueRow label="Docs / Vectors" value={`${entry.stats.documentCount} / ${entry.stats.vectorCount}`} />
                <KeyValueRow label="Matched Hits" value={`${entry.response.totalHits}`} />
                <KeyValueRow label="Top Hit" value={top ? top.id : "none"} />
                <KeyValueRow label="Top Score" value={top ? top.score.toFixed(4) : "-"} />
              </View>
            );
          })}
        </View>
      </SectionCard>
    </View>
  );
}

function RemoteAdaptersTab(props: {
  remoteEngines: string[];
  fusion: FusionStrategy;
  onFusionChange: (f: FusionStrategy) => void;
}) {
  const fusedPreview = fuseRankings(
    [
      { id: "doc-hybrid-zh", score: 0.94 },
      { id: "doc-tantivy-en", score: 0.88 },
      { id: "doc-cjk-multilingual", score: 0.72 },
    ],
    [
      { id: "doc-vector-hnsw", score: 0.97 },
      { id: "doc-hybrid-zh", score: 0.91 },
      { id: "doc-cjk-multilingual", score: 0.79 },
    ],
    {
      strategy: props.fusion,
      rrfK: 60,
      lexicalWeight: props.fusion === "rrf" ? 1.0 : 0.5,
      vectorWeight: props.fusion === "rrf" ? 1.0 : 0.5,
    },
  );
  const maxPreview = fusedPreview.reduce((acc, c) => Math.max(acc, c.score), 0);

  return (
    <View class="gap-4">
      <View class="flex-row flex-wrap gap-3">
        <View class="min-w-[260px] flex-1">
          <SectionCard
            title="MeilisearchClient"
            subtitle="Pure-Rust rustls REST adapter for remote full-text search"
            badge={props.remoteEngines.includes("meilisearch") ? "Compiled" : "Disabled"}
            badgeTone={props.remoteEngines.includes("meilisearch") ? "good" : "neutral"}
          >
            <KeyValueRow label="Health" value="GET /health" />
            <KeyValueRow label="Upsert Docs" value="POST /indexes/:uid/documents" />
            <KeyValueRow label="Delete Doc" value="DELETE /indexes/:uid/documents/:id" />
            <KeyValueRow label="Search" value="POST /indexes/:uid/search" />
            <KeyValueRow label="Sandbox Gate" value="capabilities.network (per-URL)" />
          </SectionCard>
        </View>
        <View class="min-w-[260px] flex-1">
          <SectionCard
            title="QdrantClient"
            subtitle="Pure-Rust rustls REST adapter for remote ANN vector search"
            badge={props.remoteEngines.includes("qdrant") ? "Compiled" : "Disabled"}
            badgeTone={props.remoteEngines.includes("qdrant") ? "good" : "neutral"}
          >
            <KeyValueRow label="Health" value="GET /healthz" />
            <KeyValueRow label="Collection" value="PUT /collections/:name" />
            <KeyValueRow label="Upsert Points" value="PUT /collections/:name/points?wait=true" />
            <KeyValueRow label="ANN Search" value="POST /collections/:name/points/search" />
            <KeyValueRow label="Redirect Policy" value="max_redirects(0) (SSRF safe)" />
          </SectionCard>
        </View>
      </View>

      <SectionCard
        title="Cross-Engine Fusion Lab (Meilisearch + Qdrant)"
        subtitle="Live fuseRankings() preview merging remote lexical and vector candidates"
        badge={props.fusion.toUpperCase()}
        badgeTone="accent"
      >
        <View class="flex-row gap-2 pb-1">
          <PillButton
            label="RRF (k=60)"
            active={props.fusion === "rrf"}
            tone="accent"
            onPress={() => props.onFusionChange("rrf")}
          />
          <PillButton
            label="Weighted Linear"
            active={props.fusion === "linear"}
            tone="accent"
            onPress={() => props.onFusionChange("linear")}
          />
        </View>
        {fusedPreview.map((cand, idx) => (
          <View class="rounded-lg border border-border/60 bg-secondary/30 p-3 gap-1.5">
            <View class="flex-row items-center justify-between gap-2">
              <Text class="text-xs font-semibold text-foreground">{`#${idx + 1} ${cand.id}`}</Text>
              <Text class="text-[11px] text-muted-foreground">
                {`Lex: ${cand.lexicalScore?.toFixed(2) ?? "-"} · Vec: ${cand.vectorScore?.toFixed(2) ?? "-"}`}
              </Text>
            </View>
            <MeterBar
              percent={maxPreview > 0 ? (cand.score / maxPreview) * 100 : 0}
              tone={idx === 0 ? "good" : "accent"}
              label="Fused Score"
              valueLabel={cand.score.toFixed(4)}
              height={5}
            />
          </View>
        ))}
      </SectionCard>
    </View>
  );
}

function App() {
  const info = engineInfo();
  const indexes: Record<SearchEngineKind, SearchIndex> = {
    tantivy: buildSeededIndex("tantivy"),
    sqliteFts5: buildSeededIndex("sqliteFts5"),
    memoryBm25: buildSeededIndex("memoryBm25"),
  };

  cleanup(() => {
    for (const kind of ENGINES) {
      indexes[kind].close();
    }
  });

  const activeTab = signal<TabId>("workbench");
  const activeEngine = signal<SearchEngineKind>("tantivy");
  const query = signal<string>("混合搜索");
  const queryKind = signal<QueryKind>("hybrid");
  const lexicalMode = signal<SearchMode>("standard");
  const fusion = signal<FusionStrategy>("rrf");
  const selectedCategory = signal<string>("/docs");
  const revision = signal<number>(0);

  const composerTitle = signal<string>("Zero-Copy Streaming Search");
  const composerBody = signal<string>("Incremental document committed via Live Composer with CJK and vector recall.");
  const composerTags = signal<string>("live, rust, hybrid");
  const composerCategory = signal<string>("/docs/guides");
  const composerPreset = signal<VectorPreset>("hybrid");
  const composerNotice = signal<string | null>(null);
  let docSeq = 1;

  const isCompact = computed(() => windowSize().width < (platform.desktop ? 760 : 900));

  const stats = computed(() => {
    revision();
    return indexes[activeEngine()].stats();
  });

  const queryOutcome = computed(() => {
    revision();
    return runQuerySafe(
      indexes[activeEngine()],
      query(),
      queryKind(),
      lexicalMode(),
      fusion(),
      selectedCategory(),
    );
  });

  const corpusDocs = computed(() => {
    revision();
    return indexes[activeEngine()].search("", { limit: 50, includeSnippets: false }).hits;
  });

  const comparisons = computed(() => {
    revision();
    const q = query();
    const kind = queryKind();
    const mode = lexicalMode();
    const f = fusion();
    return ENGINES.map((eng) => {
      const idx = indexes[eng];
      return {
        engine: eng,
        stats: idx.stats(),
        response: runQuerySafe(idx, q, kind, mode, f, "/docs").response,
      };
    });
  });

  const addQuickLiveDoc = () => {
    const index = indexes[activeEngine()];
    index.upsert({
      id: "doc-live-note",
      title: "Live Indexed Release Note",
      body: "Incremental upsert committed at runtime with instant reader visibility.",
      tags: ["live", "rust"],
      category: "/docs/guides",
      timestamp: 1700000999,
      vector: [0.6, 0.7, 0.3, 0.2],
    });
    index.commit();
    revision.set(revision() + 1);
  };

  const submitComposerDoc = () => {
    const title = composerTitle().trim();
    const body = composerBody().trim();
    if (!title || !body) {
      composerNotice.set("Title and body are required.");
      return;
    }
    const id = `doc-custom-${docSeq++}`;
    const tags = composerTags()
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    const index = indexes[activeEngine()];
    index.upsert({
      id,
      title,
      body,
      tags,
      category: composerCategory(),
      timestamp: Math.floor(Date.now() / 1000),
      vector: VECTOR_PRESETS[composerPreset()].vec,
    });
    index.commit();
    composerNotice.set(`Committed ${id} to ${activeEngine()}.`);
    revision.set(revision() + 1);
  };

  const deleteCorpusDoc = (id: string) => {
    const index = indexes[activeEngine()];
    index.delete(id);
    index.commit();
    composerNotice.set(`Deleted ${id} from ${activeEngine()}.`);
    revision.set(revision() + 1);
  };

  const resetCorpus = () => {
    const index = indexes[activeEngine()];
    index.clear();
    index.upsertBatch(SEED_DOCS);
    index.commit();
    composerNotice.set(`Reset ${activeEngine()} to 4 seed documents.`);
    revision.set(revision() + 1);
  };

  const navTabs = (): Array<{ id: TabId; label: string; count?: string }> => [
    { id: "workbench", label: "Hybrid Search", count: `${queryOutcome().response.totalHits}` },
    { id: "composer", label: "Live Composer", count: `${stats().documentCount}` },
    { id: "compare", label: "Engine Compare", count: `${info.localEngines.length}` },
    { id: "remote", label: "Remote Adapters", count: `${info.remoteEngines.length}` },
  ];

  const renderContent = () => {
    const tab = activeTab();
    if (tab === "workbench") {
      const outcome = queryOutcome();
      return (
        <WorkbenchTab
          stats={stats()}
          activeEngine={activeEngine()}
          query={query()}
          queryKind={queryKind()}
          lexicalMode={lexicalMode()}
          fusion={fusion()}
          selectedCategory={selectedCategory()}
          response={outcome.response}
          error={outcome.error}
          onEngineChange={(eng) => activeEngine.set(eng)}
          onQueryChange={(q) => query.set(q)}
          onQueryKindChange={(k) => queryKind.set(k)}
          onLexicalModeChange={(m) => lexicalMode.set(m)}
          onFusionChange={(f) => fusion.set(f)}
          onCategoryChange={(c) => selectedCategory.set(c)}
        />
      );
    }
    if (tab === "composer") {
      return (
        <ComposerTab
          activeEngine={activeEngine()}
          stats={stats()}
          title={composerTitle()}
          body={composerBody()}
          tagsText={composerTags()}
          category={composerCategory()}
          preset={composerPreset()}
          notice={composerNotice()}
          corpusDocs={corpusDocs()}
          onTitleChange={(v) => composerTitle.set(v)}
          onBodyChange={(v) => composerBody.set(v)}
          onTagsChange={(v) => composerTags.set(v)}
          onCategoryChange={(v) => composerCategory.set(v)}
          onPresetChange={(v) => composerPreset.set(v)}
          onSubmit={submitComposerDoc}
          onDeleteDoc={deleteCorpusDoc}
          onResetCorpus={resetCorpus}
        />
      );
    }
    if (tab === "compare") {
      return (
        <CompareTab
          query={query()}
          queryKind={queryKind()}
          lexicalMode={lexicalMode()}
          fusion={fusion()}
          comparisons={comparisons()}
        />
      );
    }
    return (
      <RemoteAdaptersTab
        remoteEngines={info.remoteEngines}
        fusion={fusion()}
        onFusionChange={(f) => fusion.set(f)}
      />
    );
  };

  return (
    <View class="flex-1 bg-background">
      <View class="border-b border-border bg-card px-5 py-3.5 gap-3">
        <View class="flex-row flex-wrap items-center justify-between gap-2">
          <View class="gap-0.5 flex-1 min-w-[220px]">
            <Text class="text-lg font-semibold text-foreground">Hybrid Search Workbench</Text>
            <Text class="text-xs text-muted-foreground">
              {`${info.name} ${info.version} · Active: ${stats().engine} · Docs: ${stats().documentCount} · Vectors: ${stats().vectorCount} (${stats().vectorDimension ?? 0}d ${stats().vectorMetric})`}
            </Text>
          </View>
          <View class="flex-row flex-wrap gap-1.5">
            <Badge label={info.tokenizer} tone="accent" />
            <Badge label={info.cjkSupport ? "CJK Ready" : "ASCII"} tone="good" />
            <Badge label={`Remote: ${info.remoteEngines.join(" + ")}`} />
          </View>
        </View>

        <View class="flex-row items-center gap-2">
          <View class="flex-1">
            <Input
              testID="search-input"
              value={query()}
              placeholder="Search English, 中文, 日本語, 한국어 or +must -exclude..."
              onChange={({ value }) => query.set(value)}
              class="h-8 rounded-lg border border-border bg-background px-3 text-xs text-foreground"
            />
          </View>
          <View
            role="button"
            onPress={() => query.set("")}
            class="rounded-lg border border-border bg-secondary px-3 py-1.5"
          >
            <Text class="text-xs font-medium text-secondary-foreground">Clear</Text>
          </View>
          <View role="button" onPress={addQuickLiveDoc} class="rounded-lg bg-primary px-3.5 py-1.5">
            <Text class="text-xs font-semibold text-primary-foreground">Add Live Doc</Text>
          </View>
        </View>
      </View>

      {isCompact() ? (
        <View class="flex-1">
          <View class="border-b border-border bg-card/60 px-4 py-2">
            <View class="flex-row flex-wrap gap-1.5">
              {navTabs().map((tab) => (
                <NavItem
                  label={tab.label}
                  count={tab.count}
                  active={activeTab() === tab.id}
                  compact
                  onPress={() => activeTab.set(tab.id)}
                />
              ))}
            </View>
          </View>
          <Scroll class="flex-1">
            <View class="p-4 pb-[env(safe-area-inset-bottom)]">{renderContent()}</View>
          </Scroll>
        </View>
      ) : (
        <View class="flex-1 flex-row">
          <View class="w-56 border-r border-border bg-card/50 p-3 gap-1.5">
            <Text class="px-2 pb-1 text-[11px] font-semibold text-muted-foreground">WORKBENCH</Text>
            {navTabs().map((tab) => (
              <NavItem
                label={tab.label}
                count={tab.count}
                active={activeTab() === tab.id}
                compact={false}
                onPress={() => activeTab.set(tab.id)}
              />
            ))}
          </View>
          <Scroll class="flex-1">
            <View class="p-5">{renderContent()}</View>
          </Scroll>
        </View>
      )}
    </View>
  );
}

mount(() => (
  <Window id="main" title="nsh-search Multi-Engine Hybrid Workbench" width={1080} height={740}>
    {App}
  </Window>
));
