import { type JSX, Text, View } from "nsh";
import type { SearchHit } from "nsh-search";

export type BadgeTone = "neutral" | "accent" | "good" | "warn" | "danger";

const BADGE_BG: Record<BadgeTone, string> = {
  neutral: "bg-secondary border-border",
  accent: "bg-primary/15 border-primary/30",
  good: "bg-emerald-500/15 border-emerald-500/35",
  warn: "bg-amber-500/15 border-amber-500/35",
  danger: "bg-rose-500/15 border-rose-500/35",
};

const BADGE_TEXT: Record<BadgeTone, string> = {
  neutral: "text-secondary-foreground",
  accent: "text-primary",
  good: "text-emerald-600",
  warn: "text-amber-600",
  danger: "text-rose-600",
};

export function Badge(props: { label: string; tone?: BadgeTone }) {
  return (
    <View class={`rounded-full border px-2.5 py-0.5 ${BADGE_BG[props.tone ?? "neutral"]}`}>
      <Text class={`text-[11px] font-medium ${BADGE_TEXT[props.tone ?? "neutral"]}`}>
        {props.label}
      </Text>
    </View>
  );
}

function meterFillColor(tone: BadgeTone): string {
  switch (tone) {
    case "danger":
      return "#e11d48";
    case "warn":
      return "#d97706";
    case "accent":
      return "#2563eb";
    case "good":
      return "#10b981";
    default:
      return "#64748b";
  }
}

export function MeterBar(props: {
  percent: number;
  tone?: BadgeTone;
  label?: string;
  valueLabel?: string;
  height?: number;
}) {
  const clamped = () =>
    Number.isFinite(props.percent) ? Math.max(0, Math.min(100, props.percent)) : 0;
  const tone = () => props.tone ?? "accent";
  const h = () => props.height ?? 6;
  return (
    <View class="gap-1">
      {props.label || props.valueLabel ? (
        <View class="flex-row items-center justify-between gap-2">
          <Text class="text-[11px] text-muted-foreground">{props.label ?? ""}</Text>
          <Text class="text-[11px] font-medium text-foreground">
            {props.valueLabel ?? `${clamped().toFixed(1)}%`}
          </Text>
        </View>
      ) : null}
      <View class="w-full overflow-hidden rounded-full bg-secondary" style={{ height: h() }}>
        <View
          style={{
            width: `${Math.max(clamped() > 0 ? 3 : 0, Math.round(clamped()))}%`,
            height: h(),
            backgroundColor: meterFillColor(tone()),
            borderRadius: 999,
          }}
        />
      </View>
    </View>
  );
}

export function KpiCard(props: {
  title: string;
  value: string;
  subtitle: string;
  badge?: string;
  badgeTone?: BadgeTone;
  meterPercent?: number;
  meterTone?: BadgeTone;
}) {
  return (
    <View class="min-w-[175px] flex-1 rounded-xl border border-border bg-card p-3.5 gap-1.5">
      <View class="flex-row items-center justify-between gap-2">
        <Text class="text-xs font-medium text-muted-foreground">{props.title}</Text>
        {props.badge ? <Badge label={props.badge} tone={props.badgeTone ?? "neutral"} /> : null}
      </View>
      <Text class="text-lg font-semibold text-foreground">{props.value}</Text>
      <Text class="text-[11px] text-muted-foreground">{props.subtitle}</Text>
      {props.meterPercent !== undefined ? (
        <MeterBar percent={props.meterPercent} tone={props.meterTone} height={5} />
      ) : null}
    </View>
  );
}

export function SectionCard(props: {
  title: string;
  subtitle?: string;
  badge?: string;
  badgeTone?: BadgeTone;
  children: JSX.Element | Array<JSX.Element | null | false>;
}) {
  return (
    <View class="rounded-xl border border-border bg-card p-4 gap-3">
      <View class="flex-row items-center justify-between gap-2">
        <View class="gap-0.5 flex-1">
          <Text class="text-sm font-semibold text-foreground">{props.title}</Text>
          {props.subtitle ? (
            <Text class="text-xs text-muted-foreground">{props.subtitle}</Text>
          ) : null}
        </View>
        {props.badge ? <Badge label={props.badge} tone={props.badgeTone ?? "neutral"} /> : null}
      </View>
      <View class="gap-2">{props.children}</View>
    </View>
  );
}

export function KeyValueRow(props: { label: string; value: string }) {
  return (
    <View class="flex-row items-center justify-between border-b border-border/60 py-1.5 gap-4">
      <Text class="text-xs text-muted-foreground">{props.label}</Text>
      <Text class="text-xs font-medium text-foreground">{props.value}</Text>
    </View>
  );
}

export function NavItem(props: {
  label: string;
  count?: string;
  active: boolean;
  compact: boolean;
  onPress: () => void;
}) {
  const activeStyle = () =>
    props.active ? "bg-primary border-primary" : "bg-secondary/70 border-border";
  const textClass = () =>
    props.active
      ? "text-xs font-semibold text-primary-foreground"
      : "text-xs font-medium text-secondary-foreground";
  const countClass = () =>
    props.active ? "text-[11px] text-primary-foreground/80" : "text-[11px] text-muted-foreground";

  return (
    <View
      role="button"
      accessibilityLabel={props.label}
      onPress={props.onPress}
      class={
        props.compact
          ? `flex-row items-center gap-1.5 rounded-full border px-3 py-1.5 ${activeStyle()}`
          : `flex-row items-center justify-between rounded-lg border px-3 py-2 ${activeStyle()}`
      }
    >
      <Text class={textClass()}>{props.label}</Text>
      {props.count ? <Text class={countClass()}>{props.count}</Text> : null}
    </View>
  );
}

export function PillButton(props: {
  label: string;
  count?: string;
  active: boolean;
  tone?: "primary" | "accent" | "good";
  onPress: () => void;
}) {
  const activeClass = () => {
    switch (props.tone) {
      case "good":
        return "border-emerald-600 bg-emerald-600";
      case "accent":
        return "border-indigo-600 bg-indigo-600";
      default:
        return "border-primary bg-primary";
    }
  };
  const activeText = () =>
    props.tone === "good" || props.tone === "accent" ? "text-white" : "text-primary-foreground";

  return (
    <View
      role="button"
      onPress={props.onPress}
      class={
        props.active
          ? `flex-row items-center gap-1.5 rounded-full border px-3 py-1 ${activeClass()}`
          : "flex-row items-center gap-1.5 rounded-full border border-border bg-secondary/70 px-3 py-1"
      }
    >
      <Text
        class={
          props.active
            ? `text-xs font-semibold ${activeText()}`
            : "text-xs font-medium text-secondary-foreground"
        }
      >
        {props.label}
      </Text>
      {props.count ? (
        <Text
          class={
            props.active
              ? `text-[11px] ${activeText()}`
              : "text-[11px] text-muted-foreground"
          }
        >
          {props.count}
        </Text>
      ) : null}
    </View>
  );
}

export function EmptyState(props: { message: string; tone?: "neutral" | "danger" }) {
  return (
    <View
      class={
        props.tone === "danger"
          ? "rounded-lg border border-rose-500/35 bg-rose-500/10 px-4 py-3"
          : "rounded-lg border border-border/70 bg-secondary/40 px-4 py-3"
      }
    >
      <Text
        class={props.tone === "danger" ? "text-xs text-rose-600" : "text-xs text-muted-foreground"}
      >
        {props.message}
      </Text>
    </View>
  );
}

export function SearchHitCard(props: {
  hit: SearchHit;
  rank: number;
  maxScore: number;
  maxLexicalScore: number;
}) {
  const h = props.hit;
  const fusedPct = props.maxScore > 0 ? (h.score / props.maxScore) * 100 : 0;
  const lexPct =
    h.lexicalScore !== undefined && h.lexicalScore !== null && props.maxLexicalScore > 0
      ? (h.lexicalScore / props.maxLexicalScore) * 100
      : undefined;
  const vecPct =
    h.vectorScore !== undefined && h.vectorScore !== null
      ? Math.max(0, Math.min(100, h.vectorScore * 100))
      : undefined;
  const highlightTerms = h.snippet
    ? Array.from(new Set(h.snippet.highlights.map((span) => span.text))).slice(0, 6)
    : [];

  return (
    <View class="rounded-xl border border-border bg-card p-4 gap-2.5">
      <View class="flex-row flex-wrap items-center justify-between gap-2">
        <View class="flex-row items-center gap-2 flex-1 min-w-[200px]">
          <Badge label={`#${props.rank}`} tone="accent" />
          <Text class="text-sm font-semibold text-foreground">{h.document.title}</Text>
        </View>
        <View class="flex-row flex-wrap gap-1.5">
          {h.document.category ? <Badge label={h.document.category} tone="good" /> : null}
          {h.document.hasVector ? (
            <Badge label={`${h.document.vectorDimension ?? 0}d vec`} tone="neutral" />
          ) : null}
        </View>
      </View>

      <Text class="text-[11px] text-muted-foreground">
        {`ID: ${h.id} · Score: ${h.score.toFixed(4)}${h.lexicalScore != null ? ` · BM25: ${h.lexicalScore.toFixed(3)}` : ""}${h.vectorScore != null ? ` · Cosine: ${h.vectorScore.toFixed(3)}` : ""}`}
      </Text>

      <View class="rounded-lg border border-border/60 bg-secondary/35 px-3 py-2.5 gap-1.5">
        <Text class="text-xs text-foreground">
          {h.snippet ? h.snippet.html : h.document.body}
        </Text>
        {highlightTerms.length > 0 ? (
          <View class="flex-row flex-wrap items-center gap-1 pt-0.5">
            <Text class="text-[10px] font-medium text-muted-foreground">Matched:</Text>
            {highlightTerms.map((term) => (
              <Badge label={term} tone="warn" />
            ))}
          </View>
        ) : null}
      </View>

      <View class="flex-row flex-wrap gap-3">
        <View class="min-w-[140px] flex-1">
          <MeterBar
            percent={fusedPct}
            tone="accent"
            label="Combined Rank"
            valueLabel={h.score.toFixed(4)}
            height={5}
          />
        </View>
        {lexPct !== undefined && h.lexicalScore != null ? (
          <View class="min-w-[140px] flex-1">
            <MeterBar
              percent={lexPct}
              tone="good"
              label="BM25 Lexical"
              valueLabel={h.lexicalScore.toFixed(3)}
              height={5}
            />
          </View>
        ) : null}
        {vecPct !== undefined && h.vectorScore != null ? (
          <View class="min-w-[140px] flex-1">
            <MeterBar
              percent={vecPct}
              tone="warn"
              label="HNSW Vector"
              valueLabel={`${(h.vectorScore * 100).toFixed(1)}%`}
              height={5}
            />
          </View>
        ) : null}
      </View>

      {h.document.tags.length > 0 ? (
        <View class="flex-row flex-wrap gap-1.5">
          {h.document.tags.map((tag) => (
            <Badge label={`#${tag}`} />
          ))}
        </View>
      ) : null}
    </View>
  );
}
