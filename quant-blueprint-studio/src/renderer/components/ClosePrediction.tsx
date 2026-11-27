import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { LiveTick } from "./LiveDashboard";

interface Props {
  ticks: LiveTick[];
  /** seconds left in the current window, already corrected for the age of the last snapshot */
  toClose: number | null;
}

const pct = (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
const usd = (v: number | null | undefined) =>
  v == null ? "—" : "$" + v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const clock = (s: number | null | undefined) => {
  if (s == null) return "—";
  const t = Math.max(0, Math.round(s));
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
};

/** Final prediction reached for a window = the last cycle seen before it closed. */
function lastBySlug(ticks: LiveTick[]) {
  const out = new Map<string, LiveTick>();
  for (const t of ticks) if (t.market?.slug && t.decisions[0]) out.set(t.market.slug, t);
  return out;
}

/**
 * "Predicción al cierre": what LAYA UP/DOWN expects at the end of the current window and how
 * that call moved cycle after cycle. The chart restarts with every new window; the previous
 * window's call is then checked against the real outcome once it resolves.
 */
export function ClosePrediction({ ticks, toClose }: Props) {
  const last = ticks[ticks.length - 1];
  const m = last?.market;
  const d = last?.decisions[0];
  if (!m || !d) return null;

  const startMs = d.window_start ? Date.parse(d.window_start) : m.start ? Date.parse(m.start) : null;
  const span = (d.buckets_total ?? 1) * (d.bucket_s ?? 60) || 300;
  const path = ticks
    .filter((t) => t.market?.slug === m.slug && t.decisions[0])
    .map((t) => ({
      t: startMs ? (Date.parse(t.market!.fetched_at) - startMs) / 1000 : 0,
      "P(UP) LAYA": t.decisions[0].probability_up,
      "P(UP) mercado": t.decisions[0].p_market ?? null,
    }))
    .filter((r) => r.t >= 0);
  const first = path[0]?.["P(UP) LAYA"];
  const move = first == null ? null : d.probability_up - first;
  const side = d.decision;
  const sideP = side === "UP" ? d.probability_up : 1 - d.probability_up;
  const u = m.underlying;

  // previous windows of this session: last call vs real outcome (from online learning, when resolved)
  const outcomes = new Map((d.learning?.history ?? []).map((e) => [e.slug, e.outcome]));
  const finals = [...lastBySlug(ticks).entries()].filter(([slug]) => slug !== m.slug);
  const scored = finals
    .map(([slug, t]) => ({ slug, call: t.decisions[0].decision, p: t.decisions[0].probability_up, outcome: outcomes.get(slug) }))
    .filter((r) => r.outcome);
  const hits = scored.filter((r) => r.call === r.outcome).length;
  const prev = finals[finals.length - 1];
  const prevOutcome = prev ? outcomes.get(prev[0]) : undefined;

  return (
    <div className={`close-prediction ${side === "UP" ? "up" : "down"}`}>
      <div className="cp-main">
        <span className="label">Predicción al cierre · ventana {d.horizon}</span>
        <span className="cp-side">
          {side === "UP" ? "▲" : "▼"} {side} <span className="cp-pct">{pct(sideP)}</span>
        </span>
        <span className="muted">
          P(UP) {pct(d.probability_up)}
          {move != null && path.length > 1 && ` · ${move >= 0 ? "+" : ""}${(move * 100).toFixed(1)} pts desde el inicio`}
        </span>
        <span className="cp-clock">cierra en {clock(toClose)}</span>
        <span className="muted">
          {usd(u?.spot)} frente a {usd(u?.price_to_beat)} · {u?.leading ? `si cerrara ahora: ${u.leading}` : "sin subyacente"}
        </span>
        <span className={`cp-action ${d.action?.toLowerCase() ?? ""}`}>
          {d.action ?? "—"} · riesgo {pct(d.risk_high_volatility, 0)}
          {d.risk_source ? ` (${d.risk_source === "distance" ? "distancia" : d.risk_source})` : ""}
        </span>
      </div>
      <div className="cp-chart">
        <ResponsiveContainer width="100%" height={150}>
          <LineChart data={path}>
            <CartesianGrid strokeDasharray="3 3" stroke="#ffffff14" />
            <XAxis dataKey="t" type="number" domain={[0, span]} tick={{ fontSize: 10 }} tickFormatter={(v: number) => clock(v)} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} width={38} />
            <Tooltip labelFormatter={(v) => `${clock(Number(v))} de ${clock(span)}`} formatter={(v) => pct(Number(v))} />
            <ReferenceLine y={0.5} stroke="#888" strokeDasharray="4 4" />
            <Line type="monotone" dataKey="P(UP) LAYA" stroke={side === "UP" ? "#9ece6a" : "#f7768e"} strokeWidth={2} dot isAnimationActive={false} />
            <Line type="monotone" dataKey="P(UP) mercado" stroke="#7aa2f7" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
        <div className="cp-foot muted">
          {prev
            ? `Ventana anterior: predijo ${prev[1].decisions[0].decision} ${pct(prev[1].decisions[0].probability_up)} · ` +
              (prevOutcome ? `resultado ${prevOutcome} ${prev[1].decisions[0].decision === prevOutcome ? "✓" : "✗"}` : "pendiente de resolución")
            : "El gráfico se reinicia al empezar cada ventana."}
          {scored.length > 0 && ` · sesión ${hits}/${scored.length} aciertos`}
        </div>
      </div>
    </div>
  );
}
