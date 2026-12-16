import { useEffect, useRef } from "react";
import type { StudyReport } from "../types/blueprint";

export type PlotlyChart = StudyReport["charts"][number] & {
  in_report?: boolean;
  colors?: Record<string, string>;
  labels?: Record<string, string>;
  y_scale?: "linear" | "log";
  scatter_columns?: string[];
  line_rows?: Record<string, string | number>[];
  percent?: boolean;
};
type Chart = PlotlyChart;

const PALETTE = [
  "#4cc9f0",
  "#f72585",
  "#b5e48c",
  "#ffd166",
  "#9d4edd",
  "#ff9f1c",
  "#2ec4b6",
  "#e76f51",
  "#90be6d",
  "#c77dff",
];
const AXIS = {
  gridcolor: "#223246",
  zerolinecolor: "#3a5068",
  linecolor: "#30445a",
  tickfont: { color: "#8ea6bd", size: 11 },
};

const pretty = (s: string) => s.replace(/_/g, " ");
const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;

/** Rango robusto: si unos pocos valores extremos aplastan la serie, recorta a p2–p98 con margen. */
function robustRange(values: number[]): [number, number] | undefined {
  if (values.length < 8) return undefined;
  const s = [...values].sort((a, b) => a - b);
  const q = (p: number) =>
    s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  const lo = q(0.02),
    hi = q(0.98),
    span = hi - lo || Math.abs(hi) || 1;
  const fullSpan = s[s.length - 1] - s[0];
  if (fullSpan <= 4 * span) return undefined;
  return [lo - span * 0.5, hi + span * 0.5];
}

export function ChartPanel({ chart }: { chart: Chart }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let alive = true;
    let loaded: typeof import("plotly.js-dist-min").default | null = null;
    const el = root.current;
    if (!el) return;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (!alive) return;
      loaded = Plotly;
      const type = chart.chart_type;
      const bar = type === "bar" || type === "histogram";
      const many = chart.rows.length > 60;
      // La media móvil sólo ayuda en series ruidosas de estudio (pérdida por época). Precios, indicadores y curvas de capital se dibujan tal cual.
      const src = (chart as { source?: string }).source;
      // Sólo la pérdida por época (muy ruidosa) lleva media móvil; precios, volumen e indicadores se muestran tal cual.
      const smooth =
        (src === undefined || src === "study") && chart.x_key === "epoch";
      const xs0 = chart.rows.map((r) => String(r[chart.x_key]));
      const dateLike =
        xs0.length > 0 && xs0.every((v) => /^\d{4}-\d{2}-\d{2}/.test(v));
      const timeLike = dateLike && xs0.some((v) => v.length > 10);
      // Datos intradía: eje por categorías (sin huecos de noche y fin de semana) con pocas marcas legibles.
      const categorical = timeLike || (bar && !dateLike);
      const all: number[] = [];
      const asScatter = (name: string) =>
        type === "scatter" ||
        (type === "scatter_line" &&
          (chart.scatter_columns ?? ["actual"]).includes(name));
      const traces = chart.series.map((name, k) => {
        const source =
          type === "scatter_line" && !asScatter(name) && chart.line_rows
            ? chart.line_rows
            : chart.rows;
        const rows = source.filter(
          (r) => num(r[name]) !== null && r[chart.x_key] !== undefined,
        );
        const xs = rows.map((r) => r[chart.x_key]);
        const ys = rows.map((r) => r[name] as number);
        ys.forEach((v) => all.push(v));
        const color = chart.colors?.[name] ?? PALETTE[k % PALETTE.length];
        const label = chart.labels?.[name] ?? pretty(name);
        const base = {
          name: label,
          x: xs,
          y: ys,
          hovertemplate: bar
            ? `${label}<br>${pretty(chart.x_key)}: %{x}<br>%{y:.5g}<extra></extra>`
            : `${label}: %{y:.5g}<extra></extra>`, // modo unificado: el eje x ya encabeza la carátula
        };
        if (bar)
          return {
            ...base,
            type: "bar",
            marker: { color },
            text: ys.map((v) =>
              Math.abs(v) < 1e4
                ? Number(v.toPrecision(3)).toString()
                : v.toExponential(1),
            ),
            textposition: "outside",
            cliponaxis: false,
          };
        if (asScatter(name))
          return {
            ...base,
            type: "scatter",
            mode: "markers",
            marker: { color, size: 7, line: { color: "#0d1622", width: 0.5 } },
          };
        const noisy = smooth && rows.length > 200;
        return {
          ...base,
          type: "scatter",
          mode: many ? "lines" : "lines+markers",
          line: {
            color,
            width: type === "candlestick" ? 1.2 : noisy ? 1 : 2.4,
            dash: type === "candlestick" && name === "Close" ? "dot" : "solid",
          },
          opacity: noisy ? 0.55 : 1,
          marker: { color, size: 6 },
          connectgaps: true,
          ...(type === "area"
            ? { fill: "tozeroy", fillcolor: color + "22" }
            : {}),
        };
      });
      // Series largas y ruidosas (pérdida por época): se añade la media móvil para ver la tendencia.
      if (smooth && !bar && type !== "scatter" && chart.rows.length > 200) {
        const extra: unknown[] = [];
        traces.forEach((t, k) => {
          if (asScatter(chart.series[k])) return;
          const y = (t as { y: number[] }).y;
          const x = (t as { x: unknown[] }).x;
          const w = Math.max(5, Math.round(y.length / 40));
          const m: number[] = [];
          let acc = 0;
          for (let i = 0; i < y.length; i++) {
            acc += y[i];
            if (i >= w) acc -= y[i - w];
            if (i >= w - 1) m.push(acc / w);
          }
          extra.push({
            type: "scatter",
            mode: "lines",
            name: `${(t as { name: string }).name} (media móvil ${w})`,
            x: x.slice(w - 1),
            y: m,
            line: {
              color:
                chart.colors?.[chart.series[k]] ?? PALETTE[k % PALETTE.length],
              width: 3.2,
            },
            hovertemplate: `media móvil ${w}<br>%{y:.5g}<extra></extra>`,
          });
        });
        traces.push(...(extra as typeof traces));
      }
      if (type === "candlestick") {
        const c = chart.rows.filter(
          (r) =>
            ["Open", "High", "Low", "Close"].every((k) => num(r[k]) !== null) &&
            r[chart.x_key] !== undefined,
        );
        c.forEach((r) => {
          all.push(r.High as number, r.Low as number);
        });
        traces.unshift({
          type: "candlestick",
          name: "Velas (OHLC)",
          x: c.map((r) => r[chart.x_key]),
          open: c.map((r) => r.Open),
          high: c.map((r) => r.High),
          low: c.map((r) => r.Low),
          close: c.map((r) => r.Close),
          increasing: {
            line: { color: "#2ee6a6", width: 1.5 },
            fillcolor: "#2ee6a6",
          },
          decreasing: {
            line: { color: "#ff5c5c", width: 1.5 },
            fillcolor: "#ff5c5c",
          },
          hoverinfo: "x+y",
        } as unknown as (typeof traces)[number]);
      }
      const positive = all.filter((v) => v > 0);
      const sorted = [...positive].sort((a, b) => a - b);
      const spiky =
        sorted.length > 200 &&
        sorted.length === all.length &&
        sorted[sorted.length - 1] / sorted[Math.floor(sorted.length / 2)] > 15;
      const useLog =
        chart.y_scale === "log" ||
        (!bar &&
          positive.length === all.length &&
          all.length > 3 &&
          (spiky || Math.max(...all) / Math.min(...all) > 1000));
      let range = useLog ? undefined : robustRange(all);
      // Velas: con cientos de barras el cuerpo mide menos de un píxel. Se abre en las últimas 120 y el usuario puede alejar/desplazar.
      let xRange: [unknown, unknown] | undefined;
      if (type === "candlestick" && chart.rows.length > 150) {
        const tail = chart.rows.slice(-120);
        const n0 = chart.rows.length;
        xRange = timeLike
          ? [n0 - 120 - 0.5, n0 - 0.5]
          : [tail[0][chart.x_key], tail[tail.length - 1][chart.x_key]];
        const vals: number[] = [];
        tail.forEach((r) => {
          ["High", "Low", ...chart.series].forEach((k) => {
            const v = num(r[k]);
            if (v !== null) vals.push(v);
          });
        });
        const lo = Math.min(...vals);
        const hi = Math.max(...vals);
        range = useLog
          ? undefined
          : [lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05];
      }
      const names = chart.rows.map((r) => String(r[chart.x_key]));
      const long = bar && names.some((n) => n.length > 12);
      Plotly.newPlot(
        el,
        traces,
        {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "#0d1622",
          font: { color: "#c4d0e0" },
          hoverlabel: {
            bgcolor: "#0b1522",
            bordercolor: "#4da3ff",
            font: { color: "#f1f6fc", size: 12 },
            align: "left",
          },
          height: 360,
          margin: { l: 64, r: 20, t: 14, b: long ? 120 : 92 },
          barmode: "group",
          xaxis: {
            ...AXIS,
            rangeslider: { visible: false },
            range: xRange,
            title: { text: pretty(chart.x_key) },
            tickangle: long ? -30 : undefined,
            type: categorical ? "category" : undefined,
            nticks: categorical && xs0.length > 12 ? 8 : undefined,
          },
          yaxis: {
            ...AXIS,
            title: {
              text:
                chart.series.length === 1
                  ? (chart.labels?.[chart.series[0]] ?? pretty(chart.series[0]))
                  : "valor",
            },
            tickformat: chart.percent ? ".0%" : undefined,
            type: useLog ? "log" : "linear",
            range,
          },
          showlegend: chart.series.length > 1,
          legend: {
            orientation: "h",
            x: 0,
            y: -0.3,
            font: { size: 13, color: "#e8eef5" },
          },
          hovermode: bar ? "closest" : "x unified",
        },
        { responsive: true, displaylogo: false },
      );
    });
    return () => {
      alive = false;
      if (loaded && el) loaded.purge(el);
    };
  }, [chart]);
  return <div ref={root} role="img" aria-label={chart.title} />;
}

/** Gráficos de un estudio con reporte estructurado: Plotly con ejes rotulados, leyenda, zoom y escala log/recorte automáticos. */
export function StudyCharts({ charts }: { charts: Chart[] }) {
  const shown = charts.filter(
    (c) => !c.in_report && c.rows.length > (c.chart_type === "bar" ? 0 : 1),
  );
  if (!shown.length) return null;
  return (
    <section className="study-charts" aria-label="Gráficos del estudio">
      {shown.map((c, i) => (
        <figure key={`${c.title}:${i}`}>
          <figcaption>
            <strong>{c.title}</strong>
            <small>
              {c.rows.length} observaciones · clic en la leyenda para ocultar
              una serie · arrastra para acercar
            </small>
          </figcaption>
          <ChartPanel chart={c} />
        </figure>
      ))}
    </section>
  );
}
