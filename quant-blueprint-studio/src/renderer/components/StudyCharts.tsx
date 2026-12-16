import { useEffect, useRef } from "react";
import type { StudyReport } from "../types/blueprint";

type Chart = StudyReport["charts"][number] & { in_report?: boolean };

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

function ChartPanel({ chart }: { chart: Chart }) {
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
      const all: number[] = [];
      const traces = chart.series.map((name, k) => {
        const rows = chart.rows.filter(
          (r) => num(r[name]) !== null && r[chart.x_key] !== undefined,
        );
        const xs = rows.map((r) => r[chart.x_key]);
        const ys = rows.map((r) => r[name] as number);
        ys.forEach((v) => all.push(v));
        const color = PALETTE[k % PALETTE.length];
        const base = {
          name: pretty(name),
          x: xs,
          y: ys,
          hovertemplate: `${pretty(name)}<br>${pretty(chart.x_key)}: %{x}<br>%{y:.5g}<extra></extra>`,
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
        if (type === "scatter")
          return {
            ...base,
            type: "scatter",
            mode: "markers",
            marker: { color, size: 7, line: { color: "#0d1622", width: 0.5 } },
          };
        return {
          ...base,
          type: "scatter",
          mode: many ? "lines" : "lines+markers",
          line: { color, width: 2.4 },
          marker: { color, size: 6 },
          connectgaps: true,
          ...(type === "area"
            ? { fill: "tozeroy", fillcolor: color + "22" }
            : {}),
        };
      });
      const positive = all.filter((v) => v > 0);
      const useLog =
        !bar &&
        positive.length === all.length &&
        all.length > 3 &&
        Math.max(...all) / Math.min(...all) > 1000;
      const range = useLog ? undefined : robustRange(all);
      const names = chart.rows.map((r) => String(r[chart.x_key]));
      const long = bar && names.some((n) => n.length > 12);
      Plotly.newPlot(
        el,
        traces,
        {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "#0d1622",
          font: { color: "#c4d0e0" },
          height: 360,
          margin: { l: 64, r: 20, t: 14, b: long ? 120 : 92 },
          barmode: "group",
          xaxis: {
            ...AXIS,
            title: { text: pretty(chart.x_key) },
            tickangle: long ? -30 : undefined,
            type: bar ? "category" : undefined,
          },
          yaxis: {
            ...AXIS,
            title: {
              text:
                chart.series.length === 1 ? pretty(chart.series[0]) : "valor",
            },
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
  const shown = charts.filter((c) => !c.in_report && c.rows.length > (c.chart_type === "bar" ? 0 : 1));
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
