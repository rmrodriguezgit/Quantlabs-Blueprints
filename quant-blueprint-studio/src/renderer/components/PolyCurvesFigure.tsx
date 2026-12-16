import { useEffect, useRef, useState } from "react";

export type PolyCurvesData = {
  x: number[];
  y: number[];
  split: string[];
  grid: number[];
  best: number;
  curves: { degree: number; y: (number | null)[] }[];
};

/** Un color distinto por grado (paleta categórica legible sobre fondo oscuro). */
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
  "#f9c74f",
  "#43aa8b",
  "#f94144",
  "#577590",
  "#a8dadc",
];
const SPLIT_COLOR: Record<string, string> = {
  TR: "#5ad1a8",
  VA: "#ffd166",
  TE: "#ff7a90",
  muestra: "#8fb8ff",
};

/** Datos originales y la curva de cada grado con Plotly (zoom, hover y leyenda interactiva: clic oculta o aísla un grado). */
export function PolyCurvesFigure({ data }: { data: PolyCurvesData }) {
  const root = useRef<HTMLDivElement>(null);
  const plotly = useRef<typeof import("plotly.js-dist-min").default | null>(
    null,
  );
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  const nData = new Set(data.split).size;
  useEffect(() => {
    let alive = true;
    let watcher: ResizeObserver | null = null;
    let loaded: typeof import("plotly.js-dist-min").default | null = null;
    const el = root.current;
    if (!el) return;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (!alive || !el) return;
      loaded = Plotly;
      plotly.current = Plotly;
      const lo = Math.min(...data.y);
      const hi = Math.max(...data.y);
      const pad = (hi - lo || 1) * 0.35;
      const splits = [...new Set(data.split)];
      const traces: unknown[] = splits.map((name) => {
        const idx = data.split
          .map((s, i) => (s === name ? i : -1))
          .filter((i) => i >= 0);
        return {
          type: "scatter",
          mode: "markers",
          name: name === "muestra" ? "Datos originales" : `Datos ${name}`,
          x: idx.map((i) => data.x[i]),
          y: idx.map((i) => data.y[i]),
          marker: {
            size: 6,
            color: SPLIT_COLOR[name] ?? "#8fb8ff",
            line: { color: "#0d1622", width: 0.6 },
          },
          hovertemplate:
            "x = %{x:.3f}<br>y = %{y:.5f}<extra>" + name + "</extra>",
        };
      });
      data.curves.forEach((c, k) => {
        const best = c.degree === data.best;
        traces.push({
          type: "scatter",
          mode: "lines",
          name: `Grado ${c.degree}${best ? " ★" : ""}`,
          x: data.grid,
          y: c.y,
          connectgaps: false,
          line: {
            color: PALETTE[k % PALETTE.length],
            width: best ? 4 : 1.8,
            dash: best ? "solid" : "solid",
          },
          opacity: best ? 1 : 0.85,
          hovertemplate: `Grado ${c.degree}<br>x = %{x:.3f}<br>ŷ = %{y:.5f}<extra></extra>`,
        });
      });
      const bounds = ["VA", "TE"]
        .map((n) => data.split.indexOf(n))
        .filter((i) => i > 0)
        .map((i) => (data.x[i - 1] + data.x[i]) / 2);
      const shapes = bounds.map((xb) => ({
        type: "line",
        x0: xb,
        x1: xb,
        yref: "paper",
        y0: 0,
        y1: 1,
        line: { color: "#8ea6bd", width: 1, dash: "dot" },
      }));
      const axis = {
        gridcolor: "#223246",
        zerolinecolor: "#30445a",
        linecolor: "#30445a",
        tickfont: { color: "#8ea6bd", size: 11 },
        titlefont: { color: "#b8cfe2", size: 12 },
      };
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
          height: 440,
          margin: { l: 64, r: 20, t: 24, b: 52 },
          xaxis: { ...axis, title: { text: "Coordenada (−2…2)" } },
          yaxis: {
            ...axis,
            title: { text: "Close" },
            range: [lo - pad, hi + pad],
          },
          shapes,
          showlegend: false,
          hovermode: "closest",
        },
        { responsive: true, displaylogo: false },
      );
      // el contenedor puede cambiar de ancho sin que cambie la ventana (panel del Blueprint, divisor): reajusta al nuevo ancho
      watcher = new ResizeObserver(() => Plotly.Plots.resize(el));
      watcher.observe(el);
    });
    return () => {
      alive = false;
      watcher?.disconnect();
      if (loaded && el) loaded.purge(el); // síncrono: una limpieza asíncrona borraría el gráfico del efecto siguiente
    };
  }, [data]);
  const toggle = (k: number) => {
    const next = new Set(hidden);
    if (next.has(k)) next.delete(k);
    else next.add(k);
    setHidden(next);
    if (root.current && plotly.current)
      plotly.current.restyle(
        root.current,
        { visible: next.has(k) ? "legendonly" : true },
        [nData + k],
      );
  };
  return (
    <div className="poly-figure">
      <div
        className="poly-curves"
        ref={root}
        role="img"
        aria-label="Datos originales y curvas polinómicas por grado"
      />
      <div className="poly-chips" role="group" aria-label="Color de cada grado">
        {[...new Set(data.split)].map((name) => (
          <span key={name} className="data-chip">
            <i
              className="dot"
              style={{ background: SPLIT_COLOR[name] ?? "#8fb8ff" }}
            />
            {name === "muestra" ? "Datos originales" : `Datos ${name}`}
          </span>
        ))}
        {data.curves.map((c, k) => (
          <button
            key={c.degree}
            type="button"
            className={hidden.has(k) ? "off" : ""}
            aria-pressed={!hidden.has(k)}
            onClick={() => toggle(k)}
            title="Clic para ocultar o mostrar esta curva"
          >
            <i style={{ background: PALETTE[k % PALETTE.length] }} />
            Grado {c.degree}
            {c.degree === data.best ? " ★ elegido" : ""}
          </button>
        ))}
      </div>
    </div>
  );
}
