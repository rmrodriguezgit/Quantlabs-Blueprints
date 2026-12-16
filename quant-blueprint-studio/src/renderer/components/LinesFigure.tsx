import { useEffect, useRef } from "react";
import type { LinesData } from "../types/blueprint";

export type { LinesData };

/** Figura Plotly genérica: puntos y líneas con color propio, leyenda visible y zoom. */
export function LinesFigure({ data }: { data: LinesData }) {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let alive = true;
    let watcher: ResizeObserver | null = null;
    let loaded: typeof import("plotly.js-dist-min").default | null = null;
    const el = root.current;
    if (!el) return;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (!alive) return;
      loaded = Plotly;
      const axis = {
        gridcolor: "#223246",
        zerolinecolor: "#30445a",
        linecolor: "#30445a",
        tickfont: { color: "#8ea6bd", size: 11 },
      };
      const traces = data.traces.map((t) => ({
        type: "scatter",
        mode: t.mode,
        connectgaps: false,
        name: t.name,
        x: t.x,
        y: t.y,
        ...(t.text ? { hovertext: t.text, hoverinfo: "text+y" } : {}),
        ...(t.mode === "lines"
          ? { line: { color: t.color, width: t.width ?? 2 } }
          : {
              marker: {
                color: t.color,
                size: t.size ?? 6,
                line: { color: "#0d1622", width: 0.6 },
              },
            }),
      }));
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
          height: 400,
          margin: { l: 64, r: 20, t: 16, b: 96 },
          xaxis: { ...axis, title: { text: data.xtitle } },
          yaxis: {
            ...axis,
            title: { text: data.ytitle },
            type: data.ylog ? "log" : "linear",
          },
          legend: {
            orientation: "h",
            x: 0,
            y: -0.28,
            font: { size: 13, color: "#e8eef5" },
          },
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
      if (loaded && el) loaded.purge(el);
    };
  }, [data]);
  return (
    <div
      className="poly-curves"
      ref={root}
      role="img"
      aria-label={data.ytitle}
    />
  );
}
