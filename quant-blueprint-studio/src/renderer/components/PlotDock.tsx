import type { CustomPlot } from "../types/blueprint";
import { ChartPanel } from "./StudyCharts";
import { LinesFigure } from "./LinesFigure";

const PERCENT_SOURCES = ["equity", "drawdown", "weights"];

/** Salidas de los nodos Plot: mismo motor Plotly que las figuras del reporte (ejes rotulados, leyenda, zoom, hover unificado). */
export function PlotDock({
  plots,
  onInspect,
}: {
  plots: CustomPlot[];
  onInspect: (id: string) => void;
}) {
  if (!plots.length) return null;
  return (
    <section className="plot-dock" aria-label="Custom plot outputs">
      <div>
        {plots.map((plot) => (
          <article
            key={plot.id}
            style={{
              borderTopColor: plot.colors?.[plot.series[0]] ?? "#6cc9ac",
            }}
          >
            <header>
              <div className="plot-title">
                <strong>{plot.title}</strong>
                <button
                  onClick={() => onInspect(plot.id)}
                  title="Select this Plot node"
                >
                  Plot {plot.id.slice(0, 8)} ↗
                </button>
              </div>
              <small>
                {plot.origin ?? "Input"} · {plot.source} · {plot.rows.length}{" "}
                observaciones ·{" "}
                {plot.series.map((s) => plot.labels?.[s] ?? s).join(" / ")}
              </small>
            </header>
            {plot.figure ? (
              <LinesFigure data={plot.figure} />
            ) : (
              <ChartPanel
                chart={{
                  ...plot,
                  percent: PERCENT_SOURCES.includes(plot.source),
                }}
              />
            )}
          </article>
        ))}
      </div>
    </section>
  );
}
