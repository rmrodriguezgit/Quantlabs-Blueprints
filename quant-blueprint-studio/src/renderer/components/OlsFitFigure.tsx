import { useMemo, useState } from "react";

export type FitFigureData = {
  x: string;
  y: string;
  points: [number, number, number, number, number][];
  band: [number, number, number, number][];
  sigma: number;
  sampled: boolean;
  n: number;
  shown: number;
  outliers: number;
  note: string;
};

/** Marcas «redondas» (1, 2, 2.5, 5 × 10ⁿ) que cubren [low, high]. */
function niceTicks(low: number, high: number, count = 5): number[] {
  if (!Number.isFinite(low) || !Number.isFinite(high)) return [];
  if (low === high) return [low];
  if (low > high) [low, high] = [high, low];
  const raw = (high - low) / Math.max(1, count);
  const power = 10 ** Math.floor(Math.log10(raw));
  const step =
    [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ??
    10 * power;
  const start = Math.floor(low / step + 1e-9) * step;
  const end = Math.ceil(high / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = start; v <= end + step * 1e-9; v += step)
    ticks.push(Number((Math.abs(v) < step * 1e-9 ? 0 : v).toPrecision(12)));
  return ticks;
}

/** Histograma de residuos en `bins` intervalos de [−limit, limit], de arriba (+limit) abajo (−limit). */
function residualHistogram(residuals: number[], limit: number, bins = 16) {
  const width = (2 * limit) / bins;
  const counts = new Array<number>(bins).fill(0);
  for (const e of residuals) {
    if (!Number.isFinite(e)) continue;
    counts[Math.min(bins - 1, Math.max(0, Math.floor((limit - e) / width)))] +=
      1;
  }
  return { counts, width };
}

const num = (v: number, digits = 3) =>
  Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : "—";
const W = 660;
const LEFT = 66;
const RIGHT = 92;
const TOP = 14;
const FIT_H = 250;
const GAP = 34;
const RES_H = 130;
const BOTTOM = 40;
const PLOT_W = W - LEFT - RIGHT;
const RES_TOP = TOP + FIT_H + GAP;
const H = RES_TOP + RES_H + BOTTOM;

/** Recta OLS con banda IC 95 %, residuos como segmentos y panel de residuos con su histograma (como QL-EconometricsIA). */
export function OlsFitFigure({
  data,
  equation,
  rSquared,
}: {
  data: FitFigureData;
  equation?: string;
  rSquared?: number;
}) {
  const [segments, setSegments] = useState(true);
  const [band, setBand] = useState(true);
  const [against, setAgainst] = useState<"x" | "fitted">("x");
  const [hover, setHover] = useState<number | null>(null);
  const points = data.points;
  const g = useMemo(() => {
    const xs = points.map((p) => p[0]);
    const ys = [
      ...points.map((p) => p[1]),
      ...data.band.flatMap((b) => [b[2], b[3]]),
    ];
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
    const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    const xPad = (x1 - x0 || 1) * 0.03;
    const yPad = (y1 - y0 || 1) * 0.06;
    const xd: [number, number] = [x0 - xPad, x1 + xPad];
    const yd: [number, number] = [y0 - yPad, y1 + yPad];
    const limit =
      Math.max(2.6 * data.sigma, ...points.map((p) => Math.abs(p[3]))) * 1.08 ||
      1;
    const fv = points.map((p) => p[2]);
    const [f0, f1] = [Math.min(...fv), Math.max(...fv)];
    const fPad = (f1 - f0 || 1) * 0.03;
    return {
      xd,
      yd,
      limit,
      fd: [f0 - fPad, f1 + fPad] as [number, number],
      xTicks: niceTicks(xd[0], xd[1], 6).filter(
        (t) => t >= xd[0] && t <= xd[1],
      ),
      yTicks: niceTicks(yd[0], yd[1], 5).filter(
        (t) => t >= yd[0] && t <= yd[1],
      ),
      histogram: residualHistogram(
        points.map((p) => p[3]),
        limit,
        16,
      ),
    };
  }, [points, data.band, data.sigma]);

  const sx = (v: number) =>
    LEFT + ((v - g.xd[0]) / (g.xd[1] - g.xd[0])) * PLOT_W;
  const sy = (v: number) =>
    TOP + (1 - (v - g.yd[0]) / (g.yd[1] - g.yd[0])) * FIT_H;
  const fx = (v: number) =>
    LEFT + ((v - g.fd[0]) / (g.fd[1] - g.fd[0])) * PLOT_W;
  const rx = (p: number[]) => (against === "x" ? sx(p[0]) : fx(p[2]));
  const ry = (e: number) =>
    RES_TOP + (1 - (e + g.limit) / (2 * g.limit)) * RES_H;
  const fTicks = niceTicks(g.fd[0], g.fd[1], 6).filter(
    (t) => t >= g.fd[0] && t <= g.fd[1],
  );
  const resTicks = niceTicks(-g.limit, g.limit, 4).filter(
    (t) => Math.abs(t) <= g.limit,
  );
  const sign = (e: number) => (e >= 0 ? "above" : "below");
  const histMax = Math.max(1, ...g.histogram.counts);
  const binH = RES_H / g.histogram.counts.length;
  const normal = (e: number) =>
    Math.exp(-0.5 * (e / data.sigma) ** 2) /
    (data.sigma * Math.sqrt(2 * Math.PI));
  const scaleNormal = points.length * g.histogram.width;
  const cur = hover === null ? null : points[hover];
  const upper = data.band.map((b) => `${sx(b[0])},${sy(b[3])}`);
  const lower = data.band.map((b) => `${sx(b[0])},${sy(b[2])}`).reverse();
  const xName = against === "x" ? data.x : `ŷ (${data.y} ajustado)`;

  return (
    <figure className="ols-fit">
      <figcaption className="ols-fit-header">
        <div className="ols-fit-equation">
          {equation ?? `${data.y} sobre ${data.x}`}
        </div>
        <div className="ols-fit-chips">
          {rSquared !== undefined && <span>R² {num(rSquared)}</span>}
          <span>σ̂ {num(data.sigma)}</span>
          <span>n {num(data.n, 6)}</span>
          <span className={data.outliers ? "warn" : ""}>
            {data.outliers} con |r| &gt; 2
          </span>
        </div>
        <div
          className="ols-fit-controls"
          role="group"
          aria-label="Opciones del gráfico"
        >
          <button
            className={segments ? "active" : ""}
            aria-pressed={segments}
            onClick={() => setSegments((v) => !v)}
          >
            Residuos
          </button>
          <button
            className={band ? "active" : ""}
            aria-pressed={band}
            onClick={() => setBand((v) => !v)}
          >
            Banda IC 95 %
          </button>
          <button
            className={against === "fitted" ? "active" : ""}
            aria-pressed={against === "fitted"}
            onClick={() => setAgainst((v) => (v === "x" ? "fitted" : "x"))}
          >
            Residuos vs ŷ
          </button>
        </div>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Regresión OLS de ${data.y} sobre ${data.x} con ${points.length} puntos`}
        onMouseLeave={() => setHover(null)}
      >
        {g.yTicks.map((t) => (
          <g key={`y${t}`}>
            <line
              className="grid"
              x1={LEFT}
              x2={LEFT + PLOT_W}
              y1={sy(t)}
              y2={sy(t)}
            />
            <text x={LEFT - 8} y={sy(t) + 4} textAnchor="end">
              {num(t, 4)}
            </text>
          </g>
        ))}
        {g.xTicks.map((t) => (
          <line
            key={`x${t}`}
            className="grid"
            x1={sx(t)}
            x2={sx(t)}
            y1={TOP}
            y2={TOP + FIT_H}
          />
        ))}
        <rect
          className="frame"
          x={LEFT}
          y={TOP}
          width={PLOT_W}
          height={FIT_H}
        />
        {band && (
          <polygon
            className="ci-band"
            points={[...upper, ...lower].join(" ")}
          />
        )}
        {segments &&
          points.map((p, i) => (
            <line
              key={`s${i}`}
              className={`residual ${sign(p[3])}`}
              x1={sx(p[0])}
              x2={sx(p[0])}
              y1={sy(p[1])}
              y2={sy(p[2])}
            />
          ))}
        <polyline
          className="fit-line"
          points={data.band.map((b) => `${sx(b[0])},${sy(b[1])}`).join(" ")}
        />
        {points.map((p, i) => (
          <circle
            key={`p${i}`}
            className={`point ${Math.abs(p[4]) > 2 ? "outlier" : ""} ${hover === i ? "hover" : ""}`}
            cx={sx(p[0])}
            cy={sy(p[1])}
            r={hover === i ? 5 : 3.2}
            onMouseEnter={() => setHover(i)}
          />
        ))}
        <text
          className="axis-label"
          transform={`translate(16,${TOP + FIT_H / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          {data.y}
        </text>
        <g
          className="legend"
          transform={`translate(${LEFT + PLOT_W + 12},${TOP + 6})`}
        >
          <line x1="0" x2="18" y1="6" y2="6" className="fit-line" />
          <text x="23" y="9">
            Recta OLS
          </text>
          <rect x="0" y="18" width="18" height="10" className="ci-band" />
          <text x="23" y="27">
            IC 95 %
          </text>
          <line x1="9" x2="9" y1="36" y2="50" className="residual above" />
          <text x="23" y="46">
            e &gt; 0
          </text>
          <line x1="9" x2="9" y1="56" y2="70" className="residual below" />
          <text x="23" y="66">
            e &lt; 0
          </text>
          <circle cx="9" cy="82" r="3.6" className="point outlier" />
          <text x="23" y="86">
            |r| &gt; 2
          </text>
        </g>
        <rect
          className="frame"
          x={LEFT}
          y={RES_TOP}
          width={PLOT_W}
          height={RES_H}
        />
        {resTicks.map((t) => (
          <g key={`r${t}`}>
            <line
              className="grid"
              x1={LEFT}
              x2={LEFT + PLOT_W}
              y1={ry(t)}
              y2={ry(t)}
            />
            <text x={LEFT - 8} y={ry(t) + 4} textAnchor="end">
              {num(t, 3)}
            </text>
          </g>
        ))}
        {[-2, 2].map(
          (k) =>
            Math.abs(k * data.sigma) <= g.limit && (
              <g key={k}>
                <line
                  className="sigma-line"
                  x1={LEFT}
                  x2={LEFT + PLOT_W}
                  y1={ry(k * data.sigma)}
                  y2={ry(k * data.sigma)}
                />
                <text
                  className="sigma-label"
                  x={LEFT + PLOT_W - 4}
                  y={ry(k * data.sigma) + (k > 0 ? -4 : 11)}
                  textAnchor="end"
                >
                  {k > 0 ? "+2σ̂" : "−2σ̂"}
                </text>
              </g>
            ),
        )}
        <line
          className="zero-line"
          x1={LEFT}
          x2={LEFT + PLOT_W}
          y1={ry(0)}
          y2={ry(0)}
        />
        {points.map((p, i) => (
          <g key={`e${i}`}>
            {segments && (
              <line
                className={`residual ${sign(p[3])}`}
                x1={rx(p)}
                x2={rx(p)}
                y1={ry(0)}
                y2={ry(p[3])}
              />
            )}
            <circle
              className={`point small ${sign(p[3])} ${Math.abs(p[4]) > 2 ? "outlier" : ""} ${hover === i ? "hover" : ""}`}
              cx={rx(p)}
              cy={ry(p[3])}
              r={hover === i ? 4.5 : 2.6}
              onMouseEnter={() => setHover(i)}
            />
          </g>
        ))}
        <text
          className="axis-label"
          transform={`translate(16,${RES_TOP + RES_H / 2}) rotate(-90)`}
          textAnchor="middle"
        >
          Residuo e
        </text>
        {(against === "x" ? g.xTicks : fTicks).map((t) => (
          <text
            key={`t${t}`}
            x={against === "x" ? sx(t) : fx(t)}
            y={RES_TOP + RES_H + 16}
            textAnchor="middle"
          >
            {num(t, 4)}
          </text>
        ))}
        {g.xTicks.map((t) => (
          <text
            key={`f${t}`}
            x={sx(t)}
            y={TOP + FIT_H + 15}
            textAnchor="middle"
            className="minor"
          >
            {num(t, 4)}
          </text>
        ))}
        <text
          className="axis-label"
          x={LEFT + PLOT_W / 2}
          y={H - 8}
          textAnchor="middle"
        >
          {xName}
        </text>
        <g className="residual-hist">
          {g.histogram.counts.map((count, k) => (
            <rect
              key={k}
              x={LEFT + PLOT_W + 6}
              y={RES_TOP + k * binH + 0.5}
              width={(count / histMax) * (RIGHT - 22)}
              height={Math.max(0, binH - 1)}
            />
          ))}
          <polyline
            className="normal-curve"
            points={Array.from({ length: 41 }, (_, k) => {
              const e = g.limit - (k / 40) * 2 * g.limit;
              return `${LEFT + PLOT_W + 6 + ((normal(e) * scaleNormal) / histMax) * (RIGHT - 22)},${ry(e)}`;
            }).join(" ")}
          />
          <text x={W - 4} y={RES_TOP - 5} textAnchor="end">
            Distribución
          </text>
        </g>
        {cur && (
          <g
            className="tooltip"
            transform={`translate(${Math.min(sx(cur[0]) + 10, LEFT + PLOT_W - 150)},${Math.max(TOP + 4, Math.min(sy(cur[1]) - 70, TOP + FIT_H - 80))})`}
          >
            <rect width="150" height="76" rx="5" />
            <text x="9" y="16">
              {data.x} = {num(cur[0], 4)}
            </text>
            <text x="9" y="31">
              {data.y} = {num(cur[1], 4)}
            </text>
            <text x="9" y="46">
              ŷ = {num(cur[2], 4)}
            </text>
            <text x="9" y="61" className={sign(cur[3])}>
              e = {num(cur[3], 3)} · r = {num(cur[4], 2)}
            </text>
          </g>
        )}
      </svg>
      <p className="ols-fit-note">
        {data.note}
        {data.sampled
          ? ` Se dibujan ${data.shown} de ${data.n} puntos (muestra fija), siempre con los residuos más extremos.`
          : ""}{" "}
        En el panel inferior los residuos deberían repartirse sin patrón
        alrededor de 0; un abanico sugiere heterocedasticidad y una curva, una
        relación no lineal.
      </p>
    </figure>
  );
}
