import type { ReportItem, StructuredReport } from "../types/blueprint";
import { OlsFitFigure, type FitFigureData } from "./OlsFitFigure";
import { LinesFigure, type LinesData } from "./LinesFigure";
import { PolyCurvesFigure, type PolyCurvesData } from "./PolyCurvesFigure";

const STATUS_LABEL: Record<string, string> = {
  exito: "Éxito",
  alerta: "Alerta",
  info: "Revisar",
  rechaza: "Se rechaza H₀",
  no_rechaza: "No se rechaza H₀",
};

/** Número con ≤ 6 cifras significativas y notación científica para valores diminutos (como en el reporte de QL-EconometricsIA). */
function cell(value: unknown): string {
  if (value == null || value === "") return "—";
  if (typeof value !== "number") return String(value);
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  if (Math.abs(value) >= 1e-3 && Math.abs(value) < 1e9)
    return String(Number(value.toPrecision(6)));
  return value.toExponential(3);
}

function Dagger({ report, term }: { report: StructuredReport; term?: string }) {
  const entry = term ? report.glossary?.find((g) => g.id === term) : undefined;
  return entry ? <span className="rv-term-ref">† {entry.term}</span> : null;
}

function Layers({ found, means }: { found?: string; means?: string }) {
  return (
    <>
      {found && (
        <p className="rv-found">
          <span>Qué encontramos</span>
          {found}
        </p>
      )}
      {means && (
        <p className="rv-means">
          <span>Qué significa</span>
          {means}
        </p>
      )}
    </>
  );
}

function Item({
  item,
  report,
}: {
  item: ReportItem;
  report: StructuredReport;
}) {
  switch (item.type) {
    case "card":
      return (
        <article className="rv-card">
          <h5>{item.title}</h5>
          <Layers found={item.found} means={item.means} />
          <Dagger report={report} term={item.term} />
        </article>
      );
    case "check":
      return (
        <article className={`rv-check ${item.status}`}>
          <span className={`fc-status ${item.status}`}>
            {STATUS_LABEL[item.status]}
          </span>
          <div>
            <h5>
              {item.title}
              {item.ideal && <small> · ideal {item.ideal}</small>}
            </h5>
            <Layers found={item.found} means={item.means} />
            <Dagger report={report} term={item.term} />
          </div>
        </article>
      );
    case "check_ref":
      return (
        <li className="rv-synthesis">
          <span className={`fc-status ${item.status}`}>
            {STATUS_LABEL[item.status]}
          </span>
          <div>
            <strong>{item.title}</strong>
            <p>{item.means}</p>
          </div>
        </li>
      );
    case "metrics":
      return (
        <div className="rv-metrics">
          {item.items.map((m) => (
            <div key={m.label}>
              <span>{m.label}</span>
              <strong>{cell(m.value)}</strong>
            </div>
          ))}
        </div>
      );
    case "table":
      return (
        <div className="rv-table">
          <h6>{item.title}</h6>
          <div className="rv-scroll">
            <table>
              <thead>
                <tr>
                  {item.columns.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {item.rows.map((row, i) => (
                  <tr key={i}>
                    {row.map((v, j) => (
                      <td
                        key={j}
                        className={
                          typeof v === "number" ? undefined : "rv-text"
                        }
                      >
                        {cell(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Dagger report={report} term={item.term} />
        </div>
      );
    case "pre":
      return (
        <div className="rv-pre">
          <h6>{item.title}</h6>
          <pre>{item.text}</pre>
        </div>
      );
    case "steps":
      return (
        <section
          className={`hypothesis-card ${item.reject ? "reject" : "keep"}`}
        >
          <ol className="hypothesis-steps">
            {item.steps.map((s) => (
              <li key={s.title}>
                <b>{s.title}.</b> {s.text}
              </li>
            ))}
          </ol>
          <p className="hypothesis-decision">{item.decision}</p>
          <Dagger report={report} term={item.term} />
        </section>
      );
    case "figure":
      return (
        <figure className="rv-figure">
          {item.kind === "lines" && <LinesFigure data={item.data as unknown as LinesData} />}
          {item.kind === "poly_curves" && (
            <PolyCurvesFigure data={item.data as unknown as PolyCurvesData} />
          )}
          {item.kind === "ols_fit" && (
            <OlsFitFigure
              data={item.data as unknown as FitFigureData}
              equation={report.equation}
              rSquared={report.r_squared}
            />
          )}
          {item.found && (
            <p className="rv-found">
              <span>Qué encontramos</span>
              {item.found}
            </p>
          )}
          <Dagger report={report} term={item.term} />
        </figure>
      );
  }
}

/** Panel oscuro «Reporte · anatomía en bloques», con el diseño del reporte de QL-EconometricsIA. */
export function StudyReportView({
  report,
  print = false,
}: {
  report: StructuredReport;
  print?: boolean;
}) {
  return (
    <section className="report-view forecast-report" aria-label={report.title}>
      <header className="fc-head">
        <span>Reporte · anatomía en siete bloques</span>
        <h3>{report.title}</h3>
      </header>
      {report.blocks.map((block, n) => (
        <div className="fc-block" key={block.key}>
          <h4>
            {n + 1} · {block.title}
          </h4>
          {block.key === "synthesis" ? (
            <ul className="rv-synthesis-list">
              {block.items.map((item, i) => (
                <Item key={i} item={item} report={report} />
              ))}
            </ul>
          ) : (
            block.items.map((item, i) => (
              <Item key={i} item={item} report={report} />
            ))
          )}
          {block.key === "conclusion" && report.next_steps.length > 0 && (
            <div className="rv-next">
              <strong>Siguiente paso</strong>
              <ul>
                {report.next_steps.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      ))}
      {print && (
        <p className="fc-note">
          † Definición y forma de lectura en «Cómo leer las tablas» al final del
          reporte.
        </p>
      )}
    </section>
  );
}

/** Fórmulas, ecuación estimada, panel de bloques y lectura: la secuencia de cada paso en el PDF de referencia. */
export function StudyReportSheet({
  report,
  print = false,
}: {
  report: StructuredReport;
  print?: boolean;
}) {
  return (
    <div className="study-sheet">
      {report.formulas.length > 0 && (
        <>
          <h3 className="sheet-h">Fórmulas utilizadas</h3>
          <ul className="sheet-formulas">
            {report.formulas.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </>
      )}
      {report.equation && (
        <>
          <h3 className="sheet-h">Ecuación estimada</h3>
          <p className="sheet-equation">{report.equation}</p>
        </>
      )}
      <StudyReportView report={report} print={print} />
      {report.reading.length > 0 && (
        <div className="sheet-reading">
          <h3 className="sheet-h">Lectura de los resultados</h3>
          {report.reading.map((r) => (
            <p key={r}>{r}</p>
          ))}
        </div>
      )}
    </div>
  );
}

/** Cierre del reporte imprimible: cautelas, siguientes pasos y glosario de lo usado. */
export function ReportClosing({ reports }: { reports: StructuredReport[] }) {
  const cautions = [...new Set(reports.flatMap((r) => r.cautions))];
  const steps = [...new Set(reports.flatMap((r) => r.next_steps))];
  const terms = new Map(
    reports.flatMap((r) => r.glossary ?? []).map((g) => [g.id, g]),
  );
  return (
    <>
      {(cautions.length > 0 || steps.length > 0) && (
        <section className="report-section">
          <header>
            <h2>Cautelas y siguientes pasos</h2>
          </header>
          <ul className="sheet-list">
            {cautions.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
          {steps.length > 0 && (
            <>
              <h3 className="sheet-h">Siguiente paso sugerido</h3>
              <ul className="sheet-list">
                {steps.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            </>
          )}
        </section>
      )}
      {terms.size > 0 && (
        <section className="report-section">
          <header>
            <h2>Cómo leer las tablas</h2>
          </header>
          <dl className="sheet-glossary">
            {[...terms.values()].map((t) => (
              <div key={t.id}>
                <dt>{t.term}</dt>
                <dd>
                  {t.what} <span>Cómo se lee: {t.how}</span>
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </>
  );
}
