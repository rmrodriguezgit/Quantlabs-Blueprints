declare module "plotly.js-dist-min" {
  // Plotly se usa por su API imperativa (newPlot / purge); el paquete no trae tipos.
  const Plotly: {
    newPlot: (
      root: HTMLElement,
      data: unknown[],
      layout?: unknown,
      config?: unknown,
    ) => Promise<unknown>;
    purge: (root: HTMLElement) => void;
    Plots: { resize: (root: HTMLElement) => void };
    restyle: (root: HTMLElement, update: unknown, traces: number[]) => void;
  };
  export default Plotly;
}
