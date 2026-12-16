"""Asigna a cada entrada de la biblioteca una categoría y la ordena por categoría.

Uso:  python scripts/organize_library.py
La biblioteca tenía ~28 «áreas» en una lista plana. Ahora cada entrada lleva ``category`` (grupo
de primer nivel) y conserva ``area`` (subgrupo). Es idempotente: reescribe library.json (public y
src/renderer/data) y public/blueprints/<id>.json. Una área sin categoría provoca un error para que
las entradas nuevas nunca queden sin clasificar.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BP = ROOT / 'public/blueprints'

# Orden de presentación → áreas que contiene. «Personal» (copias del usuario) no se guarda aquí.
CATEGORIES: dict[str, list[str]] = {
    'Fundamentos ML · Capítulo 5': ['1 · Datos y aprendizaje', '2 · Éxito: OLS y redes', '3 · Capacidad', '4 · Evaluación', '5 · Sesgo y varianza', '6 · Validación cruzada'],
    'Datos y estadística': ['Datos e indicadores', 'Estadística', 'Data · calidad', 'QL · análisis cuantitativo', 'Visualización · distribuciones', 'Herramientas · recetas modulares'],
    'Notebook EUR/USD': ['Notebook · aproximación EUR/USD', 'Notebook · arquitectura neuronal'],
    'Deep Learning · Unidades 2–10': ['Redes feedforward', 'Entrenamiento', 'Regularización', 'Hiperparámetros', 'Redes convolucionales', 'Redes recurrentes', 'Representaciones',
                                      'Modelos generativos', 'Aprendizaje por refuerzo', 'Arquitectura y backtest', 'DL · atención'],
    'Machine learning clásico y taxonomía': ['Regresión OLS', 'ML · modelos clásicos', 'Machine learning', 'Taxonomía ML · panorámica', 'RL · políticas'],
    'Series temporales y yFinance': ['ML / Redes Neuronales · Time Series & yFinance'],
    'Portafolios y riesgo': ['Portafolios y riesgo'],
    'Laya y Polymarket': ['Laya · decisiones tipadas', 'Polymarket · decisiones UP/DOWN'],
}
AREA_TO_CATEGORY = {area: cat for cat, areas in CATEGORIES.items() for area in areas}
ORDER = {cat: i for i, cat in enumerate(CATEGORIES)}
AREA_ORDER = {area: i for i, area in enumerate(AREA_TO_CATEGORY)}


def classify(entry: dict) -> dict:
    cat = AREA_TO_CATEGORY.get(entry['area'])
    if cat is None:
        raise SystemExit(f"Área sin categoría: «{entry['area']}» ({entry['id']}). Añádela en CATEGORIES.")
    out = {}
    for key, value in entry.items():
        if key == 'category':
            continue
        out[key] = value
        if key == 'area':
            out['category'] = cat
    return out


def main() -> None:
    for lib in (BP / 'library.json', ROOT / 'src/renderer/data/library.json'):
        data = json.loads(lib.read_text())
        entries = [classify(e) for e in data['entries']]
        # orden estable: categoría, luego área en el orden definido; dentro del área se conserva el orden previo
        data['entries'] = sorted(entries, key=lambda e: (ORDER[e['category']], AREA_ORDER[e['area']]))
        lib.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    for e in data['entries']:
        (BP / f"{e['id']}.json").write_text(json.dumps({'format': 'quantlabs-blueprint-library', 'schemaVersion': 1, 'entries': [e]}, ensure_ascii=False, indent=2) + '\n')
    counts = {c: sum(1 for e in data['entries'] if e['category'] == c) for c in CATEGORIES}
    print(f'{len(data["entries"])} entradas · ' + ' · '.join(f'{c}: {n}' for c, n in counts.items()))


if __name__ == '__main__':
    main()
