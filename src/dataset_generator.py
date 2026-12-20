"""Generador y validador del dataset sintético de rotación laboral (RRHH).

Produce 600 registros coherentes y verosímiles con 10 variables predictoras
obligatorias y la variable objetivo `renuncia`, incorporando reglas de negocio
realistas e interacciones no lineales entre desempeño, carga laboral, salario,
satisfacción y antigüedad.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "edad",
    "años_en_empresa",
    "salario_mensual",
    "horas_extra_semana",
    "satisfaccion_laboral",
    "num_proyectos_año",
    "distancia_casa_trabajo_km",
    "ultima_evaluacion_desempeño",
    "capacitaciones_recibidas",
    "tiene_ascenso_ultimos_2_años",
    "renuncia",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Función logística numéricamente estable."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_hr_dataset(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Genera un dataset coherente de empleados para predicción de renuncia.

    Args:
        n_samples: Cantidad de registros a simular (mínimo 300).
        seed: Semilla aleatoria para reproducibilidad exacta.

    Returns:
        DataFrame con las 11 columnas requeridas y lógica de negocio interna.
    """
    if n_samples < 300:
        raise ValueError("El enunciado exige mínimo 300 registros.")

    rng = np.random.default_rng(seed)

    # 1. Edad: distribución realista de fuerza laboral adulta [22, 60]
    edad = np.rint(rng.normal(loc=35.0, scale=8.5, size=n_samples)).astype(int)
    edad = np.clip(edad, 22, 60)

    # 2. Antigüedad en la empresa: [0, 20] y estrictamente <= edad - 21
    max_antiguedad = np.minimum(20, edad - 21)
    prop_antiguedad = rng.beta(a=1.5, b=2.8, size=n_samples)
    años_en_empresa = np.rint(prop_antiguedad * max_antiguedad).astype(int)
    años_en_empresa = np.clip(años_en_empresa, 0, max_antiguedad)

    # 3. Última evaluación de desempeño: [0.25, 1.00] redondeado a 2 decimales
    ultima_evaluacion_desempeño = np.round(
        np.clip(rng.normal(loc=0.73, scale=0.14, size=n_samples), 0.25, 1.00),
        2,
    )

    # 4. Capacitaciones recibidas al año: [0, 5] con ligero impulso por desempeño
    p_cap = np.clip(0.32 + 0.20 * (ultima_evaluacion_desempeño - 0.5), 0.15, 0.70)
    capacitaciones_recibidas = rng.binomial(n=5, p=p_cap).astype(int)

    # 5. Ascenso en últimos 2 años: imposible si años_en_empresa < 1; más probable
    #    con mayor desempeño y antigüedad >= 2 (tasa objetivo ~22%-28%)
    logit_ascenso = (
        -2.25
        + 2.60 * (ultima_evaluacion_desempeño - 0.70)
        + 0.45 * (años_en_empresa >= 2).astype(float)
        + 0.12 * capacitaciones_recibidas
    )
    prob_ascenso = np.where(años_en_empresa < 1, 0.0, _sigmoid(logit_ascenso))
    tiene_ascenso_ultimos_2_años = rng.binomial(n=1, p=prob_ascenso).astype(int)
    tiene_ascenso_ultimos_2_años = np.where(
        años_en_empresa < 1, 0, tiene_ascenso_ultimos_2_años
    )

    # 6. Número de proyectos por año: [1, 10], asociado suavemente a antigüedad y desempeño
    base_proyectos = (
        3.4
        + 0.12 * np.minimum(años_en_empresa, 10)
        + 2.1 * (ultima_evaluacion_desempeño - 0.65)
        + rng.normal(loc=0.0, scale=1.55, size=n_samples)
    )
    num_proyectos_año = np.clip(np.rint(base_proyectos), 1, 10).astype(int)

    # 7. Horas extra por semana: [0, 20], fuertemente correlacionadas con carga de proyectos
    horas_extra_raw = (
        1.45 * num_proyectos_año
        + 0.5
        + rng.normal(loc=0.0, scale=3.2, size=n_samples)
    )
    horas_extra_semana = np.clip(np.rint(horas_extra_raw), 0, 20).astype(int)

    # 8. Distancia casa-trabajo en km: [1, 80] con asimetría positiva realista
    distancia_casa_trabajo_km = np.clip(
        np.rint(rng.gamma(shape=2.3, scale=11.0, size=n_samples)),
        1,
        80,
    ).astype(int)

    # 9. Salario mensual (USD): coherente con banda de puesto (derivada de edad y
    #    antigüedad), bono por ascenso reciente, ajuste por desempeño y brecha salarial
    score_seniority = 0.55 * (años_en_empresa / 20.0) + 0.45 * ((edad - 22) / 38.0)
    salario_base_puesto = np.select(
        [
            score_seniority < 0.22,
            score_seniority < 0.48,
            score_seniority < 0.72,
        ],
        [1350.0, 2250.0, 3450.0],
        default=4850.0,
    )
    salario_raw = (
        salario_base_puesto
        + 85.0 * años_en_empresa
        + 380.0 * tiene_ascenso_ultimos_2_años
        + 650.0 * (ultima_evaluacion_desempeño - 0.65)
        + rng.normal(loc=0.0, scale=260.0, size=n_samples)
    )
    salario_mensual = np.round(np.clip(salario_raw, 850.0, 7500.0), 2)

    # 10. Satisfacción laboral (1..5): variable latente que integra desgaste, compensación
    #     y estancamiento profesional
    estancamiento_alto_desempeno = (
        (ultima_evaluacion_desempeño >= 0.78)
        & (años_en_empresa >= 3)
        & (tiene_ascenso_ultimos_2_años == 0)
    ).astype(float)
    sobrecarga_proyectos = np.maximum(0, num_proyectos_año - 5).astype(float)

    satisfaccion_latente = (
        3.55
        - 0.115 * horas_extra_semana
        - 0.22 * sobrecarga_proyectos
        - 0.014 * distancia_casa_trabajo_km
        + 0.00028 * (salario_mensual - 2500.0)
        + 0.62 * tiene_ascenso_ultimos_2_años
        + 0.10 * capacitaciones_recibidas
        - 0.75 * estancamiento_alto_desempeno
        + rng.normal(loc=0.0, scale=0.52, size=n_samples)
    )
    # Cortes calibrados para obtener escala realista 1..5
    satisfaccion_laboral = np.digitize(
        satisfaccion_latente,
        bins=[1.75, 2.55, 3.45, 4.25],
    ) + 1
    satisfaccion_laboral = np.clip(satisfaccion_laboral, 1, 5).astype(int)

    # 11. Variable objetivo `renuncia`: 5 reglas de coherencia con interacciones no lineales
    # Regla 1: Burnout (satisfacción baja + horas extra altas + salto no lineal)
    regla_burnout = (
        -0.95 * (satisfaccion_laboral - 3.0)
        + 0.16 * (horas_extra_semana - 7.0)
        + 1.85 * ((satisfaccion_laboral <= 2) & (horas_extra_semana >= 11)).astype(float)
    )

    # Regla 2: Compensación baja + sobrecarga de proyectos
    regla_compensacion = (
        -0.00065 * (salario_mensual - 2500.0)
        + 0.18 * np.maximum(0, num_proyectos_año - 4)
        + 1.35 * ((salario_mensual < 2100.0) & (num_proyectos_año >= 6)).astype(float)
    )

    # Regla 3: Estancamiento de alto desempeño o bajo desempeño crítico
    regla_desempeno = (
        1.65 * estancamiento_alto_desempeno
        + 1.05 * (ultima_evaluacion_desempeño < 0.45).astype(float)
    )

    # Regla 4: Fricción de traslado + jornada extensa
    regla_traslado = (
        0.018 * (distancia_casa_trabajo_km - 22.0)
        + 1.05
        * ((distancia_casa_trabajo_km >= 45) & (horas_extra_semana >= 10)).astype(float)
    )

    # Regla 5: Factores protectores (ascenso, capacitación, antigüedad consolidada)
    regla_protectora = (
        -1.05 * tiene_ascenso_ultimos_2_años
        - 0.18 * capacitaciones_recibidas
        - 0.055 * np.minimum(años_en_empresa, 12)
    )

    logit_renuncia = (
        -2.55
        + regla_burnout
        + regla_compensacion
        + regla_desempeno
        + regla_traslado
        + regla_protectora
        + rng.normal(loc=0.0, scale=0.35, size=n_samples)
    )
    prob_renuncia = _sigmoid(logit_renuncia)
    renuncia = rng.binomial(n=1, p=prob_renuncia).astype(int)

    df = pd.DataFrame(
        {
            "edad": edad,
            "años_en_empresa": años_en_empresa,
            "salario_mensual": salario_mensual,
            "horas_extra_semana": horas_extra_semana,
            "satisfaccion_laboral": satisfaccion_laboral,
            "num_proyectos_año": num_proyectos_año,
            "distancia_casa_trabajo_km": distancia_casa_trabajo_km,
            "ultima_evaluacion_desempeño": ultima_evaluacion_desempeño,
            "capacitaciones_recibidas": capacitaciones_recibidas,
            "tiene_ascenso_ultimos_2_años": tiene_ascenso_ultimos_2_años,
            "renuncia": renuncia,
        }
    )
    return df


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Ejecuta aserciones estrictas de esquema, rangos y coherencia laboral."""
    assert list(df.columns) == EXPECTED_COLUMNS, (
        f"Columnas inesperadas: {list(df.columns)}"
    )
    assert len(df) >= 300, f"Se requieren >= 300 filas, hay {len(df)}"
    assert int(df.isna().sum().sum()) == 0, "El dataset contiene valores nulos."

    # Verificación estricta de rangos del enunciado
    assert df["edad"].between(22, 60).all()
    assert df["años_en_empresa"].between(0, 20).all()
    assert (df["años_en_empresa"] <= (df["edad"] - 21)).all(), (
        "Incoherencia: años_en_empresa excede edad laboral."
    )
    assert df["salario_mensual"].between(850.0, 7500.0).all()
    assert df["horas_extra_semana"].between(0, 20).all()
    assert df["satisfaccion_laboral"].isin([1, 2, 3, 4, 5]).all()
    assert df["num_proyectos_año"].between(1, 10).all()
    assert df["distancia_casa_trabajo_km"].between(1, 80).all()
    assert df["ultima_evaluacion_desempeño"].between(0.0, 1.0).all()
    assert df["capacitaciones_recibidas"].between(0, 5).all()
    assert df["tiene_ascenso_ultimos_2_años"].isin([0, 1]).all()
    assert (
        df.loc[df["años_en_empresa"] == 0, "tiene_ascenso_ultimos_2_años"] == 0
    ).all(), "Incoherencia: ascenso registrado con 0 años en la empresa."
    assert df["renuncia"].isin([0, 1]).all()

    tasa_renuncia = float(df["renuncia"].mean())
    assert 0.22 <= tasa_renuncia <= 0.30, (
        f"Tasa de renuncia ({tasa_renuncia:.3f}) fuera del rango realista [0.22, 0.30]."
    )

    corr_target = df.corr(numeric_only=True)["renuncia"].drop("renuncia")
    assert corr_target["satisfaccion_laboral"] < -0.25, (
        "Correlación de satisfacción laboral demasiado débil."
    )
    assert corr_target["horas_extra_semana"] > 0.20, (
        "Correlación de horas extra demasiado débil."
    )

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "null_count": int(df.isna().sum().sum()),
        "tasa_renuncia": round(tasa_renuncia, 4),
        "conteo_clases": {
            "0": int((df["renuncia"] == 0).sum()),
            "1": int((df["renuncia"] == 1).sum()),
        },
        "top_corr_con_renuncia": {
            k: round(float(v), 4)
            for k, v in corr_target.reindex(
                corr_target.abs().sort_values(ascending=False).index
            )
            .head(5)
            .items()
        },
    }


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    output_csv = root_dir / "data" / "empleados_renuncia.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df = generate_hr_dataset(n_samples=600, seed=42)
    summary = validate_dataset(df)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    print(f"Dataset guardado en: {output_csv}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
