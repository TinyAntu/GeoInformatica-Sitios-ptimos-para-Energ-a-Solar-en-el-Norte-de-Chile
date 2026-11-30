"""Análisis de desacople aptitud–rendimiento (punto 2 de la retroalimentación del profesor).

Pregunta: ¿las celdas que el modelo considera aptas producen más energía que la región?

Es un ANÁLISIS sobre productos del pipeline, no un entrenamiento: usa el mapa oficial de
aptitud (`data/results/aptitud/mapa_probabilidad_aptitud.tif`), que con `control_fuga.excluir_dedicadas`
ya proviene del modelo sin infraestructura dedicada y con hiperparámetros de Optuna (ver
src/infraestructura.py), y el rendimiento físico de solarpv-rs v0.4.0 (EPSG:32719).

Qué celdas entran al análisis:
  - con aptitud válida y rendimiento > 0: el motor deja en cero las celdas sin dato de GHI
    observado, y promediarlas como si produjeran cero sesgaría la región hacia abajo;
  - fuera de las zonas de exclusión (SNASPE, masas lacustres, áreas pobladas): no son
    terreno construible, y su aptitud forzada a 0 llenaría el Spearman de empates.

Calcula rendimiento medio y mediano de aptas vs. región, y la correlación de Spearman
aptitud–rendimiento por celda y agregada en bloques de 30 km del SBCV, con intervalos por
bootstrap de bloques (los bloques, no las celdas, son el tamaño de muestra efectivo).

Los bloques vecinos también están autocorrelacionados: tratarlos como independientes
subestima la incertidumbre. Por eso el Spearman por bloques lleva dos controles espaciales:
la prueba t modificada de Dutilleul (1993), que corrige los grados de libertad, y un
bootstrap de superbloques de 2 × 2 bloques (60 km).
"""

import os

import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr, t as student_t

from src.cruce_aptitud_rendimiento import _alinear_rendimiento, NODATA


def mascara_zonas_exclusion(rutas_exclusion: list, aptitud_path: str) -> np.ndarray:
    """Máscara booleana (True = zona de exclusión) sobre la grilla del mapa de aptitud.

    Rasteriza con el mismo criterio que el mapa de aptitud (`get_rasterized_mask`,
    `all_touched=True`), para excluir exactamente las celdas que el pipeline forzó a 0.
    """
    from scripts.generate_suitability_map import get_rasterized_mask

    with rasterio.open(aptitud_path) as apt:
        forma, transform, crs = (apt.height, apt.width), apt.transform, apt.crs
    mascara = np.zeros(forma, dtype=bool)
    for ruta in rutas_exclusion:
        if not ruta or not os.path.exists(ruta):
            print(f"  [AVISO] Capa de exclusión no encontrada, se omite: {ruta}")
            continue
        capa = gpd.read_file(ruta).to_crs(crs)
        mascara |= get_rasterized_mask(capa, forma, transform, fill=0, default_value=1) == 1
    return mascara


def alinear_y_cruzar(aptitud_path: str, rendimiento_path: str, umbral: float = 0.70,
                     mascara_exclusion: np.ndarray | None = None) -> dict:
    """Alinea celda a celda el mapa de aptitud y el mapa de rendimiento físico.

    `mascara_exclusion` (True = excluir) quita las zonas de exclusión territorial. También se
    excluyen las celdas con rendimiento <= 0 (sin dato de GHI observado en el motor).

    Devuelve un diccionario con los arrays alineados, máscaras y estadísticas descriptivas base.
    """
    with rasterio.open(aptitud_path) as apt:
        aptitud = apt.read(1).astype(np.float32)
        transform = apt.transform
        crs = apt.crs
        rendimiento = _alinear_rendimiento(rendimiento_path, apt)

    con_aptitud = (aptitud != NODATA) & np.isfinite(aptitud) & np.isfinite(rendimiento)
    sin_ghi = con_aptitud & (rendimiento <= 0)
    en_exclusion = (con_aptitud & mascara_exclusion if mascara_exclusion is not None
                    else np.zeros_like(con_aptitud))
    base_valida = con_aptitud & ~sin_ghi & ~en_exclusion
    if not base_valida.any():
        raise ValueError("No hay celdas válidas coincidentes entre aptitud y rendimiento.")

    aptas = base_valida & (aptitud >= umbral)

    y_region = rendimiento[base_valida]
    y_aptas = rendimiento[aptas]

    stats_descriptivas = {
        'umbral_probabilidad': float(umbral),
        'celdas_excluidas_sin_ghi': int(sin_ghi.sum()),
        'celdas_excluidas_zonas_exclusion': int((en_exclusion & ~sin_ghi).sum()),
        'celdas_validas': int(base_valida.sum()),
        'celdas_aptas': int(aptas.sum()),
        'pct_aptas': round(100.0 * float(aptas.sum()) / float(base_valida.sum()), 2),
        'rendimiento_region': {
            'media': round(float(y_region.mean()), 2),
            'mediana': round(float(np.median(y_region)), 2),
            'min': round(float(y_region.min()), 2),
            'max': round(float(y_region.max()), 2),
        },
        'rendimiento_aptas': {
            'media': round(float(y_aptas.mean()), 2) if len(y_aptas) else None,
            'mediana': round(float(np.median(y_aptas)), 2) if len(y_aptas) else None,
            'min': round(float(y_aptas.min()), 2) if len(y_aptas) else None,
            'max': round(float(y_aptas.max()), 2) if len(y_aptas) else None,
        },
        'ganancia_media_pct': (
            round(float(100.0 * (y_aptas.mean() / y_region.mean() - 1.0)), 2)
            if len(y_aptas) else None
        ),
        'ganancia_mediana_pct': (
            round(float(100.0 * (np.median(y_aptas) / np.median(y_region) - 1.0)), 2)
            if len(y_aptas) else None
        ),
    }

    return {
        'aptitud': aptitud,
        'rendimiento': rendimiento,
        'base_valida': base_valida,
        'aptas': aptas,
        'transform': transform,
        'crs': crs,
        'stats': stats_descriptivas,
    }


def _asignar_grilla_bloques(transform, mascara: np.ndarray, tamano_bloque_km: float = 30.0) -> dict:
    """Asigna coordenadas UTM, bloques regulares y superbloques 2x2 a las celdas válidas."""
    rows, cols = np.where(mascara)
    xs = transform[2] + cols * transform[0] + transform[0] / 2.0
    ys = transform[5] + rows * transform[4] + transform[4] / 2.0
    bloque_m = tamano_bloque_km * 1000.0
    bx = np.floor(xs / bloque_m).astype(np.int64)
    by = np.floor(ys / bloque_m).astype(np.int64)
    block_ids = bx * 1_000_003 + by
    # Agrupación jerárquica 2x2: cada superbloque cubre (2 * tamano_bloque_km)^2
    sbx = bx // 2
    sby = by // 2
    superblock_ids = sbx * 1_000_003 + sby
    return {
        'xs': xs,
        'ys': ys,
        'block_ids': block_ids,
        'superblock_ids': superblock_ids,
    }


def asignar_bloques_a_celdas(transform, mascara: np.ndarray, tamano_bloque_km: float = 30.0) -> np.ndarray:
    """Calcula el identificador único de bloque espacial de 30 km para cada celda en la máscara."""
    return _asignar_grilla_bloques(transform, mascara, tamano_bloque_km)['block_ids']


def _agregar_por_bloques(apt_vals: np.ndarray, rend_vals: np.ndarray, transform,
                        mascara: np.ndarray, tamano_bloque_km: float = 30.0) -> dict:
    """Agrega celdas válidas por bloque de 30 km calculando medias, centroides y superbloques 2x2."""
    grilla = _asignar_grilla_bloques(transform, mascara, tamano_bloque_km)
    unique_b, first_idx, block_indices = np.unique(
        grilla['block_ids'], return_index=True, return_inverse=True
    )
    counts = np.bincount(block_indices)
    apt_b = np.bincount(block_indices, weights=apt_vals) / counts
    rend_b = np.bincount(block_indices, weights=rend_vals) / counts
    x_centro = np.bincount(block_indices, weights=grilla['xs']) / counts
    y_centro = np.bincount(block_indices, weights=grilla['ys']) / counts
    coords_b = np.column_stack((x_centro, y_centro))
    superblock_b = grilla['superblock_ids'][first_idx]

    return {
        'apt_b': apt_b,
        'rend_b': rend_b,
        'coords_b': coords_b,
        'counts': counts,
        'block_indices': block_indices,
        'superblock_b': superblock_b,
        'n_bloques': int(len(unique_b)),
        'n_superbloques': int(len(np.unique(superblock_b))),
        'mediana_celdas_por_bloque': int(np.median(counts)),
    }


def prueba_t_dutilleul(x: np.ndarray, y: np.ndarray, coords: np.ndarray,
                       usar_rangos: bool = True, n_clases: int | None = None) -> dict:
    """Prueba t modificada de Dutilleul (1993) para correlación espacial con autocorrelación.

    Estima los grados de libertad efectivos (gl_efectivos) corrigiendo la varianza del
    coeficiente de correlación mediante las matrices de autocovarianza espacial por clases
    de distancia (Dutilleul, 1993, Biometrics 49: 305-314).

    Parámetros:
        x, y: Vectores 1D de valores por bloque/sitio.
        coords: Array (n, 2) con coordenadas espaciales en metros (UTM 19S).
        usar_rangos: Si True, transforma x e y a rangos (coherente con Spearman);
                     si False, evalúa sobre las medias crudas (Pearson).
        n_clases: Número de clases de distancia; por defecto usa la regla de Sturges.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    coords_arr = np.asarray(coords, dtype=np.float64)

    valido = np.isfinite(x_arr) & np.isfinite(y_arr) & np.all(np.isfinite(coords_arr), axis=1)
    x_arr = x_arr[valido]
    y_arr = y_arr[valido]
    coords_arr = coords_arr[valido]

    n = len(x_arr)
    gl_clasicos = max(0, n - 2)
    clave_r = 'rho' if usar_rangos else 'r'

    if n < 4:
        return {
            clave_r: 0.0,
            'gl_clasicos': gl_clasicos,
            'gl_efectivos': float(gl_clasicos),
            'factor_reduccion_gl': 1.0,
            't_estadistico': 0.0,
            'p_valor': 1.0,
            'n_clases_distancia': 0,
        }

    vx = rankdata(x_arr, method='average') if usar_rangos else x_arr
    vy = rankdata(y_arr, method='average') if usar_rangos else y_arr

    dx = vx - np.mean(vx)
    dy = vy - np.mean(vy)
    ss_x = float(np.dot(dx, dx))
    ss_y = float(np.dot(dy, dy))
    if ss_x <= 0.0 or ss_y <= 0.0:
        return {
            clave_r: 0.0,
            'gl_clasicos': gl_clasicos,
            'gl_efectivos': float(gl_clasicos),
            'factor_reduccion_gl': 1.0,
            't_estadistico': 0.0,
            'p_valor': 1.0,
            'n_clases_distancia': 0,
        }

    r = float(np.clip(np.dot(dx, dy) / np.sqrt(ss_x * ss_y), -1.0, 1.0))

    dists_pares = pdist(coords_arr, metric='euclidean')
    n_pares = len(dists_pares)
    if n_clases is None:
        n_clases = max(3, int(np.ceil(1.0 + 3.322 * np.log10(max(n_pares, 2)))))

    d_min = float(dists_pares.min())
    d_max = float(dists_pares.max())

    # Sin variación espacial en coordenadas, no es posible estimar lags de distancia
    if d_max <= d_min:
        t_est = r * np.sqrt(gl_clasicos / max(1.0 - r * r, 1e-12))
        p_val = float(2.0 * student_t.sf(abs(t_est), df=max(gl_clasicos, 1)))
        return {
            clave_r: round(r, 4),
            'gl_clasicos': gl_clasicos,
            'gl_efectivos': float(gl_clasicos),
            'factor_reduccion_gl': 1.0,
            't_estadistico': round(float(t_est), 4),
            'p_valor': round(p_val, 6),
            'n_clases_distancia': 1,
        }

    iu, ju = np.triu_indices(n, k=1)
    prod_x = dx[iu] * dx[ju]
    prod_y = dy[iu] * dy[ju]

    # Construir matrices de autocovarianza muestral por clase de distancia
    bordes = np.linspace(d_min, d_max, n_clases + 1)
    sigma_x = np.eye(n, dtype=np.float64) * (ss_x / n)
    sigma_y = np.eye(n, dtype=np.float64) * (ss_y / n)

    clases_activas = 0
    for k in range(n_clases):
        if k < n_clases - 1:
            mask_k = (dists_pares >= bordes[k]) & (dists_pares < bordes[k + 1])
        else:
            mask_k = (dists_pares >= bordes[k]) & (dists_pares <= bordes[k + 1])

        if not np.any(mask_k):
            continue

        clases_activas += 1
        cov_x_k = float(np.mean(prod_x[mask_k]))
        cov_y_k = float(np.mean(prod_y[mask_k]))
        ik = iu[mask_k]
        jk = ju[mask_k]
        sigma_x[ik, jk] = cov_x_k
        sigma_x[jk, ik] = cov_x_k
        sigma_y[ik, jk] = cov_y_k
        sigma_y[jk, ik] = cov_y_k

    # Matriz de centrado B = I - (1/n) 1 1^T aplicada directamente sobre filas/columnas
    sigma_xc = (
        sigma_x
        - sigma_x.mean(axis=1, keepdims=True)
        - sigma_x.mean(axis=0, keepdims=True)
        + sigma_x.mean()
    )
    sigma_yc = (
        sigma_y
        - sigma_y.mean(axis=1, keepdims=True)
        - sigma_y.mean(axis=0, keepdims=True)
        + sigma_y.mean()
    )

    tr_x = float(np.trace(sigma_xc))
    tr_y = float(np.trace(sigma_yc))
    tr_xy = float(np.sum(sigma_xc * sigma_yc))

    if tr_xy <= 1e-15 or tr_x <= 0.0 or tr_y <= 0.0:
        v_hat = float(gl_clasicos)
    else:
        v_hat = (tr_x * tr_y) / tr_xy - 1.0
        # Resguardo numérico en muestras pequeñas o con lags ruidosos
        v_hat = max(v_hat, 1.0)

    if abs(r) >= 1.0 - 1e-12:
        t_est = np.sign(r) * np.inf
        p_val = 0.0
    else:
        t_est = r * np.sqrt(v_hat / (1.0 - r * r))
        p_val = float(2.0 * student_t.sf(abs(t_est), df=v_hat))

    return {
        clave_r: round(r, 4),
        'gl_clasicos': gl_clasicos,
        'gl_efectivos': round(float(v_hat), 2),
        'factor_reduccion_gl': round(float(v_hat / gl_clasicos), 4) if gl_clasicos > 0 else 1.0,
        't_estadistico': round(float(t_est), 4) if np.isfinite(t_est) else float(t_est),
        'p_valor': round(p_val, 6),
        'n_clases_distancia': clases_activas,
    }


def _spearman_rapido(x: np.ndarray, y: np.ndarray, fallback_rho: float) -> float:
    """Calcula rho de Spearman sin el overhead de p-valor ni validaciones repetidas."""
    rx = rankdata(x, method='average')
    ry = rankdata(y, method='average')
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return float(fallback_rho)
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def _evaluar_lote_grupos(grupos_data: list, lotes_idx: np.ndarray, fallback_rho: float) -> np.ndarray:
    """Evalúa un lote de réplicas bootstrap sobre grupos espaciales pre-indexados."""
    out = np.empty(len(lotes_idx), dtype=np.float64)
    for k, sampled_gi in enumerate(lotes_idx):
        a_parts = [grupos_data[gi][0] for gi in sampled_gi if len(grupos_data[gi][0]) > 0]
        r_parts = [grupos_data[gi][1] for gi in sampled_gi if len(grupos_data[gi][1]) > 0]
        if a_parts:
            out[k] = _spearman_rapido(np.concatenate(a_parts), np.concatenate(r_parts), fallback_rho)
        else:
            out[k] = fallback_rho
    return out


def _bootstrap_spearman_por_grupos(apt_vals: np.ndarray, rend_vals: np.ndarray,
                                   group_ids: np.ndarray, n_bootstrap: int,
                                   rng: np.random.Generator, fallback_rho: float) -> dict:
    """Ejecuta bootstrap espacial remuestreando con reemplazo grupos espaciales completos."""
    unique_g, inv_g = np.unique(group_ids, return_inverse=True)
    n_grupos = len(unique_g)

    if n_grupos < 2:
        return {
            'n_grupos': int(n_grupos),
            'ic_95_inferior': round(float(fallback_rho), 4),
            'ic_95_superior': round(float(fallback_rho), 4),
            'std_bootstrap': 0.0,
        }

    # Si cada grupo contiene exactamente 1 observación (p. ej. bloques de 30 km), se indexa directo
    if n_grupos == len(apt_vals):
        boot_rhos = np.empty(n_bootstrap, dtype=np.float64)
        for i in range(n_bootstrap):
            idx = rng.choice(n_grupos, size=n_grupos, replace=True)
            boot_rhos[i] = _spearman_rapido(apt_vals[idx], rend_vals[idx], fallback_rho)
    else:
        grupos_data = [
            (apt_vals[inv_g == gi], rend_vals[inv_g == gi])
            for gi in range(n_grupos)
        ]
        matriz_muestreos = rng.integers(0, n_grupos, size=(n_bootstrap, n_grupos))
        # Paralelizar solo cuando el volumen por réplica justifica el arranque de workers
        if len(apt_vals) > 5000 and n_bootstrap >= 500:
            n_workers = max(1, min(os.cpu_count() or 1, 12))
            lotes = np.array_split(matriz_muestreos, n_workers * 2)
            partes = joblib.Parallel(n_jobs=n_workers)(
                joblib.delayed(_evaluar_lote_grupos)(grupos_data, lote, fallback_rho)
                for lote in lotes if len(lote) > 0
            )
            boot_rhos = np.concatenate(partes)
        else:
            boot_rhos = _evaluar_lote_grupos(grupos_data, matriz_muestreos, fallback_rho)

    ic = np.nanpercentile(boot_rhos, [2.5, 97.5])
    return {
        'n_grupos': int(n_grupos),
        'ic_95_inferior': round(float(ic[0]), 4),
        'ic_95_superior': round(float(ic[1]), 4),
        'std_bootstrap': round(float(np.nanstd(boot_rhos)), 4),
    }


def _evaluar_ambito_desacople(apt_vals: np.ndarray, rend_vals: np.ndarray, transform,
                              mascara: np.ndarray, tamano_bloque_km: float,
                              n_bootstrap: int, submuestra_max: int,
                              rng_clasico: np.random.Generator,
                              rng_super: np.random.Generator) -> dict:
    """Calcula correlaciones por celda y por bloque (incluyendo Dutilleul y superbloques 2x2)."""
    # Sin p-valor por celda: con millones de celdas autocorrelacionadas siempre sale ~0 y no
    # significa nada; la inferencia va por bloques.
    rho_celda = spearmanr(apt_vals, rend_vals).statistic
    agregado = _agregar_por_bloques(apt_vals, rend_vals, transform, mascara, tamano_bloque_km)

    apt_b = agregado['apt_b']
    rend_b = agregado['rend_b']
    rho_bloque, pval_bloque = spearmanr(apt_b, rend_b)

    # Bootstrap de bloques de 30 km (unidad = bloque individual)
    boot_bloque = _bootstrap_spearman_por_grupos(
        apt_b, rend_b, np.arange(agregado['n_bloques']), n_bootstrap, rng_clasico, rho_bloque
    )

    # Cluster/Block bootstrap para correlación por celda (submuestreo uniforme para eficiencia)
    sub_paso = max(1, len(apt_vals) // submuestra_max)
    sub_idx = np.arange(0, len(apt_vals), sub_paso)
    boot_celda = _bootstrap_spearman_por_grupos(
        apt_vals[sub_idx],
        rend_vals[sub_idx],
        agregado['block_indices'][sub_idx],
        n_bootstrap,
        rng_clasico,
        rho_celda,
    )

    # Control espacial 1: Prueba t modificada de Dutilleul (1993) sobre rangos y medias crudas
    dutilleul_spearman = prueba_t_dutilleul(
        apt_b, rend_b, agregado['coords_b'], usar_rangos=True
    )
    dutilleul_pearson = prueba_t_dutilleul(
        apt_b, rend_b, agregado['coords_b'], usar_rangos=False
    )

    # Control espacial 2: Bootstrap espacial con superbloques 2x2 (60 km)
    boot_super = _bootstrap_spearman_por_grupos(
        apt_b, rend_b, agregado['superblock_b'], n_bootstrap, rng_super, rho_bloque
    )

    return {
        'n_celdas': int(len(apt_vals)),
        'n_bloques_30km': agregado['n_bloques'],
        'n_superbloques_60km': agregado['n_superbloques'],
        'mediana_celdas_por_bloque': agregado['mediana_celdas_por_bloque'],
        'spearman_celda': {
            'rho': round(float(rho_celda), 4),
            'ic_95_inferior': boot_celda['ic_95_inferior'],
            'ic_95_superior': boot_celda['ic_95_superior'],
            'std_bootstrap': boot_celda['std_bootstrap'],
        },
        'spearman_bloque': {
            'rho': round(float(rho_bloque), 4),
            'p_valor': round(float(pval_bloque), 6),
            'ic_95_inferior': boot_bloque['ic_95_inferior'],
            'ic_95_superior': boot_bloque['ic_95_superior'],
            'std_bootstrap': boot_bloque['std_bootstrap'],
            'dutilleul_spearman': dutilleul_spearman,
            'dutilleul_pearson': dutilleul_pearson,
            'bootstrap_superbloques_60km': {
                'n_superbloques': boot_super['n_grupos'],
                'tamano_superbloque_km': float(tamano_bloque_km * 2.0),
                'ic_95_inferior': boot_super['ic_95_inferior'],
                'ic_95_superior': boot_super['ic_95_superior'],
                'std_bootstrap': boot_super['std_bootstrap'],
            },
        },
    }


def calcular_estadisticas_desacople(cruce: dict, tamano_bloque_km: float = 30.0,
                                   n_bootstrap: int = 10000, random_state: int = 42) -> dict:
    """Calcula todas las métricas de desacople requeridas:

    - Rendimiento medio y mediano regional vs. celdas aptas.
    - Correlación de Spearman por celda y por bloque de 30 km.
    - Intervalo de confianza por Bootstrap espacial de bloques al 95%.
    - Control espacial 1: Prueba t modificada de Dutilleul (rangos/Spearman y medias crudas/Pearson).
    - Control espacial 2: Bootstrap espacial con superbloques de 2x2 bloques (60 km).
    """
    aptitud = cruce['aptitud']
    rendimiento = cruce['rendimiento']
    base_valida = cruce['base_valida']
    aptas = cruce['aptas']
    transform = cruce['transform']
    stats_base = cruce['stats']

    # Spearman y el bootstrap de bloques necesitan al menos un par de bloques con celdas
    # aptas; sin ellos scipy/numpy fallarían con un error que no dice la causa.
    n_aptas = int(aptas.sum())
    if n_aptas < 3:
        raise ValueError(f"Solo hay {n_aptas} celdas aptas con rendimiento válido: no se puede "
                         "medir el desacople. Revisa el umbral, la zona o el ráster de rendimiento.")

    rng_clasico = np.random.default_rng(random_state)
    # Flujo independiente para superbloques 2x2 preservando reproducibilidad del flujo base
    rng_super = np.random.default_rng(np.random.SeedSequence([random_state, 60]))

    region = _evaluar_ambito_desacople(
        aptitud[base_valida],
        rendimiento[base_valida],
        transform,
        base_valida,
        tamano_bloque_km,
        n_bootstrap,
        submuestra_max=200_000,
        rng_clasico=rng_clasico,
        rng_super=rng_super,
    )

    aptas_res = _evaluar_ambito_desacople(
        aptitud[aptas],
        rendimiento[aptas],
        transform,
        aptas,
        tamano_bloque_km,
        n_bootstrap,
        submuestra_max=100_000,
        rng_clasico=rng_clasico,
        rng_super=rng_super,
    )

    resultados = {
        'resumen_rendimiento': stats_base,
        'tamano_bloque_km': tamano_bloque_km,
        'tamano_superbloque_km': float(tamano_bloque_km * 2.0),
        'n_bootstrap': n_bootstrap,
        'random_state': random_state,
        'region': region,
        'aptas': aptas_res,
    }

    return resultados


def _filas_control_espacial(ambito: dict, sufijo: str, etiqueta: str) -> list:
    """Filas del CSV con los dos controles espaciales del Spearman por bloques de un ámbito."""
    sb = ambito['spearman_bloque']
    ds, dp, bs = sb['dutilleul_spearman'], sb['dutilleul_pearson'], sb['bootstrap_superbloques_60km']
    return [
        {
            'categoria': 'Control Espacial (Dutilleul)',
            'metrica': f'spearman_dutilleul_bloques_30km_{sufijo}',
            'ambito': f'Agregada por Bloques de 30 km ({etiqueta})',
            'valor': ds['rho'],
            'unidad': 'rho',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': ds['p_valor'],
            'descripcion': (f"Prueba t modificada de Dutilleul sobre rangos (Spearman): "
                            f"gl_clasicos={ds['gl_clasicos']} -> gl_efectivos={ds['gl_efectivos']}"),
        },
        {
            'categoria': 'Control Espacial (Dutilleul)',
            'metrica': f'pearson_dutilleul_bloques_30km_{sufijo}',
            'ambito': f'Agregada por Bloques de 30 km ({etiqueta})',
            'valor': dp['r'],
            'unidad': 'r',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': dp['p_valor'],
            'descripcion': (f"Prueba t modificada de Dutilleul sobre medias crudas (Pearson): "
                            f"gl_clasicos={dp['gl_clasicos']} -> gl_efectivos={dp['gl_efectivos']}"),
        },
        {
            'categoria': 'Control Espacial (Superbloques 60 km)',
            'metrica': f'spearman_bootstrap_superbloques_60km_{sufijo}',
            'ambito': f'Agregada por Bloques 30 km, IC en Superbloques 2x2 ({etiqueta})',
            'valor': sb['rho'],
            'unidad': 'rho',
            'ic_95_inferior': bs['ic_95_inferior'],
            'ic_95_superior': bs['ic_95_superior'],
            'p_valor': '',
            'descripcion': f"Bootstrap espacial por superbloques 2x2 de 60 km (G={bs['n_superbloques']})",
        },
    ]


def exportar_tabla_csv(resultados: dict, out_csv_path: str) -> pd.DataFrame:
    """Construye y guarda la tabla CSV con todas las métricas del análisis de desacople."""
    r = resultados['resumen_rendimiento']
    reg = resultados['region']
    apt = resultados['aptas']

    filas = [
        {
            'categoria': 'Rendimiento Físico',
            'metrica': 'rendimiento_medio_regional',
            'ambito': 'Region Completa (Antofagasta + Atacama)',
            'valor': r['rendimiento_region']['media'],
            'unidad': 'kWh/kWp/año',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Media de rendimiento físico anual en todas las celdas válidas de la región',
        },
        {
            'categoria': 'Rendimiento Físico',
            'metrica': 'rendimiento_mediano_regional',
            'ambito': 'Region Completa (Antofagasta + Atacama)',
            'valor': r['rendimiento_region']['mediana'],
            'unidad': 'kWh/kWp/año',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Mediana de rendimiento físico anual en la región',
        },
        {
            'categoria': 'Rendimiento Físico',
            'metrica': 'rendimiento_medio_aptas',
            'ambito': 'Celdas Aptas (Probabilidad RF >= 0.70)',
            'valor': r['rendimiento_aptas']['media'],
            'unidad': 'kWh/kWp/año',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Media de rendimiento físico anual en celdas clasificadas como aptas',
        },
        {
            'categoria': 'Rendimiento Físico',
            'metrica': 'rendimiento_mediano_aptas',
            'ambito': 'Celdas Aptas (Probabilidad RF >= 0.70)',
            'valor': r['rendimiento_aptas']['mediana'],
            'unidad': 'kWh/kWp/año',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Mediana de rendimiento físico anual en celdas aptas',
        },
        {
            'categoria': 'Comparación Rendimiento',
            'metrica': 'ganancia_media_aptas_vs_region',
            'ambito': 'Aptas vs Región',
            'valor': r['ganancia_media_pct'],   # numérico: la unidad va en su columna
            'unidad': '%',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Diferencia porcentual del rendimiento medio en zonas aptas respecto al regional',
        },
        {
            'categoria': 'Comparación Rendimiento',
            'metrica': 'ganancia_mediana_aptas_vs_region',
            'ambito': 'Aptas vs Región',
            'valor': r['ganancia_mediana_pct'],
            'unidad': '%',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Diferencia porcentual de la mediana en zonas aptas respecto al regional',
        },
        {
            'categoria': 'Cobertura Territorial',
            'metrica': 'celdas_validas_totales',
            'ambito': 'Region Completa',
            'valor': r['celdas_validas'],
            'unidad': 'celdas',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Número total de celdas válidas evaluadas en la grilla de 100 m',
        },
        {
            'categoria': 'Cobertura Territorial',
            'metrica': 'celdas_excluidas_sin_ghi',
            'ambito': 'Region Completa',
            'valor': r.get('celdas_excluidas_sin_ghi', ''),
            'unidad': 'celdas',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Celdas con rendimiento <= 0 (sin dato de GHI observado en el motor), excluidas',
        },
        {
            'categoria': 'Cobertura Territorial',
            'metrica': 'celdas_excluidas_zonas_exclusion',
            'ambito': 'Region Completa',
            'valor': r.get('celdas_excluidas_zonas_exclusion', ''),
            'unidad': 'celdas',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Celdas en SNASPE, masas lacustres o áreas pobladas (no construibles), excluidas',
        },
        {
            'categoria': 'Cobertura Territorial',
            'metrica': 'celdas_aptas_totales',
            'ambito': 'Zonas Aptas (P >= 0.70)',
            'valor': r['celdas_aptas'],
            'unidad': 'celdas',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': f"Número de celdas con aptitud >= 0.70 ({r['pct_aptas']}% del territorio)",
        },
        {
            'categoria': 'Estructura Espacial',
            'metrica': 'n_bloques_espaciales_30km_region',
            'ambito': 'Region Completa',
            'valor': reg['n_bloques_30km'],
            'unidad': 'bloques',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Número de bloques regulares de 30 km con celdas válidas (SBCV)',
        },
        {
            'categoria': 'Estructura Espacial',
            'metrica': 'mediana_celdas_por_bloque_30km_region',
            'ambito': 'Region Completa',
            'valor': reg['mediana_celdas_por_bloque'],
            'unidad': 'celdas/bloque',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Mediana de celdas válidas por bloque de 30 km en la región',
        },
        {
            'categoria': 'Estructura Espacial',
            'metrica': 'n_superbloques_espaciales_60km_region',
            'ambito': 'Region Completa',
            'valor': reg['n_superbloques_60km'],
            'unidad': 'superbloques',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Número de superbloques 2x2 (60 km) con al menos un bloque válido',
        },
        {
            'categoria': 'Estructura Espacial',
            'metrica': 'n_bloques_espaciales_30km_aptas',
            'ambito': 'Zonas Aptas',
            'valor': apt['n_bloques_30km'],
            'unidad': 'bloques',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Número de bloques de 30 km que contienen al menos una celda apta',
        },
        {
            'categoria': 'Estructura Espacial',
            'metrica': 'n_superbloques_espaciales_60km_aptas',
            'ambito': 'Zonas Aptas',
            'valor': apt['n_superbloques_60km'],
            'unidad': 'superbloques',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': 'Número de superbloques 2x2 (60 km) con al menos un bloque apto',
        },
        {
            'categoria': 'Correlación de Spearman',
            'metrica': 'spearman_rho_celda_regional',
            'ambito': 'Por Celda (Región Completa)',
            'valor': reg['spearman_celda']['rho'],
            'unidad': 'rho',
            'ic_95_inferior': reg['spearman_celda']['ic_95_inferior'],
            'ic_95_superior': reg['spearman_celda']['ic_95_superior'],
            'p_valor': '',
            'descripcion': ('Correlación de Spearman entre aptitud y rendimiento celda a celda regional. '
                            'Sin p-valor: las celdas están autocorrelacionadas; usar el IC por bloques'),
        },
        {
            'categoria': 'Correlación de Spearman',
            'metrica': 'spearman_rho_bloques_30km_regional',
            'ambito': 'Agregada por Bloques de 30 km (Región)',
            'valor': reg['spearman_bloque']['rho'],
            'unidad': 'rho',
            'ic_95_inferior': reg['spearman_bloque']['ic_95_inferior'],
            'ic_95_superior': reg['spearman_bloque']['ic_95_superior'],
            'p_valor': reg['spearman_bloque']['p_valor'],
            'descripcion': ('Correlación de Spearman agregada a nivel de bloque (SBCV 30 km). '
                            'p de la aproximación t clásica (bloques independientes); '
                            'IC por bootstrap de bloques de 30 km'),
        },
        *_filas_control_espacial(reg, 'regional', 'Región'),
        {
            'categoria': 'Correlación de Spearman',
            'metrica': 'spearman_rho_celda_aptas',
            'ambito': 'Por Celda (Subconjunto Aptas)',
            'valor': apt['spearman_celda']['rho'],
            'unidad': 'rho',
            'ic_95_inferior': apt['spearman_celda']['ic_95_inferior'],
            'ic_95_superior': apt['spearman_celda']['ic_95_superior'],
            'p_valor': '',
            'descripcion': 'Correlación de Spearman dentro de las celdas clasificadas como aptas',
        },
        {
            'categoria': 'Correlación de Spearman',
            'metrica': 'spearman_rho_bloques_30km_aptas',
            'ambito': 'Agregada por Bloques de 30 km (Aptas)',
            'valor': apt['spearman_bloque']['rho'],
            'unidad': 'rho',
            'ic_95_inferior': apt['spearman_bloque']['ic_95_inferior'],
            'ic_95_superior': apt['spearman_bloque']['ic_95_superior'],
            'p_valor': apt['spearman_bloque']['p_valor'],
            'descripcion': 'Correlación de Spearman agregada por bloque en celdas aptas',
        },
        *_filas_control_espacial(apt, 'aptas', 'Aptas'),
        {
            'categoria': 'Metodología Bootstrap',
            'metrica': 'replicas_bootstrap_bloques',
            'ambito': 'Bloques Espaciales 30 km',
            'valor': resultados['n_bootstrap'],
            'unidad': 'réplicas',
            'ic_95_inferior': '',
            'ic_95_superior': '',
            'p_valor': '',
            'descripcion': f"Remuestreo con reemplazo de bloques espaciales (random_state={resultados['random_state']})",
        },
    ]

    df_out = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df_out.to_csv(out_csv_path, index=False, encoding='utf-8')
    print(f"  [TABLA CSV] Guardada exitosamente en: {out_csv_path}")
    return df_out
