"""
ExpandByPeriods: genera variables temporales por individuo y por categoría.

Para cada columna de valores y cada individuo (``keys_id``), ordenado en el tiempo (``keys_time``),
se generan familias de variables. Por defecto se generan las cinco primeras (compatibles con las
versiones anteriores); el resto se activan con ``features``.

=============  =============================================================  ==============================
Familia        Qué genera                                                     Nombre
=============  =============================================================  ==============================
lags           El valor de hace ``k`` periodos, para cada ``k`` de ``lags``   ``{v}_lag_{k}``
windows        Cada métrica de ``metrics`` en la ventana de ``p`` periodos    ``{v}_lag_{p}_{m}``
ratios         Valor actual / ventana, y ventana corta / ventana larga        ``{v}_over_{p}_{m}``,
                                                                              ``{v}_lag_{p}_{m}_over_{pp}_{m}``
category       Métrica de la categoría en cada periodo, con sus lags,         ``{v}_{cat}_{m}`` (+ sufijos)
               ventanas y ratios
mixed          Ratios del individuo frente a su categoría                     ``{v}_over_{cat}_{m}``, ...
changes        Diferencia y variación relativa frente a cada lag              ``{v}_diff_{k}``, ``{v}_pct_{k}``
volatility     Desviación típica de la ventana y z-score del valor actual     ``{v}_lag_{p}_std``,
                                                                              ``{v}_zscore_{p}``
ewm            Media móvil exponencial (más peso a lo reciente)               ``{v}_ewm_{s}``
slope          Pendiente de una regresión lineal sobre la ventana             ``{v}_slope_{p}``
history        Periodos de historia del individuo y periodos desde el         ``n_periods``,
               último valor distinto de cero                                  ``{v}_periods_since_nonzero``
=============  =============================================================  ==============================

Notas importantes
-----------------
- Con ``horizon=0`` (por defecto) la ventana INCLUYE el periodo actual: ``X_lag_3_avg`` es la media de
  este periodo y los dos anteriores. Con ``horizon=h``, todas las variables se desplazan ``h`` periodos y
  solo usan información disponible ``h`` periodos antes de cada fila. Úsalo cuando la variable objetivo
  sea del mismo periodo (``horizon=1``) o de más adelante, para evitar fugas de información. En ese caso,
  no uses como variable las columnas originales de ``value_columns``: usa ``expanded_features``.
- Los lags cuentan filas. Si a un individuo le falta un periodo, el "lag 1" es el último disponible:
  la clase avisa (``check_gaps``) o completa el calendario (``fill_gaps=True``).
- Los ratios con denominador 0 se dejan como NaN.
- Las categorías pueden cambiar con el tiempo: la métrica se calcula por categoría y periodo.
- El DataFrame de entrada no se modifica.
"""
import logging
import time
import warnings
from datetime import timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

FAMILIAS_BASE = ['lags', 'windows', 'ratios', 'category', 'mixed']
FAMILIAS_EXTRA = ['changes', 'volatility', 'ewm', 'slope', 'history']

# Métricas con cálculo rápido: sumas acumuladas (sum, mean) o ventanas nativas de pandas (max, min, median)
_RAPIDAS = {np.sum: 'sum', 'sum': 'sum', np.mean: 'mean', 'mean': 'mean', 'avg': 'mean',
            np.max: 'max', 'max': 'max', np.min: 'min', 'min': 'min', np.median: 'median', 'median': 'median',
            'std': 'std'}


def _nombre_rapido(metrica):
    try:
        return _RAPIDAS.get(metrica)
    except TypeError:              # objetos no hashables
        return None


class ExpandByPeriods:

    def __init__(
            self,
            data: pd.DataFrame,
            keys_id: List[str],
            keys_time: List[str],
            periods: List[int],
            value_columns: List[str],
            atemporal_category_columns: List[List[str]],
            metrics: Dict[str, Any],
            metrics_talib: Optional[Dict[str, Any]] = None,
            periods_talib: Optional[List[int]] = None,
            n_jobs: int = 1,
            check_gaps: bool = True,
            lags: Optional[List[int]] = None,
            features: Optional[List[str]] = None,
            horizon: int = 0,
            ewm_spans: Optional[List[int]] = None,
            category_exclude_self: bool = False,
            fill_gaps: bool = False,
            dtype: str = 'float64',
            keep_original: bool = True,
    ):
        """
        Parameters
        ----------
        data : DataFrame con una fila por individuo y periodo. No se modifica.
        keys_id : columnas que identifican al individuo.
        keys_time : columnas que identifican el periodo (ordenables).
        periods : tamaños de las ventanas, en número de periodos. Por ejemplo, [3, 6].
        value_columns : columnas numéricas a expandir.
        atemporal_category_columns : grupos de columnas de categoría, p. ej. [['region'], ['region', 'tipo']].
        metrics : nombre -> función de agregación para las ventanas, p. ej. {'sum': np.sum, 'avg': np.mean}.
            ``np.sum`` y ``np.mean`` se calculan con sumas acumuladas; ``np.max``, ``np.min`` y ``np.median``,
            con ventanas de pandas; cualquier otra función, con ``rolling().apply`` (con numba si está instalado).
        metrics_talib, periods_talib : opcional, funciones de TA-Lib (nombre -> función) y sus periodos.
            Se calculan por individuo.
        n_jobs : se mantiene por compatibilidad; los cálculos están vectorizados.
        check_gaps : avisa si algún individuo tiene periodos sin datos (si ``fill_gaps`` es False).
        lags : qué lags generar. Por defecto, de 1 a ``max(periods)``. Para datos mensuales con
            estacionalidad, por ejemplo [1, 2, 3, 12].
        features : familias a generar (ver la tabla del módulo). Por defecto, las cinco básicas.
        horizon : desplaza todas las variables ``horizon`` periodos (ver notas del módulo).
        ewm_spans : spans de la media exponencial (familia ``ewm``). Por defecto, ``periods``.
        category_exclude_self : la métrica de la categoría excluye al propio individuo (solo para
            métricas de suma y media). Evita que, en categorías pequeñas, el individuo pese en su propia media.
        fill_gaps : completa internamente los periodos que faltan a cada individuo (entre su primer y su
            último periodo) para que los lags sean temporales. Esas filas no se devuelven.
        dtype : tipo de las variables generadas. 'float32' usa la mitad de memoria.
        keep_original : si es False, devuelve solo las claves y las variables generadas.
        """
        self.keys_id = list(keys_id)
        self.keys_time = list(keys_time)
        self.periods = sorted(set(periods))
        self.value_columns = list(value_columns)
        self.atemporal_category_columns = [list(c) for c in atemporal_category_columns]
        self.metrics = metrics
        self.metrics_talib = metrics_talib
        self.periods_talib = periods_talib
        self.n_jobs = n_jobs
        self.check_gaps = check_gaps
        self.lags = sorted(set(lags)) if lags else list(range(1, max(self.periods) + 1))
        self.features = list(features) if features else list(FAMILIAS_BASE)
        self.horizon = int(horizon)
        self.ewm_spans = sorted(set(ewm_spans)) if ewm_spans else list(self.periods)
        self.category_exclude_self = category_exclude_self
        self.fill_gaps = fill_gaps
        self.dtype = dtype
        self.keep_original = keep_original

        desconocidas = set(self.features) - set(FAMILIAS_BASE + FAMILIAS_EXTRA)
        if desconocidas:
            raise ValueError(f"Familias desconocidas: {sorted(desconocidas)}. "
                             f"Disponibles: {FAMILIAS_BASE + FAMILIAS_EXTRA}")
        if self.horizon < 0:
            raise ValueError("horizon no puede ser negativo")

        self.logger = logging.getLogger(__name__)
        self.logger.info("Starting ExpandByPeriods")
        time_start = time.perf_counter()
        self.data, self.expanded_features = self._run(data)
        self.logger.info(f"Featuring elapsed time: {timedelta(seconds=time.perf_counter() - time_start)}")

    # ------------------------------------------------------------------------------------------------
    def _config(self):
        return dict(keys_id=self.keys_id, keys_time=self.keys_time, periods=self.periods,
                    value_columns=self.value_columns, atemporal_category_columns=self.atemporal_category_columns,
                    metrics=self.metrics, metrics_talib=self.metrics_talib, periods_talib=self.periods_talib,
                    n_jobs=self.n_jobs, check_gaps=self.check_gaps, lags=self.lags, features=self.features,
                    horizon=self.horizon, ewm_spans=self.ewm_spans,
                    category_exclude_self=self.category_exclude_self, fill_gaps=self.fill_gaps,
                    dtype=self.dtype, keep_original=self.keep_original)

    def _run(self, data):
        df = data.copy()
        df[self.value_columns] = df[self.value_columns].apply(pd.to_numeric)
        df = df.sort_values(self.keys_id + self.keys_time).reset_index(drop=True)
        df['__fila_real__'] = True

        if self.fill_gaps:
            df = self._fill_gaps(df)
        elif self.check_gaps:
            self._check_gaps(df)

        codes = df.groupby(self.keys_id, sort=False).ngroup().to_numpy()
        necesita_aux = 'mixed' in self.features and bool(self.atemporal_category_columns)
        nuevas, aux = _familias(df, codes, self.value_columns, self, self.features, necesita_aux, incluir_historia=True)

        if self.metrics_talib and self.periods_talib:
            nuevas.update(_talib(df, codes, self.value_columns, self.periods_talib, self.metrics_talib))

        if 'category' in self.features or 'mixed' in self.features:
            for categorias in self.atemporal_category_columns:
                cat_cols, cat_aux = self._category_features(df, codes, categorias)
                if 'category' in self.features:
                    nuevas.update(cat_cols)
                if 'mixed' in self.features:
                    nuevas.update(_mixed(self, {**df_cols(df, self.value_columns), **aux, **cat_aux}, categorias))

        if self.horizon:
            nuevas = {k: _group_shift(np.asarray(v, dtype=float), codes, self.horizon) for k, v in nuevas.items()}

        features = pd.DataFrame(nuevas, index=df.index).astype(self.dtype)
        base = df if self.keep_original else df[self.keys_id + self.keys_time + ['__fila_real__']]
        resultado = pd.concat([base, features], axis=1)
        resultado = resultado[resultado['__fila_real__']].drop(columns='__fila_real__').reset_index(drop=True)
        return resultado, list(features.columns)

    def _check_gaps(self, df):
        """Avisa si algún individuo tiene huecos: periodos del calendario común que le faltan."""
        posicion = _posicion_temporal(df, self.keys_time)
        saltos = posicion.groupby([df[k] for k in self.keys_id]).diff()
        n_con_huecos = df.loc[saltos > 1, self.keys_id].drop_duplicates().shape[0]
        if n_con_huecos:
            warnings.warn(f"{n_con_huecos} individuos tienen periodos sin datos. Los lags cuentan filas, no "
                          f"tiempo: usa fill_gaps=True si quieres que el lag 1 sea siempre el periodo anterior.",
                          stacklevel=4)

    def _fill_gaps(self, df):
        """Añade filas vacías para los periodos que faltan a cada individuo entre su primero y su último."""
        calendario = df[self.keys_time].drop_duplicates().sort_values(self.keys_time).reset_index(drop=True)
        calendario['__pos__'] = np.arange(len(calendario))
        df = df.merge(calendario, on=self.keys_time, how='left')
        rangos = df.groupby(self.keys_id)['__pos__'].agg(['min', 'max']).reset_index()
        completo = rangos.loc[rangos.index.repeat(rangos['max'] - rangos['min'] + 1)].copy()
        completo['__pos__'] = completo['min'] + completo.groupby(self.keys_id).cumcount()
        completo = completo.drop(columns=['min', 'max']).merge(calendario, on='__pos__')
        df = completo.merge(df.drop(columns=self.keys_time), on=self.keys_id + ['__pos__'], how='left')
        df['__fila_real__'] = df['__fila_real__'].astype('boolean').fillna(False).astype(bool)
        # Las columnas de categoría se rellenan con el valor anterior del individuo
        categorias = sorted({c for grupo in self.atemporal_category_columns for c in grupo})
        if categorias:
            df[categorias] = df.groupby(self.keys_id)[categorias].ffill()
        return df.sort_values(self.keys_id + ['__pos__']).drop(columns='__pos__').reset_index(drop=True)

    def _category_features(self, df, codes, categorias):
        """Métrica de la categoría en cada periodo, con sus lags, ventanas y ratios."""
        nombre = '_'.join(categorias)
        cat_cols = {}
        metricas_loo = {m: f for m, f in self.metrics.items() if _nombre_rapido(f) in ('sum', 'mean')}

        if self.category_exclude_self:
            otras = set(self.metrics) - set(metricas_loo)
            if otras:
                warnings.warn(f"category_exclude_self solo se aplica a sumas y medias; {sorted(otras)} "
                              f"incluyen al propio individuo.", stacklevel=4)
            grupos = [df[c] for c in categorias + self.keys_time]
            for v in self.value_columns:
                suma = df[v].groupby(grupos).transform('sum').to_numpy()
                n = df[v].groupby(grupos).transform('count').to_numpy()
                propio = df[v].fillna(0).to_numpy()
                n_otros = n - df[v].notna().to_numpy()
                for m, f in self.metrics.items():
                    if m in metricas_loo:
                        suma_otros = suma - propio
                        valor = suma_otros if _nombre_rapido(f) == 'sum' else _div(suma_otros, n_otros)
                        cat_cols[f"{v}_{nombre}_{m}"] = np.where(n_otros > 0, valor, np.nan)
                    else:
                        cat_cols[f"{v}_{nombre}_{m}"] = df[v].groupby(grupos).transform(f).to_numpy()
            # La serie de la categoría depende del individuo: lags y ventanas por individuo
            tabla = pd.DataFrame(cat_cols, index=df.index)
            expandidas, aux = _familias(tabla, codes, list(tabla.columns), self, self._familias_categoria(),
                                        'mixed' in self.features, incluir_historia=False)
            cat_cols.update(expandidas)
            return cat_cols, {**cat_cols, **aux}

        # Métrica agregada por categoría y periodo, expandida por categoría y unida a cada fila
        aggs = {m: (_nombre_rapido(f) if _nombre_rapido(f) in ('sum', 'mean', 'max', 'min', 'median') else f)
                for m, f in self.metrics.items()}
        agregado = df[df['__fila_real__']].groupby(categorias + self.keys_time)[self.value_columns].agg(list(aggs.values()))
        agregado.columns = [f"{v}_{nombre}_{m}" for v in self.value_columns for m in self.metrics]
        agregado = agregado.reset_index().sort_values(categorias + self.keys_time).reset_index(drop=True)
        columnas = [c for c in agregado.columns if c not in categorias + self.keys_time]
        codes_cat = agregado.groupby(categorias, sort=False).ngroup().to_numpy()
        expandidas, aux = _familias(agregado, codes_cat, columnas, self, self._familias_categoria(),
                                    'mixed' in self.features, incluir_historia=False)
        salida = list(columnas) + list(expandidas)
        agregado = pd.concat([agregado, pd.DataFrame({**expandidas, **aux}, index=agregado.index)], axis=1)
        agregado = agregado.loc[:, ~agregado.columns.duplicated()]

        unido = df[categorias + self.keys_time].merge(agregado, on=categorias + self.keys_time,
                                                      how='left', validate='many_to_one')
        todas = {c: unido[c].to_numpy() for c in unido.columns if c not in categorias + self.keys_time}
        return {c: todas[c] for c in salida}, todas

    def _familias_categoria(self):
        # Para la serie de la categoría solo se generan lags, ventanas y ratios
        return [x for x in ('lags', 'windows', 'ratios') if x in self.features]

    # ------------------------------------------------------------------------------------------------
    def transform(self, new_data: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula las variables solo para ``new_data`` (por ejemplo, el último periodo, para predecir),
        usando ``history`` como pasado. Usa la misma configuración que esta instancia.

        Solo necesita los últimos ``max(periods, lags) + horizon`` periodos de cada individuo; con las
        familias ``ewm`` o ``history`` se usa todo el histórico, porque dependen de toda la serie.
        """
        if 'ewm' in self.features or 'history' in self.features:
            pasado = history
        else:
            necesarios = max(self.periods + self.lags) + self.horizon
            pasado = history.sort_values(self.keys_id + self.keys_time).groupby(self.keys_id).tail(necesarios)
        combinado = pd.concat([pasado.assign(__nuevo__=False), new_data.assign(__nuevo__=True)], ignore_index=True)
        config = {**self._config(), 'check_gaps': False, 'keep_original': True}
        resultado = ExpandByPeriods(data=combinado, **config).data
        resultado = resultado[resultado['__nuevo__']].drop(columns='__nuevo__').reset_index(drop=True)
        if not self.keep_original:
            resultado = resultado[self.keys_id + self.keys_time + self.expanded_features]
        return resultado


# ----------------------------------------------------------------------------------------------------
# Funciones auxiliares (vectorizadas con NumPy). ``codes`` identifica el grupo de cada fila; las filas de
# un mismo grupo son consecutivas y están ordenadas en el tiempo.

def df_cols(df, columnas):
    return {c: df[c].to_numpy(dtype=float) for c in columnas}


def _div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b != 0, a / np.where(b != 0, b, 1), np.nan)


def _inicio_grupo(codes):
    n = len(codes)
    nuevo = np.ones(n, dtype=bool)
    nuevo[1:] = codes[1:] != codes[:-1]
    return np.maximum.accumulate(np.where(nuevo, np.arange(n), 0))


def _group_shift(x, codes, k):
    """Desplaza ``x`` ``k`` filas dentro de cada grupo (NaN donde no hay fila anterior del mismo grupo)."""
    x = np.asarray(x, dtype=float)
    if k == 0:
        return x.copy()
    res = np.full(len(x), np.nan)
    if k < len(x):
        res[k:] = np.where(codes[k:] == codes[:-k], x[:-k], np.nan)
    return res


def _sumas_ventana(valores, inicio, p):
    """Suma de ``valores`` en la ventana [i - p + 1, i], sin salir del grupo."""
    acumulada = np.concatenate([[0.0], np.cumsum(valores)])
    i = np.arange(len(valores))
    desde = np.maximum(i - p + 1, inicio)
    return acumulada[i + 1] - acumulada[desde]


def _ventanas(y, codes, inicio, p):
    """Número de valores, suma, media, desviación típica y pendiente de cada ventana de ``p`` periodos."""
    validos = ~np.isnan(y)
    y0 = np.where(validos, y, 0.0)
    n = _sumas_ventana(validos.astype(float), inicio, p)
    suma = _sumas_ventana(y0, inicio, p)
    media = _div(suma, n)
    return n, np.where(n > 0, suma, np.nan), np.where(n > 0, media, np.nan)


def _std_y_pendiente(y, codes, inicio, p):
    validos = ~np.isnan(y)
    # Centrar por grupo mejora la precisión numérica (la desviación y la pendiente no cambian)
    media_grupo = pd.Series(np.where(validos, y, np.nan)).groupby(codes).transform('mean').to_numpy()
    yc = np.where(validos, y - media_grupo, 0.0)
    t = (np.arange(len(y)) - inicio).astype(float)
    t = t - pd.Series(t).groupby(codes).transform('mean').to_numpy()
    tv = np.where(validos, t, 0.0)
    w = validos.astype(float)
    n = _sumas_ventana(w, inicio, p)
    s_y, s_yy = _sumas_ventana(yc, inicio, p), _sumas_ventana(yc * yc, inicio, p)
    s_t, s_tt, s_ty = _sumas_ventana(tv, inicio, p), _sumas_ventana(tv * tv, inicio, p), _sumas_ventana(tv * yc, inicio, p)
    varianza = np.maximum(_div(s_yy - _div(s_y * s_y, n), n - 1), 0)
    std = np.where(n > 1, np.sqrt(varianza), np.nan)
    pendiente = _div(n * s_ty - s_t * s_y, n * s_tt - s_t * s_t)
    pendiente = np.where(n > 1, pendiente, np.nan)
    return std, pendiente


def _ventana_pandas(y, codes, p, metrica):
    """Métricas sin atajo con sumas acumuladas: ventanas de pandas (con numba si está disponible)."""
    agrupado = pd.Series(y).groupby(codes, sort=False)
    ventana = agrupado.rolling(p, min_periods=1)
    nombre = _nombre_rapido(metrica)
    if nombre in ('max', 'min', 'median'):
        res = getattr(ventana, nombre)()
    else:
        try:
            res = ventana.apply(metrica, raw=True, engine='numba')
        except Exception:
            res = ventana.apply(metrica, raw=True)
    return res.reset_index(level=0, drop=True).sort_index().to_numpy()


def _familias(df, codes, columnas, cfg, familias, necesita_aux, incluir_historia):
    """
    Familias de variables por grupo para ``columnas``. Devuelve dos dicts nombre -> array: las variables
    pedidas y las auxiliares (ventanas y ratios) que necesitan los ratios frente a la categoría.
    """
    f = familias
    inicio = _inicio_grupo(codes)
    salida, aux = {}, {}
    for v in columnas:
        y = df[v].to_numpy(dtype=float)
        lags = {k: _group_shift(y, codes, k) for k in cfg.lags}
        if 'lags' in f:
            salida.update({f"{v}_lag_{k}": lags[k] for k in cfg.lags})

        if 'changes' in f:
            for k in cfg.lags:
                salida[f"{v}_diff_{k}"] = y - lags[k]
                salida[f"{v}_pct_{k}"] = _div(y - lags[k], np.abs(lags[k]))

        ventanas = {}
        necesita_ventanas = necesita_aux or any(x in f for x in ('windows', 'ratios', 'volatility'))
        for p in cfg.periods:
            if not necesita_ventanas and 'slope' not in f:
                break
            n, suma, media = _ventanas(y, codes, inicio, p)
            for m, metrica in cfg.metrics.items():
                rapida = _nombre_rapido(metrica)
                if rapida == 'sum':
                    ventanas[(p, m)] = suma
                elif rapida == 'mean':
                    ventanas[(p, m)] = media
                elif necesita_ventanas:
                    ventanas[(p, m)] = _ventana_pandas(y, codes, p, metrica)
            if 'volatility' in f or 'slope' in f:
                std, pendiente = _std_y_pendiente(y, codes, inicio, p)
                if 'volatility' in f:
                    salida[f"{v}_lag_{p}_std"] = std
                    salida[f"{v}_zscore_{p}"] = _div(y - media, std)
                if 'slope' in f:
                    salida[f"{v}_slope_{p}"] = pendiente

        if 'windows' in f or necesita_aux:
            cols = {f"{v}_lag_{p}_{m}": ventanas[(p, m)] for p in cfg.periods for m in cfg.metrics}
            aux.update(cols)
            if 'windows' in f:
                salida.update(cols)
        if 'ratios' in f or necesita_aux:
            cols = {}
            for m in cfg.metrics:
                for i, p in enumerate(cfg.periods):
                    cols[f"{v}_over_{p}_{m}"] = _div(y, ventanas[(p, m)])
                    for pp in cfg.periods[i + 1:]:          # p frente a p siempre valdría 1
                        cols[f"{v}_lag_{p}_{m}_over_{pp}_{m}"] = _div(ventanas[(p, m)], ventanas[(pp, m)])
            aux.update(cols)
            if 'ratios' in f:
                salida.update(cols)

        if 'ewm' in f:
            serie = pd.Series(y).groupby(codes, sort=False)
            for s in cfg.ewm_spans:
                salida[f"{v}_ewm_{s}"] = serie.ewm(span=s).mean().reset_index(level=0, drop=True).sort_index().to_numpy()

        if 'history' in f and incluir_historia:
            posicion = np.arange(len(y)) - inicio
            ultimo = np.where(~np.isnan(y) & (y != 0), posicion, np.nan)
            ultimo = pd.Series(ultimo).groupby(codes).ffill().to_numpy()
            salida[f"{v}_periods_since_nonzero"] = posicion - ultimo

    if 'history' in f and incluir_historia:
        salida['n_periods'] = (np.arange(len(codes)) - inicio + 1).astype(float)
    return salida, aux


def _mixed(cfg, columnas, categorias):
    """Ratios del individuo frente a su categoría (solo los que tienen sus dos columnas disponibles)."""
    cat = '_'.join(categorias)
    pares = {}
    for v in cfg.value_columns:
        for m in cfg.metrics:
            pares[f"{v}_over_{cat}_{m}"] = (v, f"{v}_{cat}_{m}")
            for i, p in enumerate(cfg.periods):
                for pp in cfg.periods[i:]:
                    pares[f"{v}_lag_{p}_{m}_over_{cat}_{pp}_{m}"] = (f"{v}_lag_{p}_{m}", f"{v}_{cat}_{m}_lag_{pp}_{m}")
                pares[f"{v}_over_{p}_{m}_over_{cat}_{m}_over_{p}_{m}"] = (f"{v}_over_{p}_{m}", f"{v}_{cat}_{m}_over_{p}_{m}")
                for pp in cfg.periods[i + 1:]:
                    pares[f"{v}_lag_{p}_{m}_over_{pp}_{m}_over_{cat}"] = (
                        f"{v}_lag_{p}_{m}_over_{pp}_{m}", f"{v}_{cat}_{m}_lag_{p}_{m}_over_{pp}_{m}")
    return {k: _div(columnas[a], columnas[b]) for k, (a, b) in pares.items() if a in columnas and b in columnas}


def _posicion_temporal(df, keys_time):
    tiempo = df[keys_time].apply(tuple, axis=1) if len(keys_time) > 1 else df[keys_time[0]]
    return tiempo.map({t: i for i, t in enumerate(sorted(tiempo.unique()))})


def _talib(df, codes, value_columns, periods_talib, metrics_talib):
    """Métricas de TA-Lib calculadas por individuo (sin mezclar series de individuos distintos)."""
    salida = {}
    limites = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    for v in value_columns:
        y = df[v].to_numpy(dtype=float)
        for periodo in periods_talib:
            for nombre, funcion in metrics_talib.items():
                bandas = nombre.upper() == 'BBANDS'
                claves = ([f"{v}_period_{periodo}_bbands_{b}" for b in ('upper', 'middle', 'lower')]
                          if bandas else [f"{v}_period_{periodo}_{nombre}"])
                for c in claves:
                    salida[c] = np.full(len(y), np.nan)
                for a, b in zip(limites[:-1], limites[1:]):
                    resultado = funcion(y[a:b], timeperiod=periodo)
                    for c, r in zip(claves, resultado if bandas else [resultado]):
                        salida[c][a:b] = np.asarray(r, dtype=float)
    return salida
