"""
Tests de ExpandByPeriods. Ejecutar desde la raíz del repositorio con:

    pytest apuntes/src/tests
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expand_by_periods import ExpandByPeriods  # noqa: E402

ARGS = dict(keys_id=['id'], keys_time=['date'], periods=[3, 6], value_columns=['X2', 'X3'],
            atemporal_category_columns=[['X1']], metrics={'sum': np.sum, 'avg': np.mean})


def datos(n_ids=6, n_meses=36, seed=0):
    rng = np.random.default_rng(seed)
    ids = pd.DataFrame({'id': [f'{i:03d}' for i in range(n_ids)], 'X1': rng.choice(list('AB'), n_ids)})
    fechas = pd.DataFrame({'date': pd.date_range('2015-01-31', periods=n_meses, freq='ME')})
    d = fechas.merge(ids, how='cross')
    d[['X2', 'X3']] = rng.normal(100, 10, size=(len(d), 2))
    return d.sample(frac=1, random_state=0).reset_index(drop=True)      # desordenado a propósito


def referencia(d, col='X3'):
    """Cálculo directo con pandas, para comparar."""
    r = d.sort_values(['id', 'date']).copy()
    g = r.groupby('id')[col]
    for p in (3, 6):
        r[f'sum{p}'] = g.transform(lambda s: s.rolling(p, min_periods=1).sum())
        r[f'avg{p}'] = g.transform(lambda s: s.rolling(p, min_periods=1).mean())
        r[f'std{p}'] = g.transform(lambda s: s.rolling(p, min_periods=1).std())
    for k in (1, 2, 12):
        r[f'lag{k}'] = g.shift(k)
    return r


def unir(resultado, ref):
    return resultado.merge(ref, on=['id', 'date'], suffixes=('', '_ref'))


# ----------------------------------------------------------------------------------------------------
def test_lags_y_ventanas_coinciden_con_pandas():
    d = datos()
    m = unir(ExpandByPeriods(data=d, **ARGS).data, referencia(d))
    assert np.allclose(m['X3_lag_1'], m['lag1'], equal_nan=True)
    assert np.allclose(m['X3_lag_2'], m['lag2'], equal_nan=True)
    for p in (3, 6):
        assert np.allclose(m[f'X3_lag_{p}_sum'], m[f'sum{p}'])
        assert np.allclose(m[f'X3_lag_{p}_avg'], m[f'avg{p}'])


def test_no_modifica_la_entrada_y_respeta_las_filas():
    d = datos()
    copia = d.copy()
    r = ExpandByPeriods(data=d, **ARGS).data
    assert d.equals(copia)
    assert len(r) == len(d)


def test_indice_repetido():
    d = datos()
    d.index = [0] * len(d)
    assert len(ExpandByPeriods(data=d, **ARGS).data) == len(d)


def test_sin_columnas_constantes():
    r = ExpandByPeriods(data=datos(), **ARGS)
    constantes = [c for c in r.expanded_features if r.data[c].nunique(dropna=True) <= 1]
    assert constantes == []


def test_media_de_la_categoria():
    r = ExpandByPeriods(data=datos(), **ARGS).data
    esperado = r.groupby(['date', 'X1'])['X3'].transform('mean')
    assert np.allclose(r['X3_X1_avg'], esperado)


def test_categoria_sin_el_propio_individuo():
    d = datos()
    r = ExpandByPeriods(data=d, category_exclude_self=True, **ARGS).data
    g = r.groupby(['date', 'X1'])['X3']
    esperado = (g.transform('sum') - r['X3']) / (g.transform('count') - 1)
    assert np.allclose(r['X3_X1_avg'], esperado, equal_nan=True)


def test_familias_extra_coinciden_con_pandas():
    d = datos()
    r = ExpandByPeriods(data=d, lags=[1, 12], features=['lags', 'windows', 'changes', 'volatility', 'ewm', 'slope', 'history'],
                        ewm_spans=[3], **ARGS).data
    m = unir(r, referencia(d))
    assert np.allclose(m['X3_lag_12'], m['lag12'], equal_nan=True)
    assert np.allclose(m['X3_diff_12'], m['X3'] - m['lag12'], equal_nan=True)
    assert np.allclose(m['X3_pct_1'], m['X3'] / m['lag1'] - 1, equal_nan=True)
    assert np.allclose(m['X3_lag_3_std'], m['std3'], equal_nan=True)
    assert np.allclose(m['X3_zscore_6'], (m['X3'] - m['avg6']) / m['std6'], equal_nan=True)
    ewm = d.sort_values(['id', 'date']).groupby('id')['X3'].transform(lambda s: s.ewm(span=3).mean())
    assert np.allclose(m.sort_values(['id', 'date'])['X3_ewm_3'].to_numpy(), ewm.to_numpy())
    # Pendiente: regresión lineal sobre los últimos 3 valores
    s = m.sort_values(['id', 'date'])
    fila = s[s['id'] == '000'].iloc[10]
    ult = s[(s['id'] == '000') & (s['date'] <= fila['date'])]['X3'].to_numpy()[-3:]
    assert np.isclose(fila['X3_slope_3'], np.polyfit(np.arange(3), ult, 1)[0])
    assert s.groupby('id')['n_periods'].max().eq(36).all()


def test_horizon_desplaza_todas_las_variables():
    d = datos()
    base = ExpandByPeriods(data=d, **ARGS)
    h1 = ExpandByPeriods(data=d, horizon=1, **ARGS)
    b = base.data.sort_values(['id', 'date']).reset_index(drop=True)
    h = h1.data.sort_values(['id', 'date']).reset_index(drop=True)
    esperado = b.groupby('id')[base.expanded_features].shift(1)
    assert np.allclose(h[base.expanded_features], esperado, equal_nan=True)


def test_huecos_aviso_y_relleno():
    d = datos().sort_values(['id', 'date']).reset_index(drop=True)
    d = d[~((d['id'] == '000') & (d['date'] == '2015-03-31'))]
    with pytest.warns(UserWarning, match='periodos sin datos'):
        ExpandByPeriods(data=d, **ARGS)
    r = ExpandByPeriods(data=d, fill_gaps=True, **ARGS).data
    assert len(r) == len(d)
    abril = r[(r['id'] == '000') & (r['date'] == '2015-04-30')].iloc[0]
    assert np.isnan(abril['X3_lag_1'])                       # marzo no existe: el lag 1 queda vacío
    febrero = d[(d['id'] == '000') & (d['date'] == '2015-02-28')]['X3'].iloc[0]
    assert np.isclose(abril['X3_lag_2'], febrero)


def test_ceros_no_dan_infinitos():
    d = datos()
    d.loc[d.index[:40], 'X3'] = 0
    r = ExpandByPeriods(data=d, features=['lags', 'windows', 'ratios', 'category', 'mixed', 'changes', 'volatility'], **ARGS)
    assert not np.isinf(r.data[r.expanded_features].to_numpy()).any()


def test_familias_desactivadas():
    r = ExpandByPeriods(data=datos(), features=['lags', 'mixed'], **ARGS)
    assert not any(c.endswith('_avg') and '_over_' not in c and 'X1' not in c for c in r.expanded_features)
    assert 'X3_lag_3_avg_over_X1_3_avg' in r.expanded_features


def test_float32_y_solo_variables():
    r = ExpandByPeriods(data=datos(), dtype='float32', keep_original=False, **ARGS).data
    assert set(r.columns) - {'id', 'date'} == set(r.select_dtypes('float32').columns)


def test_metrica_propia():
    d = datos()
    r = ExpandByPeriods(data=d, keys_id=['id'], keys_time=['date'], periods=[3], value_columns=['X3'],
                        atemporal_category_columns=[], metrics={'rango': lambda x: x.max() - x.min()}).data
    s = d.sort_values(['id', 'date'])
    esperado = s.groupby('id')['X3'].transform(lambda x: x.rolling(3, min_periods=1).apply(lambda w: w.max() - w.min()))
    assert np.allclose(r.sort_values(['id', 'date'])['X3_lag_3_rango'].to_numpy(), esperado.to_numpy())


def test_transform_coincide_con_el_calculo_completo():
    d = datos()
    ultimo = d['date'].max()
    historia, nuevos = d[d['date'] < ultimo], d[d['date'] == ultimo]
    completo = ExpandByPeriods(data=d, lags=[1, 12], **ARGS)
    parcial = completo.transform(nuevos, historia)
    esperado = completo.data[completo.data['date'] == ultimo]
    m = parcial.merge(esperado, on=['id', 'date'], suffixes=('', '_full'))
    for c in completo.expanded_features:
        assert np.allclose(m[c], m[f'{c}_full'], equal_nan=True), c


def test_talib_por_individuo():
    sma = {'SMA': lambda s, timeperiod: pd.Series(s).rolling(timeperiod).mean().to_numpy()}
    r = ExpandByPeriods(data=datos(), metrics_talib=sma, periods_talib=[3], **ARGS).data
    primeros = r.sort_values(['id', 'date']).groupby('id').head(2)
    assert primeros['X3_period_3_SMA'].isna().all()


def test_familia_desconocida():
    with pytest.raises(ValueError):
        ExpandByPeriods(data=datos(), features=['lags', 'inventada'], **ARGS)
