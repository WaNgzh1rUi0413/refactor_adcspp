import math
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import pandas as pd
from itertools import product

# TensorFlow remains optional for CPU deployments.
_TF_IMPORT_ERROR = None
try:
    import tensorflow as tf
except (ImportError, OSError) as tensorflow_import_error:
    tf = None
    _TF_IMPORT_ERROR = tensorflow_import_error


FORECAST_HORIZON = 63
# float(int64.max) rounds UP to 2**63, which cannot be cast to int64.
SAFE_INT64_FLOAT_MAX = float(np.nextafter(np.float64(2 ** 63), np.float64(0.0)))
_LOG_COUNT_MAX = float(np.log1p(SAFE_INT64_FLOAT_MAX))
_FLOAT_MAX = float(np.finfo(np.float64).max)
DEFAULT_PARAMS = {'cp_lookback': 14, 'ridge': 1.0, 'recency': 0.99, 'phi': 0.9}
TREND_GUARD_MAX_WEEKLY_GROWTH = 1.5
TREND_GUARD_PHI = 0.95
TREND_GUARD_DIAGNOSTICS = (
    'trend_guard_days', 'trend_raw_max', 'trend_guarded_max', 'trend_limit_max',
)


def _as_bool(value, name='auto_tune'):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {'true', '1', 'yes', 'on'}:
            return True
        if normalized in {'false', '0', 'no', 'off'}:
            return False
    raise ValueError(f'{name} must be a boolean or a recognized boolean string')


def _validated_dates(dates, expected_len=None):
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(dates, errors='raise'))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('dates must be valid calendar dates') from exc
    if expected_len is not None and len(dates) != expected_len:
        raise ValueError(f'Exactly {expected_len} dates are required; received {len(dates)}')
    if len(dates) == 0 or dates.hasnans:
        raise ValueError('dates must be nonempty and must not contain NaT')
    dates = dates.normalize()
    order = np.argsort(dates.asi8, kind='stable')
    dates = dates[order]
    expected = pd.date_range(dates[0], periods=len(dates), freq='D')
    if not dates.equals(expected):
        raise ValueError('dates must contain consecutive calendar days without duplicates')
    return dates, order


def _validated_history(values, dates, expected_len=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError('values must be a one-dimensional array')
    dates, order = _validated_dates(dates, expected_len)
    if len(values) != len(dates):
        raise ValueError(f'values and dates lengths differ: {len(values)} != {len(dates)}')
    if np.any(~np.isfinite(values)):
        raise ValueError('values contains NaN or Inf')
    if np.any(values < 0):
        raise ValueError('values must be non-negative')
    return values[order], dates


def _validate_cp_lookback(cp):
    if cp is None:
        return None
    is_integer = isinstance(cp, (int, np.integer)) and not isinstance(cp, (bool, np.bool_))
    if not is_integer or cp < 1:
        raise ValueError('cp_lookback must be None or a positive integer')
    return int(cp)


def _convert_float_param(name, value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite number')
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(converted):
        raise ValueError(f'{name} must be a finite number')
    return converted


def _validate_param_ranges(result):
    if result.get('ridge', -1) < 0:
        raise ValueError('ridge must be non-negative')
    if not 0 < result.get('recency', -2) <= 1:
        raise ValueError('recency must be in (0, 1]')
    if not 0 <= result.get('phi', -1) <= 1:
        raise ValueError('phi must be in [0, 1]')


def _validate_params(params_override):
    if not isinstance(params_override, dict):
        raise ValueError('params_override must be a dictionary')
    required = set(DEFAULT_PARAMS)
    missing = required - set(params_override)
    extra = set(params_override) - required
    if missing or extra:
        raise ValueError(f'Invalid params_override keys: missing={sorted(missing)}, extra={sorted(extra)}')
    result = {'cp_lookback': _validate_cp_lookback(params_override['cp_lookback'])}
    for name in ('ridge', 'recency', 'phi'):
        result[name] = _convert_float_param(name, params_override[name])
    _validate_param_ranges(result)
    return result


def _finite_count(values):
    """Clip finite intermediate counts; never silently repair NaN/Inf."""
    array = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(array)):
        raise FloatingPointError('Non-finite intermediate forecast')
    return np.clip(array, 0.0, SAFE_INT64_FLOAT_MAX)


def _safe_expm1(log_values):
    array = np.asarray(log_values, dtype=np.float64)
    if np.any(~np.isfinite(array)):
        raise FloatingPointError('Non-finite log forecast')
    # expm1(log(cap)) can be a few ulps above cap: clip after expm1 too.
    return _finite_count(np.expm1(np.clip(array, 0.0, _LOG_COUNT_MAX)))


def _safe_count_product(count, multiplier):
    count = np.asarray(count, dtype=np.float64)
    multiplier = np.asarray(multiplier, dtype=np.float64)
    if np.any(~np.isfinite(count)) or np.any(~np.isfinite(multiplier)):
        raise FloatingPointError('Non-finite forecast product input')
    if np.any(count < 0) or np.any(multiplier < 0):
        raise ValueError('Forecast product inputs must be non-negative')
    # Ordinary counts need one multiplication and an in-place cap. Reserve
    # the large threshold/mask buffers for products near float64 overflow.
    maximum_count = float(np.max(count, initial=0.0))
    maximum_multiplier = float(np.max(multiplier, initial=0.0))
    if (maximum_multiplier <= 1.0 or
            maximum_count <= (_FLOAT_MAX / 2.0) / maximum_multiplier):
        with np.errstate(under='ignore'):
            out = np.asarray(np.multiply(count, multiplier), dtype=np.float64)
        return np.clip(out, 0.0, SAFE_INT64_FLOAT_MAX, out=out)
    count, multiplier = np.broadcast_arrays(count, multiplier)
    # Evaluate multiplication only where it cannot overflow or exceed the cap.
    out = np.full(count.shape, SAFE_INT64_FLOAT_MAX, dtype=np.float64)
    threshold = np.full(count.shape, _FLOAT_MAX, dtype=np.float64)
    np.divide(SAFE_INT64_FLOAT_MAX, multiplier, out=threshold,
              where=multiplier > SAFE_INT64_FLOAT_MAX / _FLOAT_MAX)
    safe = count <= threshold
    with np.errstate(under='ignore'):
        np.multiply(count, multiplier, out=out, where=safe)
    out = np.where(multiplier == 0.0, 0.0, out)
    return _finite_count(out)


def _guard_trend_predictions(values_matrix, predictions):
    values = np.asarray(values_matrix, dtype=np.float64)
    raw = predictions_value_check(predictions, values)
    history_max = np.max(values, axis=1)
    week_ahead = (np.arange(raw.shape[1]) // 7 + 1).astype(np.float64)
    multiplier = np.exp(
        np.log(TREND_GUARD_MAX_WEEKLY_GROWTH)
        * _damped_sum(week_ahead, TREND_GUARD_PHI)
    )
    limit = _safe_count_product(history_max[:, None], multiplier[None, :])
    corrected = np.minimum(raw, limit)
    diagnostics = {
        'trend_guard_days': np.count_nonzero(raw > limit, axis=1),
        'trend_raw_max': np.max(raw, axis=1),
        'trend_guarded_max': np.max(corrected, axis=1),
        'trend_limit_max': np.max(limit, axis=1),
    }
    return corrected, diagnostics


def predictions_value_check(predictions, values):
    raw = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 2 or raw.ndim != 2 or len(values) != len(raw):
        raise ValueError('Trend guard requires matching rank-2 history and forecasts')
    if values.shape[1] == 0 or raw.shape[1] == 0:
        raise ValueError('Trend guard requires nonempty day dimensions')
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError('Trend guard history must be finite and non-negative')
    if np.any(~np.isfinite(raw)) or np.any(raw < 0):
        raise FloatingPointError('Invalid trend prediction before forecast envelope')
    return raw


def _safe_mean(values):
    values = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(values))
    if maximum == 0:
        return 0.0
    # Preserve original rounding on normal traffic counts.
    if maximum <= _FLOAT_MAX / max(len(values), 1):
        return float(np.mean(values))
    return float(np.mean(values / maximum) * maximum)


def _safe_median(values):
    values = np.asarray(values, dtype=np.float64)
    maximum = float(np.max(np.abs(values)))
    if maximum <= _FLOAT_MAX / 2.0:
        return float(np.median(values))
    return float(np.median(values / maximum) * maximum)


def _weekly_means(values):
    return np.asarray([_safe_mean(values[i:i + 7]) for i in range(0, 35, 7)], dtype=np.float64)


def _is_invalid_ratio(num: float, den: float) -> bool:
    """校验分子分母是否不合法（必须有限、分子>=0、分母>0）"""
    if not (math.isfinite(num) and math.isfinite(den)):
        return True
    return num < 0 or den <= 0


def _safe_ratio(numerator, denominator):
    numerator, denominator = float(numerator), float(denominator)
    # 主流程：语义一目了然
    if _is_invalid_ratio(numerator, denominator):
        raise ValueError('Ratio inputs must be finite and non-negative with a positive denominator')
    if denominator < 1.0 and numerator > _FLOAT_MAX * denominator:
        return _FLOAT_MAX
    return numerator / denominator


def _safe_quantile(values, q):
    maximum = float(np.max(values))
    if maximum <= _FLOAT_MAX / 2.0:
        return float(np.quantile(values, q))
    return float(np.quantile(values / maximum, q) * maximum)


def _damped_sum(h, phi):
    if abs(phi - 1.0) < 1e-10:
        return np.asarray(h, dtype=np.float64)
    return phi * (1.0 - np.power(phi, h)) / (1.0 - phi)


def _validate_diagnostics(info):
    for name, value in info.items():
        if isinstance(value, dict):
            _validate_diagnostics(value)
        elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
            raise FloatingPointError(f'Non-finite diagnostic: {name}')


def build_features(dates, n_scale, cp_idx=None):
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    t = np.arange(n, dtype=float)
    x = t / max(float(n_scale), 1.0)
    features = [np.ones(n), x]
    if cp_idx is not None:
        cp_x = cp_idx / max(float(n_scale), 1.0)
        features.append(np.maximum(0.0, x - cp_x))
    weekday = dates.dayofweek.values
    for d in range(6):
        features.append((weekday == d).astype(float))
    return np.column_stack(features)


def robust_ridge(x_metrix, y, ridge=1.0, recency=0.99, max_iter=10):
    n, p = x_metrix.shape
    age = n - 1 - np.arange(n)
    base_weight = recency ** age
    penalty = np.eye(p) * ridge
    penalty[0, 0] = 0.0
    weights = base_weight.copy()
    beta = np.zeros(p)
    for _ in range(max_iter):
        w_metrix = weights[:, None]
        a_metrix = x_metrix.T @ (w_metrix * x_metrix) + penalty
        b = x_metrix.T @ (weights * y)
        try:
            beta_new = np.linalg.solve(a_metrix, b)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.pinv(a_metrix) @ b
        if np.any(~np.isfinite(beta_new)):
            raise FloatingPointError('Non-finite robust ridge coefficients')
        residual = y - x_metrix @ beta_new
        median_residual = np.median(residual)
        mad = np.median(np.abs(residual - median_residual))
        scale = 1.4826 * mad + 1e-08
        threshold = 1.345 * scale
        abs_residual = np.abs(residual)
        huber_weight = np.ones(n)
        mask = abs_residual > threshold
        huber_weight[mask] = threshold / abs_residual[mask]
        weights = base_weight * huber_weight
        if np.max(np.abs(beta_new - beta)) < 1e-08:
            beta = beta_new
            break
        beta = beta_new
    return beta


def fit_model(values, dates, cp_lookback=14, ridge=1.0, recency=0.99):
    values, dates = _validated_history(values, dates)
    return _fit_model_validated(values, dates, cp_lookback, ridge, recency)


def _fit_model_validated(values, dates, cp_lookback=14, ridge=1.0, recency=0.99):
    """Internal fit: the public caller has validated and ordered the history."""
    n = len(values)
    z = np.log1p(values)
    scale = max(n - 1, 1)
    if cp_lookback is None:
        cp_idx = None
    else:
        cp_idx = n - cp_lookback
        if cp_idx < 7 or cp_idx > n - 7:
            cp_idx = None
    x_metrix = build_features(dates, scale, cp_idx)
    beta = robust_ridge(x_metrix, z, ridge=ridge, recency=recency)
    fitted = x_metrix @ beta
    residual = z - fitted
    recent_window = min(7, n)
    recent_offset = np.median(residual[-recent_window:])
    return {'beta': beta, 'scale': scale, 'cp_idx': cp_idx, 'recent_offset': recent_offset}


def _forecast_model_values(model, train_dates, horizon=63, phi=0.9):
    train_dates, _ = _validated_dates(train_dates)
    return _forecast_model_values_validated(model, train_dates, horizon, phi)


def _forecast_model_values_validated(
        model, train_dates, horizon=63, phi=0.9, weekday=None, damp_sum=None,
):
    """Internal forecast with optional shared calendar arrays for CV folds."""
    beta = model['beta']
    scale = model['scale']
    cp_idx = model['cp_idx']
    recent_offset = model['recent_offset']
    n = len(train_dates)
    last_t = n - 1
    intercept = beta[0]
    global_trend = beta[1]
    idx = 2
    if cp_idx is not None:
        change_trend = beta[idx]
        idx += 1
    else:
        change_trend = 0.0
    weekday_beta = beta[idx:]
    x_last = last_t / scale
    level = intercept + global_trend * x_last
    if cp_idx is not None:
        cp_x = cp_idx / scale
        level += change_trend * max(0.0, x_last - cp_x)
    slope = global_trend / scale
    if cp_idx is not None:
        slope += change_trend / scale
    level += recent_offset
    if damp_sum is None:
        damp_sum = _damped_sum(np.arange(1, horizon + 1, dtype=float), phi)
    if weekday is None:
        future_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
        weekday = future_dates.dayofweek.to_numpy()
    seasonal = np.zeros(horizon, dtype=float)
    weekday_mask = weekday <= 5
    seasonal[weekday_mask] = weekday_beta[weekday[weekday_mask]]
    z_hat = level + slope * damp_sum + seasonal
    return _safe_expm1(z_hat)


def forecast_model(model, train_dates, horizon=63, phi=0.9):
    train_dates, _ = _validated_dates(train_dates)
    future_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    predictions = _forecast_model_values_validated(
        model, train_dates, horizon=horizon, phi=phi,
        weekday=future_dates.dayofweek.to_numpy(),
    )
    return pd.DataFrame({'date': future_dates, 'pred': predictions})


def _cv_calendar_inputs_np(dates):
    """Construct six design matrices and two calendars once per search."""
    result = []
    for train_n, horizon in ((21, 14), (28, 7)):
        train_dates = dates[:train_n]
        scale = max(train_n - 1, 1)
        future_dates = pd.date_range(
            train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D',
        )
        weekday = future_dates.dayofweek.to_numpy()
        seasonal_matrix = np.column_stack([
            (weekday == day).astype(np.float64) for day in range(6)
        ])
        h = np.arange(1, horizon + 1, dtype=np.float64)
        damp = {phi: _damped_sum(h, phi) for phi in (0.8, 0.9, 0.95, 0.98)}
        features = {}
        for cp in (None, 7, 14):
            cp_idx = None if cp is None else train_n - cp
            if cp_idx is not None and (cp_idx < 7 or cp_idx > train_n - 7):
                cp_idx = None
            features[cp] = (cp_idx, build_features(train_dates, scale, cp_idx))
        result.append((train_n, horizon, scale, weekday, seasonal_matrix, damp, features))
    return result


def _cv_scalar_trend_components_np(beta, recent_offset, cp_idx, train_n, scale, weekday):
    """Exactly the scalar forecast arithmetic through its phi-independent part."""
    global_trend = beta[1]
    idx = 2
    if cp_idx is not None:
        change_trend = beta[idx]
        idx += 1
    else:
        change_trend = 0.0
    x_last = (train_n - 1) / scale
    level = beta[0] + global_trend * x_last
    if cp_idx is not None:
        level += change_trend * max(0.0, x_last - cp_idx / scale)
    slope = global_trend / scale
    if cp_idx is not None:
        slope += change_trend / scale
    level += recent_offset
    seasonal = np.zeros(len(weekday), dtype=float)
    weekday_mask = weekday <= 5
    weekday_beta = beta[idx:]
    seasonal[weekday_mask] = weekday_beta[weekday[weekday_mask]]
    return level, slope, seasonal


def _cv_batch_trend_components_np(beta, recent_offset, cp_idx, train_n, scale, seasonal_matrix):
    """Exactly the batched forecast arithmetic through its phi-independent part."""
    idx = 2
    change_trend = np.zeros(len(beta))
    if cp_idx is not None:
        change_trend = beta[:, idx]
        idx += 1
    x_last = float(train_n - 1) / scale
    level = beta[:, 0] + beta[:, 1] * x_last
    if cp_idx is not None:
        level += change_trend * max(0.0, x_last - float(cp_idx) / scale)
    slope = beta[:, 1] / scale + change_trend / scale
    level += recent_offset
    seasonal = beta[:, idx:] @ seasonal_matrix.T
    return level, slope, seasonal


def _choose_fold_cache(fold_inputs, cp, ridge, recency):
    fold_cache = []
    for train_n, scale, z, true_log_y, weekday, damp, features in fold_inputs:
        cp_idx, x_metrix = features[cp]
        beta = robust_ridge(x_metrix, z, ridge=ridge, recency=recency)
        residual = z - x_metrix @ beta
        recent_offset = np.median(residual[-min(7, train_n):])
        level, slope, seasonal = _cv_scalar_trend_components_np(
            beta, recent_offset, cp_idx, train_n, scale, weekday,
        )
        fold_cache.append((level, slope, seasonal, true_log_y, damp))
    return fold_cache


def _choose_phi_score(fold_cache, phi):
    scores = []
    for level, slope, seasonal, true_log_y, damp in fold_cache:
        pred = _safe_expm1(level + slope * damp[phi] + seasonal)
        scores.append(np.mean(np.abs(np.log1p(pred) - true_log_y)))
    return np.mean(scores)


def choose_params(values, dates):
    values, dates = _validated_history(values, dates, 35)
    fold_inputs = []
    for train_n, horizon, scale, weekday, _, damp, features in _cv_calendar_inputs_np(dates):
        fold_inputs.append((
            train_n, scale, np.log1p(values[:train_n]),
            np.log1p(values[train_n:train_n + horizon]), weekday, damp, features,
        ))
    best_score = float('inf')
    best_params = None
    for cp in (None, 7, 14):
        for ridge in (0.1, 1.0, 10.0):
            for recency in (0.97, 0.99, 1.0):
                fold_cache = _choose_fold_cache(fold_inputs, cp, ridge, recency)
                for phi in (0.8, 0.9, 0.95, 0.98):
                    score = _choose_phi_score(fold_cache, phi)
                    if score < best_score:
                        best_score = score
                        best_params = {'cp_lookback': cp, 'ridge': ridge, 'recency': recency, 'phi': phi}
    if best_params is None or not math.isfinite(best_score):
        raise FloatingPointError('No finite cross-validation score')
    return best_params, float(best_score)


def forecast_35_to_63(values, dates, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    if params_override is not None:
        params, cv_score = _validate_params(params_override), None
    elif _as_bool(auto_tune):
        params, cv_score = choose_params(values, dates)
    else:
        params, cv_score = dict(DEFAULT_PARAMS), None
    model = fit_model(values, dates,
                      cp_lookback=params['cp_lookback'], ridge=params['ridge'],
                      recency=params['recency'])
    forecast = forecast_model(model, dates, horizon=FORECAST_HORIZON, phi=params['phi'])
    return forecast, params, cv_score


def forecast_level_anchor(values, dates, horizon=63, season_shrink=20.0):
    values, dates = _validated_history(values, dates)
    last7_mean = _safe_mean(values[-7:])
    last14_mean = _safe_mean(values[-14:])
    level_anchor = 0.5 * last7_mean + 0.5 * last14_mean
    overall_mean = _safe_mean(values)
    weekday_factor = {}
    weekdays = dates.dayofweek.to_numpy()
    for weekday in np.unique(weekdays):
        day_values = values[weekdays == weekday]
        raw_factor = 1.0 if overall_mean <= 0 else _safe_mean(day_values) / overall_mean
        count = float(len(day_values))
        shrink = count / (count + season_shrink)
        weekday_factor[weekday] = 1.0 + shrink * (raw_factor - 1.0)
    future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    factors = np.asarray([weekday_factor.get(date.dayofweek, 1.0) for date in future_dates])
    predictions = _safe_count_product(level_anchor, factors)
    return pd.DataFrame({'date': future_dates, 'pred_level': predictions}), level_anchor


def calculate_regime_weight(values):
    values = np.asarray(values, dtype=float)
    if len(values) != 35:
        raise ValueError('Regime detection requires exactly 35 days')
    weekly_means = _weekly_means(values)
    weekly_changes = np.diff(np.log1p(weekly_means))
    last_change = float(weekly_changes[-1])
    previous_changes = weekly_changes[:-1]
    last_sign = np.sign(last_change)
    if abs(last_change) < 1e-12:
        direction_consistency = 0.0
    else:
        direction_consistency = float(np.mean(np.sign(previous_changes) == last_sign))
    typical_change = float(np.median(np.abs(previous_changes)))
    shock_ratio = abs(last_change) / (typical_change + 1e-08)
    previous_median_change = float(np.median(previous_changes))
    previous_sign = np.sign(previous_median_change)
    same_direction = bool(last_sign != 0 and previous_sign != 0 and last_sign == previous_sign)
    if direction_consistency >= 0.999999:
        trend_weight, regime_reason = 1.0, 'persistent_same_direction'
    elif same_direction and direction_consistency >= 2.0 / 3.0:
        softened_shock_penalty = 1.0 / np.sqrt(max(1.0, shock_ratio))
        trend_weight = max(0.7, direction_consistency * softened_shock_penalty)
        regime_reason = 'mostly_same_direction'
    else:
        shock_penalty = 1.0 / max(1.0, shock_ratio)
        trend_weight = direction_consistency * shock_penalty
        regime_reason = 'unstable_or_reversal'
    trend_weight = float(np.clip(trend_weight, 0.1, 1.0))
    # 1. 基础诊断指标
    diagnostics = {
        'last_week_change': last_change,
        'direction_consistency': direction_consistency,
        'shock_ratio': shock_ratio,
        'same_direction': same_direction,
        'regime_reason': regime_reason,
        'trend_weight': trend_weight
    }
    # 2. 追加周均值（简单直观，不滥用推导式解包）
    for i, v in enumerate(weekly_means):
        diagnostics[f'week{i + 1}_mean'] = float(v)
    return trend_weight, diagnostics


def _directional_forecast(values, dates, horizon, phi, growing):
    values, dates = _validated_history(values, dates, 35)
    weekly_means = _weekly_means(values)
    weekly_changes = np.diff(np.log1p(weekly_means))
    recent_change = float(0.2 * weekly_changes[-3]
                          + 0.3 * weekly_changes[-2]
                          + 0.5 * weekly_changes[-1])
    recent_change = (
        float(np.clip(recent_change, 0.0, np.log(1.5)))) \
        if growing else float(
        np.clip(recent_change, np.log(1.0 / 1.5), 0.0))
    last7 = values[-7:].copy()
    last7_mean = _safe_mean(last7)
    daily_template = 0.8 * last7 + 0.2 * last7_mean
    future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    h = np.arange(1, horizon + 1)
    week_ahead = (h - 1) // 7 + 1
    multiplier = np.exp(recent_change * _damped_sum(week_ahead, phi))
    predictions = _safe_count_product(daily_template[(h - 1) % 7], multiplier)
    direction = 'growth' if growing else 'decline'
    diagnostics = {f'recent_weekly_{direction}_log': recent_change,
                   f'recent_weekly_{direction}_rate':
                       float(np.expm1(recent_change)),
                   f'{direction}_phi': phi}
    return pd.DataFrame({'date': future_dates, f'pred_{direction}': predictions}), diagnostics


def forecast_growth_trend(values, dates, horizon=63, growth_phi=0.95):
    return _directional_forecast(values, dates, horizon, growth_phi, True)


def calculate_growth_weight(values):
    values = np.asarray(values, dtype=float)
    weekly_changes = np.diff(np.log1p(_weekly_means(values)))
    recent_changes = weekly_changes[-3:]
    all_positive = bool(np.all(recent_changes > 0))
    median_recent_growth = float(np.median(recent_changes))
    growth_weight = float(np.clip((median_recent_growth - 0.05) / 0.15,
                                  0.0, 0.75)) if all_positive else 0.0
    # Very large finite valid histories may imply a log rate above exp range.
    rate = float(np.expm1(min(median_recent_growth, np.log(_FLOAT_MAX))))
    diagnostics = {
        'growth_regime': 'strong_positive' if growth_weight > 0 else 'inactive',
        'median_recent_weekly_growth_log': median_recent_growth,
        'median_recent_weekly_growth_rate': rate,
        'growth_weight': growth_weight
    }
    return growth_weight, diagnostics


def forecast_decline_trend(values, dates, horizon=63, decline_phi=0.95):
    return _directional_forecast(values, dates, horizon, decline_phi, False)


def calculate_decline_weight(values):
    values = np.asarray(values, dtype=float)
    weekly_changes = np.diff(np.log1p(_weekly_means(values)))
    recent_changes = weekly_changes[-3:]
    all_negative = bool(np.all(recent_changes < 0))
    median_recent_decline = float(np.median(recent_changes))
    decline_magnitude = -median_recent_decline
    decline_weight = float(np.clip((decline_magnitude - 0.05) / 0.15, 0.0, 0.75)) if all_negative else 0.0
    rate = float(np.expm1(min(median_recent_decline, np.log(_FLOAT_MAX))))
    diagnostics = {
        'decline_regime': 'strong_negative' if decline_weight > 0 else 'inactive',
        'median_recent_weekly_decline_log': median_recent_decline,
        'median_recent_weekly_decline_rate': rate,
        'decline_weight': decline_weight
    }
    return decline_weight, diagnostics


def forecast_35_to_63_v6(values, dates, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    trend_forecast, params, cv_score = (
        forecast_35_to_63(values=values,
                          dates=dates,
                          auto_tune=auto_tune,
                          params_override=params_override)
    )
    trend_forecast = trend_forecast.rename(columns={'pred': 'pred_trend'})
    guarded_trend, guard_arrays = _guard_trend_predictions(
        values[None, :], trend_forecast['pred_trend'].to_numpy()[None, :],
    )
    trend_forecast['pred_trend'] = guarded_trend[0]
    trend_guard_diag = {
        key: int(array[0]) if key == 'trend_guard_days' else float(array[0])
        for key, array in guard_arrays.items()
    }
    level_forecast, level_anchor = forecast_level_anchor(values, dates, FORECAST_HORIZON)
    growth_forecast, growth_forecast_diag = forecast_growth_trend(values, dates, FORECAST_HORIZON)
    decline_forecast, decline_forecast_diag = forecast_decline_trend(values, dates, FORECAST_HORIZON)
    trend_weight, regime_diag = calculate_regime_weight(values)
    growth_weight, growth_regime_diag = calculate_growth_weight(values)
    decline_weight, decline_regime_diag = calculate_decline_weight(values)
    directional_weight_sum = growth_weight + decline_weight
    if directional_weight_sum > 0.75:
        scale = 0.75 / directional_weight_sum
        growth_weight *= scale
        decline_weight *= scale
    residual_trend_weight = max(0.0, 1.0 - growth_weight - decline_weight)
    result = (trend_forecast
              .merge(level_forecast, on='date', how='inner')
              .merge(growth_forecast, on='date', how='inner')
              .merge(decline_forecast, on='date', how='inner'))
    result['trend_weight'] = trend_weight
    result['growth_weight'] = growth_weight
    result['decline_weight'] = decline_weight
    result['residual_trend_weight'] = residual_trend_weight
    result['pred_directional_mix'] = _finite_count(
        residual_trend_weight * result['pred_trend']
        + growth_weight * result['pred_growth']
        + decline_weight * result['pred_decline'])
    result['pred'] = (_finite_count(
        trend_weight * result['pred_directional_mix']
        + (1.0 - trend_weight) * result['pred_level'])
    )
    diagnostics = {**regime_diag, **growth_regime_diag,
                   **growth_forecast_diag, **decline_regime_diag,
                   **decline_forecast_diag, **trend_guard_diag,
                   'level_anchor': level_anchor,
                   'residual_trend_weight': residual_trend_weight}
    return result, params, cv_score, diagnostics


def forecast_v6(dates, values, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    forecast_df, params, cv_score, diagnostics = (
        forecast_35_to_63_v6(values, dates, auto_tune, params_override))
    info = {'params': params, 'cv_score': cv_score, **diagnostics}
    preferred_columns = ['date', 'pred', 'pred_trend', 'pred_level',
                         'pred_growth', 'pred_decline', 'trend_weight',
                         'growth_weight', 'decline_weight',
                         'residual_trend_weight', 'pred_directional_mix']
    return forecast_df[[col for col in preferred_columns if col in forecast_df.columns]].copy(), info


def detect_level_shift(values, recent_window=4, baseline_window=14, trigger_ratio=4.0, full_weight_ratio=20.0,
                       persistence_threshold=0.75):
    values = np.asarray(values, dtype=float)
    if len(values) < recent_window + baseline_window:
        raise ValueError('Not enough history for level-shift detection')
    recent = values[-recent_window:]
    baseline = values[-(recent_window + baseline_window):-recent_window]
    recent_level = _safe_median(recent)
    baseline_level = _safe_median(baseline)
    level_ratio = _safe_ratio(recent_level + 1.0, baseline_level + 1.0)
    log_level_ratio = float(np.log1p(recent_level) - np.log1p(baseline_level))
    if log_level_ratio >= 0:
        direction = 'up'
        # Division avoids overflowing 2 * baseline_level for huge inputs.
        persistence = float(np.mean((recent + 1.0) / 2.0 >= baseline_level + 1.0))
        ratio_strength = level_ratio
    else:
        direction = 'down'
        persistence = float(np.mean(recent + 1.0 <= 0.5 * (baseline_level + 1.0)))
        ratio_strength = 1.0 / max(level_ratio, 1e-12)
    active = bool(ratio_strength >= trigger_ratio and persistence >= persistence_threshold)
    if active:
        normalized_strength = float(np.clip(
            (np.log(ratio_strength) - np.log(trigger_ratio))
            / max(np.log(full_weight_ratio) - np.log(trigger_ratio),
                  1e-12), 0.0, 1.0))
        shift_weight = float(0.65 + 0.3 * normalized_strength)
    else:
        shift_weight = 0.0
    recent_log_changes = np.diff(np.log1p(values[-3:]))
    ramping = bool(active and np.all(recent_log_changes > 0)) if direction == 'up' else bool(
        active and np.all(recent_log_changes < 0))
    diagnostics = {'level_shift_active': active,
                   'level_shift_direction': direction if active else 'inactive',
                   'level_shift_weight': shift_weight,
                   'level_shift_recent_level': recent_level,
                   'level_shift_baseline_level': baseline_level,
                   'level_shift_ratio': level_ratio,
                   'level_shift_ratio_strength': ratio_strength,
                   'level_shift_persistence': persistence,
                   'level_shift_ramping': ramping}
    return shift_weight, diagnostics


def forecast_level_shift(values, dates, horizon=FORECAST_HORIZON, direction='up', ramping=False, ramp_phi=0.55,
                         max_daily_growth=1.35):
    values, dates = _validated_history(values, dates)
    last3 = values[-3:]
    median_last3 = _safe_median(last3)
    latest = float(last3[-1])
    if not ramping:
        anchor, daily_log_change = median_last3, 0.0
    else:
        anchor = 0.7 * latest + 0.3 * median_last3
        recent_changes = np.diff(np.log1p(last3))
        daily_log_change = float(np.median(recent_changes))
        cap = float(np.log(max_daily_growth))
        daily_log_change = float(np.clip(daily_log_change, -cap, cap))
        daily_log_change = max(0.0, daily_log_change) if direction == 'up' else min(0.0, daily_log_change)
    future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    h = np.arange(1, horizon + 1, dtype=float)
    multiplier = np.exp(daily_log_change * _damped_sum(h, ramp_phi)) if ramping else np.ones(horizon)
    predictions = _safe_count_product(anchor, multiplier)
    diagnostics = {'level_shift_anchor': anchor,
                   'level_shift_daily_log_change': daily_log_change,
                   'level_shift_daily_rate': float(np.expm1(daily_log_change)),
                   'level_shift_ramp_phi': ramp_phi}
    return pd.DataFrame({'date': future_dates, 'pred_level_shift': predictions}), diagnostics


def forecast_v61(dates, values, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    base_forecast, base_info = forecast_v6(dates, values, auto_tune, params_override)
    shift_weight, shift_diag = detect_level_shift(values)
    shift_forecast, shift_forecast_diag = (
        forecast_level_shift(values, dates, len(base_forecast),
                             shift_diag['level_shift_direction'],
                             shift_diag['level_shift_ramping']))
    result = (base_forecast.rename(columns={'pred': 'pred_v6'})
              .merge(shift_forecast, on='date', how='inner'))
    result['level_shift_weight'] = shift_weight
    result['pred'] = _finite_count((1.0 - shift_weight) * result['pred_v6']
                                   + shift_weight * result['pred_level_shift'])
    info = {**base_info, **shift_diag,
            **shift_forecast_diag, 'model_version': 'V6.1'}
    preferred_columns = ['date', 'pred', 'pred_v6', 'pred_level_shift',
                         'level_shift_weight', 'pred_trend',
                         'pred_level', 'pred_growth', 'pred_decline',
                         'trend_weight', 'growth_weight', 'decline_weight',
                         'residual_trend_weight', 'pred_directional_mix']
    return result[[col for col in preferred_columns if col in result.columns]].copy(), info


def detect_soft_direction(values, activation_log_change=0.015, full_weight_log_change=0.075, max_weight=0.75):
    values = np.asarray(values, dtype=float)
    if len(values) != 35:
        raise ValueError('Soft directional detection requires exactly 35 days')
    weekly_means = _weekly_means(values)
    weekly_changes = np.diff(np.log1p(weekly_means))
    recent_changes = weekly_changes[-3:]
    weighted_change = float(0.2 * recent_changes[0]
                            + 0.3 * recent_changes[1]
                            + 0.5 * recent_changes[2])
    positive_consistency = float(np.mean(recent_changes > 0))
    negative_consistency = float(np.mean(recent_changes < 0))
    direction, strength = 'inactive', 0.0
    # 1. 看涨（UP）信号子条件
    is_up_trend = all(x > 0 for x in recent_changes[-2:])
    is_up_strength = weighted_change > activation_log_change
    is_up_consistent = positive_consistency >= 2.0 / 3.0

    # 2. 看跌（DOWN）信号子条件
    is_down_trend = all(x < 0 for x in recent_changes[-2:])
    is_down_strength = weighted_change < -activation_log_change
    is_down_consistent = negative_consistency >= 2.0 / 3.0

    # 3. 极简的主流程分支判断
    if is_up_trend and is_up_strength and is_up_consistent:
        direction, strength = 'up', weighted_change
    elif is_down_trend and is_down_strength and is_down_consistent:
        direction, strength = 'down', -weighted_change
    if direction == 'inactive':
        weight = 0.0
    else:
        scale = max(full_weight_log_change - activation_log_change, 1e-12)
        weight = float(
            np.clip((strength - activation_log_change) / scale, 0.0, max_weight)
        )
    diagnostics = {'soft_direction_active': bool(weight > 0),
                   'soft_direction': direction,
                   'soft_direction_weight': weight,
                   'soft_weighted_recent_change': weighted_change,
                   'soft_weighted_recent_rate': float(
                       np.expm1(min(weighted_change, np.log(_FLOAT_MAX)))
                   ),
                   'soft_positive_consistency': positive_consistency,
                   'soft_negative_consistency': negative_consistency,
                   **{f'soft_week{i + 1}_mean': float(v) for i, v in enumerate(weekly_means)}}
    return weight, diagnostics


def calculate_soft_directional_trust(base_trend_weight, shock_ratio, soft_weight, max_soft_weight=0.75):
    if soft_weight <= 0:
        return float(base_trend_weight)
    shock_scale = 1.0 / np.sqrt(max(1.0, float(shock_ratio) / 1.5))
    soft_fraction = float(np.clip(soft_weight / max(max_soft_weight, 1e-12),
                                  0.0, 1.0)
                          )
    trust_floor = 0.75 + 0.2 * soft_fraction * shock_scale
    return float(np.clip(max(float(base_trend_weight), trust_floor),
                         0.1, 0.95)
                 )


def forecast_v62(dates, values, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    forecast_v61_df, info_v61 = forecast_v61(dates, values, auto_tune, params_override)
    result = forecast_v61_df.copy()
    result['pred_v61'] = result['pred']
    if info_v61.get('level_shift_active', False):
        result['pred_soft_directional'] = result['pred_v61']
        result['soft_direction_weight'] = 0.0
        result['soft_direction_trust'] = float(info_v61.get('trend_weight', 1.0))
        info = {**info_v61, 'soft_direction_active': False,
                'soft_direction': 'inactive', 'soft_direction_weight': 0.0,
                'soft_direction_trust': float(info_v61.get('trend_weight', 1.0)),
                'soft_weighted_recent_change': 0.0,
                'soft_weighted_recent_rate': 0.0, 'soft_positive_consistency': 0.0,
                'soft_negative_consistency': 0.0,
                'model_version': 'V6.2'}
        return result, info
    soft_weight, soft_diag = detect_soft_direction(values)
    direction = soft_diag['soft_direction']
    base_trend_weight = float(info_v61.get('trend_weight', 1.0))
    shock_ratio = float(info_v61.get('shock_ratio', 1.0))
    soft_trust = calculate_soft_directional_trust(base_trend_weight, shock_ratio, soft_weight)
    if direction == 'up' and soft_weight > 0:
        expert_weight = max(float(info_v61.get('growth_weight', 0.0)), soft_weight)
        directional_mix = (1.0 - expert_weight) * result['pred_trend'] + expert_weight * result['pred_growth']
        pred = soft_trust * directional_mix + (1.0 - soft_trust) * result['pred_level']
    elif direction == 'down' and soft_weight > 0:
        expert_weight = max(float(info_v61.get('decline_weight', 0.0)), soft_weight)
        directional_mix = (1.0 - expert_weight) * result['pred_trend'] + expert_weight * result['pred_decline']
        pred = soft_trust * directional_mix + (1.0 - soft_trust) * result['pred_level']
    else:
        expert_weight = 0.0
        directional_mix, pred = result['pred_v61'], result['pred_v61']
    result['pred_soft_directional'] = _finite_count(directional_mix)
    result['soft_direction_weight'] = soft_weight
    result['soft_direction_trust'] = soft_trust
    result['pred'] = _finite_count(pred)
    info = {**info_v61, **soft_diag,
            'soft_direction_trust': soft_trust,
            'soft_effective_expert_weight': expert_weight,
            'model_version': 'V6.2'
            }
    preferred_columns = ['date', 'pred', 'pred_v61', 'pred_v6',
                         'pred_level_shift', 'pred_soft_directional',
                         'level_shift_weight', 'soft_direction_weight',
                         'soft_direction_trust', 'pred_trend',
                         'pred_level', 'pred_growth', 'pred_decline',
                         'trend_weight', 'growth_weight', 'decline_weight',
                         'residual_trend_weight', 'pred_directional_mix']
    return result[[col for col in preferred_columns if col in result.columns]].copy(), info


def detect_recent_saturation_guard(values, info_v62, trigger_rate=0.2, full_rate=0.45, recent_window=7):
    values = np.asarray(values, dtype=float)
    level_shift_active = bool(info_v62.get('level_shift_active', False))
    soft_active = bool(info_v62.get('soft_direction_active', False))
    soft_direction = str(info_v62.get('soft_direction', 'inactive'))
    weighted_rate = float(info_v62.get('soft_weighted_recent_rate', 0.0))
    recent_anchor = _safe_median(values[-recent_window:])
    # 1. 拦截不满足生效条件的情况
    is_inactive = (
            level_shift_active
            or not soft_active
            or soft_direction not in {'up', 'down'}
    )
    rate_strength = abs(weighted_rate)
    if is_inactive or rate_strength <= trigger_rate:
        strength, active = 0.0, False
    else:
        # 2. 满足生效条件，计算强度
        strength = float(np.clip((rate_strength - trigger_rate) / max(full_rate - trigger_rate, 1e-12), 0.0, 1.0))
        active = strength > 0.0
    diagnostics = {'recent_saturation_active': active,
                   'recent_saturation_direction': soft_direction if active else 'inactive',
                   'recent_saturation_strength': strength, 'recent_saturation_weighted_rate': weighted_rate,
                   'recent_saturation_anchor': recent_anchor, 'recent_saturation_window': recent_window,
                   'recent_saturation_trigger_rate': trigger_rate, 'recent_saturation_full_rate': full_rate}
    return strength, diagnostics


def build_guard_weights(horizon, strength, tau=3.0):
    h = np.arange(1, horizon + 1, dtype=float)
    weights = float(strength) * (1.0 - np.exp(-h / float(tau)))
    return np.clip(weights, 0.0, 1.0)


def forecast_v63(dates, values, auto_tune=True, params_override=None):
    values, dates = _validated_history(values, dates, 35)
    forecast_v62_df, info_v62 = forecast_v62(dates, values, auto_tune, params_override)
    result = forecast_v62_df.copy()
    result['pred_v62'] = result['pred']
    strength, guard_diag = detect_recent_saturation_guard(values, info_v62)
    guard_tau = 3.0
    guard_weight = build_guard_weights(len(result), strength, guard_tau)
    anchor = float(_finite_count(guard_diag['recent_saturation_anchor']))
    pred = (1.0 - guard_weight) * result['pred_v62'].to_numpy(dtype=float) + guard_weight * anchor
    result['pred_recent_saturation'] = anchor
    result['recent_saturation_weight'] = guard_weight
    result['pred'] = _finite_count(pred)
    info = {**info_v62, **guard_diag,
            'recent_saturation_tau': guard_tau,
            'model_version': 'V6.3'}
    preferred_columns = ['date', 'pred', 'pred_v62', 'pred_v61', 'pred_v6',
                         'pred_level_shift', 'pred_soft_directional',
                         'pred_recent_saturation', 'recent_saturation_weight',
                         'level_shift_weight', 'soft_direction_weight',
                         'soft_direction_trust', 'pred_trend', 'pred_level', 'pred_growth',
                         'pred_decline', 'trend_weight', 'growth_weight',
                         'decline_weight', 'residual_trend_weight', 'pred_directional_mix']
    return result[[col for col in preferred_columns if col in result.columns]].copy(), info


def detect_peak_reversion(values, info_v63, trigger_drop_rate=0.1, full_drop_rate=0.22,
                          min_prior_positive_fraction=2.0 / 3.0, min_peak_prominence=1.15):
    values = np.asarray(values, dtype=float)
    if len(values) != 35:
        raise ValueError('Peak-reversion detection requires exactly 35 history days.')
    weekly_means = _weekly_means(values)
    weekly_log_changes = np.diff(np.log1p(weekly_means))
    latest_log_change = float(weekly_log_changes[-1])
    latest_rate = float(np.expm1(min(latest_log_change, np.log(_FLOAT_MAX))))
    prior_changes = weekly_log_changes[-4:-1]
    prior_positive_fraction = float(np.mean(prior_changes > 0))
    earlier_baseline = _safe_median(weekly_means[:3])
    peak_week = float(weekly_means[-2])
    current_week = float(weekly_means[-1])
    peak_prominence = _safe_ratio(peak_week, max(earlier_baseline, 1e-12))
    level_shift_active = bool(info_v63.get('level_shift_active', False))
    local_peak = bool(peak_week >= weekly_means[-3] and peak_week > current_week)
    material_drop = bool(latest_rate <= -trigger_drop_rate)
    prior_rising = bool(prior_positive_fraction >= min_prior_positive_fraction)
    prominent_peak = bool(peak_prominence >= min_peak_prominence)
    active = bool(not level_shift_active
                  and local_peak and material_drop
                  and prior_rising and prominent_peak)
    if active:
        drop_strength = float(
            np.clip((abs(latest_rate) - trigger_drop_rate)
                    / max(full_drop_rate - trigger_drop_rate, 1e-12),
                    0.0, 1.0))
    else:
        drop_strength = 0.0
    diagnostics = {'peak_reversion_active': active,
                   'peak_reversion_strength': drop_strength,
                   'peak_reversion_latest_week_rate': latest_rate,
                   'peak_reversion_latest_week_log_change': latest_log_change,
                   'peak_reversion_prior_positive_fraction': prior_positive_fraction,
                   'peak_reversion_peak_prominence': peak_prominence,
                   **{f'peak_reversion_week{i + 1}_mean':
                          float(v) for i, v in enumerate(weekly_means)},
                   'peak_reversion_trigger_drop_rate': trigger_drop_rate,
                   'peak_reversion_full_drop_rate': full_drop_rate}
    return drop_strength, diagnostics


def build_peak_decay_expert(values, horizon, diagnostics, floor_quantile=0.1, max_decay_amplification=1.8):
    values = np.asarray(values, dtype=float)
    anchor = _safe_median(values[-7:])
    historical_floor = _safe_quantile(values, floor_quantile)
    weekly_log_change = float(diagnostics['peak_reversion_latest_week_log_change'])
    prominence = float(diagnostics['peak_reversion_peak_prominence'])
    amplification = float(np.clip(prominence, 1.0, max_decay_amplification))
    daily_log_decay = float(weekly_log_change / 7.0 * amplification)
    h = np.arange(1, horizon + 1, dtype=float)
    # The V6.4 caller evaluates this expert only when its weight is positive.
    # Keep the public helper safe for direct callers as well.
    exponent = daily_log_decay * h
    if anchor == 0.0:
        raw_decay = np.zeros(horizon, dtype=np.float64)
    else:
        # Preserve anchor * exp(exponent) rounding wherever both are safe.
        safe_exp = np.clip(exponent, -745.0, np.log(_FLOAT_MAX))
        raw_decay = _safe_count_product(anchor, np.exp(safe_exp))
    floor_start_day = 14
    floor_reference_index = min(floor_start_day, horizon) - 1
    long_horizon_floor = float(min(historical_floor, raw_decay[floor_reference_index]))
    pred = raw_decay.copy()
    if horizon > floor_start_day:
        pred[floor_start_day:] = np.maximum(pred[floor_start_day:], long_horizon_floor)
    expert_diag = {'peak_reversion_anchor': anchor,
                   'peak_reversion_historical_floor': historical_floor,
                   'peak_reversion_floor': long_horizon_floor,
                   'peak_reversion_floor_quantile': floor_quantile,
                   'peak_reversion_floor_start_day': floor_start_day,
                   'peak_reversion_decay_amplification': amplification,
                   'peak_reversion_daily_log_decay': daily_log_decay}
    return _finite_count(pred), expert_diag


def build_peak_guard_weights(horizon, strength, tau=2.0):
    h = np.arange(1, horizon + 1, dtype=float)
    weight = float(strength) * (1.0 - np.exp(-h / float(tau)))
    return np.clip(weight, 0.0, 1.0)


def forecast_v64(dates, values, auto_tune=True, params_override=None):
    """Return (forecast_df, info), accepting exactly 35 finite daily values.

    params_override has precedence over auto_tune, and must contain exactly
    cp_lookback, ridge, recency, phi. Predictions lie in
    [0, SAFE_INT64_FLOAT_MAX]; invalid histories raise an explicit ValueError.
    The final trend expert is bounded before blending using the growth
    envelope described in _guard_trend_predictions. ``info`` reports the raw
    and guarded trend maxima and the number of guarded future days. Tuning
    still evaluates the original base-trend cross-validation objective.
    """
    values, dates = _validated_history(values, dates, 35)
    if params_override is not None:
        params_override = _validate_params(params_override)
    else:
        auto_tune = _as_bool(auto_tune)
    forecast_v63_df, info_v63 = forecast_v63(dates, values, auto_tune, params_override)
    result = forecast_v63_df.copy()
    result['pred_v63'] = result['pred']
    strength, guard_diag = detect_peak_reversion(values, info_v63)
    # A zero-weight expert must never evaluate a potentially overflowing
    # exponential. Its diagnostic prediction is zero when it is not used.
    if strength > 0.0:
        peak_decay_pred, expert_diag = build_peak_decay_expert(values, len(result), guard_diag)
        expert_diag['peak_reversion_expert_evaluated'] = True
    else:
        peak_decay_pred = np.zeros(len(result), dtype=np.float64)
        expert_diag = {
            'peak_reversion_expert_evaluated': False,
            'peak_reversion_anchor': _safe_median(values[-7:]),
            'peak_reversion_historical_floor': _safe_quantile(values, 0.1),
            'peak_reversion_floor': 0.0,
            'peak_reversion_floor_quantile': 0.1,
            'peak_reversion_floor_start_day': 14,
            'peak_reversion_decay_amplification': 0.0,
            'peak_reversion_daily_log_decay': 0.0,
        }
    guard_tau = 2.0
    guard_weight = build_peak_guard_weights(len(result), strength, guard_tau)
    pred = (1.0 - guard_weight) * result['pred_v63'].to_numpy(dtype=float) + guard_weight * peak_decay_pred
    result['pred_peak_reversion'] = peak_decay_pred
    result['peak_reversion_weight'] = guard_weight
    result['pred'] = _finite_count(pred)
    info = {**info_v63, **guard_diag, **expert_diag, 'peak_reversion_tau': guard_tau, 'model_version': 'V6.4'}
    preferred_columns = ['date', 'pred', 'pred_v63', 'pred_v62',
                         'pred_v61', 'pred_v6', 'pred_peak_reversion',
                         'peak_reversion_weight', 'pred_level_shift',
                         'pred_soft_directional', 'pred_recent_saturation',
                         'recent_saturation_weight', 'level_shift_weight',
                         'soft_direction_weight', 'soft_direction_trust', 'pred_trend',
                         'pred_level', 'pred_growth', 'pred_decline',
                         'trend_weight', 'growth_weight', 'decline_weight',
                         'residual_trend_weight', 'pred_directional_mix']
    result = result[[col for col in preferred_columns if col in result.columns]].copy()
    pred_cols = [col for col in result if col.startswith('pred')]
    pred_values = result[pred_cols].to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(pred_values)):
        raise FloatingPointError('Non-finite V6.4 output')
    info['numerical_forecast_cap'] = SAFE_INT64_FLOAT_MAX
    info['numerical_cap_output_points'] = int(np.count_nonzero(result['pred'].to_numpy() >= SAFE_INT64_FLOAT_MAX))
    info['numerical_cap_component_points'] = int(np.count_nonzero(pred_values >= SAFE_INT64_FLOAT_MAX))
    info['numerical_input_above_cap_points'] = int(np.count_nonzero(values > SAFE_INT64_FLOAT_MAX))
    info['params_source'] = 'override' if params_override is not None else ('auto_tune' if auto_tune else 'default')
    _validate_diagnostics(info)
    return result, info


def _check_tensorflow_gpu():
    """Reject an unavailable GPU backend so the task can retry on CPU."""
    if tf is None:
        raise RuntimeError('TensorFlow GPU backend is unavailable') from _TF_IMPORT_ERROR
    if not tf.config.list_logical_devices('GPU'):
        raise RuntimeError('No TensorFlow GPU device is available')


def _tf_row_median(x):
    """Row medians without tensorflow_probability; input width is static."""
    x_sorted = tf.sort(x, axis=1)
    n = int(x.shape[1])
    if n % 2:
        return x_sorted[:, n // 2]
    return tf.constant(0.5, dtype=x.dtype) * (
            x_sorted[:, n // 2 - 1] + x_sorted[:, n // 2]
    )


def _robust_ridge_batch_tf(x_metrix_np, y, ridge=1.0, recency=0.99, max_iter=10):
    """The same float64 IRLS iterations and per-row stopping rule as NumPy.

    Python floats are constructed directly as float64 TensorFlow constants;
    casting a default float32 constant afterwards would lose precision.
    """
    dtype = tf.float64
    x_metrix_np = np.asarray(x_metrix_np, dtype=np.float64)
    x_metrix = tf.constant(x_metrix_np, dtype=dtype)
    y = tf.cast(y, dtype)
    n, p = x_metrix_np.shape
    if y.shape.rank != 2 or int(y.shape[1]) != n:
        raise ValueError('x_metrix and y must have shapes [days, features] and [batch, days]')
    tf.debugging.assert_all_finite(y, 'Non-finite GPU regression target')
    batch = tf.shape(y)[0]
    age = tf.cast(n - 1 - tf.range(n), dtype)
    base_weight = tf.pow(tf.constant(float(recency), dtype=dtype), age)
    penalty_np = np.eye(p, dtype=np.float64) * float(ridge)
    penalty_np[0, 0] = 0.0
    penalty = tf.constant(penalty_np, dtype=dtype)
    weights = tf.broadcast_to(base_weight[None, :], [batch, n])
    beta = tf.zeros([batch, p], dtype=dtype)
    active = tf.ones([batch], dtype=tf.bool)
    x_batch = x_metrix[None, :, :]

    for _ in range(max_iter):
        a_metrix = tf.matmul(x_batch, weights[:, :, None] * x_batch, transpose_a=True)
        a_metrix = a_metrix + penalty[None, :, :]
        b = tf.matmul(x_batch, (weights * y)[:, :, None], transpose_a=True)
        # The tuning grid has ridge > 0. a_metrix failed GPU solve is reported to
        # the task, which can retry with the NumPy implementation.
        beta_new = tf.linalg.solve(a_metrix, b)[:, :, 0]
        residual = y - tf.matmul(beta_new, x_metrix, transpose_b=True)
        median_residual = _tf_row_median(residual)
        mad = _tf_row_median(tf.abs(residual - median_residual[:, None]))
        scale = tf.constant(1.4826, dtype=dtype) * mad + tf.constant(1e-8, dtype=dtype)
        threshold = tf.constant(1.345, dtype=dtype) * scale
        abs_residual = tf.abs(residual)
        huber_weight = tf.where(
            abs_residual > threshold[:, None],
            threshold[:, None] / tf.maximum(abs_residual, tf.constant(1e-300, dtype=dtype)),
            tf.ones_like(abs_residual),
        )
        new_weights = base_weight[None, :] * huber_weight
        converged = tf.reduce_max(tf.abs(beta_new - beta), axis=1) < tf.constant(1e-8, dtype=dtype)
        beta = tf.where(active[:, None], beta_new, beta)
        still_active = active & ~converged
        weights = tf.where(still_active[:, None], new_weights, weights)
        active = still_active

    # a_metrix row with nonfinite coefficients cannot meet the convergence test and
    # remains active. Check the completed fit once instead of on all ten
    # iterations. Keep forecast/score checks as separate boundaries below.
    tf.debugging.assert_all_finite(beta, 'Non-finite GPU ridge coefficients')
    residual = y - tf.matmul(beta, x_metrix, transpose_b=True)
    recent_offset = _tf_row_median(residual[:, -min(7, n):])
    tf.debugging.assert_all_finite(recent_offset, 'Non-finite GPU recent offset')
    return beta, recent_offset


def _forecast_model_batch_tf(beta, recent_offset, cp_idx, train_dates, horizon, phi):
    """TensorFlow version of the guarded scalar trend forecast."""
    dtype = tf.float64
    scale = max(len(train_dates) - 1, 1)
    idx = 2
    global_trend = beta[:, 1]
    change_trend = tf.zeros_like(global_trend)
    if cp_idx is not None:
        change_trend = beta[:, idx]
        idx += 1
    x_last = float(len(train_dates) - 1) / float(scale)
    level = beta[:, 0] + global_trend * tf.constant(x_last, dtype=dtype)
    if cp_idx is not None:
        level = level + change_trend * tf.constant(
            max(0.0, x_last - float(cp_idx) / float(scale)), dtype=dtype
        )
    # Match the scalar operation order, including the two divisions.
    slope = global_trend / tf.constant(float(scale), dtype=dtype)
    if cp_idx is not None:
        slope = slope + change_trend / tf.constant(float(scale), dtype=dtype)
    level = level + recent_offset
    h = np.arange(1, horizon + 1, dtype=np.float64)
    damp_sum = tf.constant(_damped_sum(h, phi), dtype=dtype)
    future_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D')
    weekdays = future_dates.dayofweek.to_numpy()
    seasonal_matrix = tf.constant(np.column_stack([
        (weekdays == day).astype(np.float64) for day in range(6)
    ]), dtype=dtype)
    seasonal = tf.matmul(beta[:, idx:], seasonal_matrix, transpose_b=True)
    z_hat = level[:, None] + slope[:, None] * damp_sum[None, :] + seasonal
    tf.debugging.assert_all_finite(z_hat, 'Non-finite GPU log forecast')
    clipped_log = tf.clip_by_value(
        z_hat, tf.constant(0.0, dtype=dtype), tf.constant(_LOG_COUNT_MAX, dtype=dtype)
    )
    return tf.clip_by_value(
        tf.math.expm1(clipped_log),
        tf.constant(0.0, dtype=dtype),
        tf.constant(SAFE_INT64_FLOAT_MAX, dtype=dtype),
    )


def _validated_batch_history(values_matrix, dates):
    values = np.asarray(values_matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 35:
        raise ValueError('values_matrix must have shape [N, 35]')
    if np.any(~np.isfinite(values)):
        raise ValueError('values_matrix contains NaN or Inf')
    if np.any(values < 0):
        raise ValueError('values_matrix must be non-negative')
    dates, order = _validated_dates(dates, 35)
    if not np.array_equal(order, np.arange(35)):
        values = values[:, order]
    return values, dates


def _positive_batch_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive integer')
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if converted < 1 or (isinstance(value, (float, np.floating)) and converted != value):
        raise ValueError(f'{name} must be a positive integer')
    return converted


# 108 种候选参数网格 (3 x 3 x 3 x 4 = 108)
CP_GRID = (None, 7, 14)
RIDGE_GRID = (0.1, 1.0, 10.0)
RECENCY_GRID = (0.97, 0.99, 1.0)
PHI_GRID = (0.8, 0.9, 0.95, 0.98)


def _gpu_fold_cache(values_tf, dates, cp, ridge, recency):
    """Fit both cross-validation folds for one cp/ridge/recency candidate."""
    fold_cache = []
    for train_n, horizon in ((21, 14), (28, 7)):
        train_dates = dates[:train_n]
        # 变点 (Change Point) 校验逻辑
        cp_idx = None if cp is None else train_n - cp
        if cp_idx is not None and (cp_idx < 7 or cp_idx > train_n - 7):
            cp_idx = None
        x_metrix = build_features(train_dates, max(train_n - 1, 1), cp_idx)
        beta, offset = _robust_ridge_batch_tf(
            x_metrix, tf.math.log1p(values_tf[:, :train_n]), ridge, recency
        )
        # 提前算好 true_log 并存入缓存，彻底消除修改版中的重复计算 Bug
        true_log = tf.math.log1p(values_tf[:, train_n:train_n + horizon])
        fold_cache.append((beta, offset, cp_idx, train_dates, true_log, horizon))
    return fold_cache


def _gpu_phi_score(fold_cache, phi):
    """Average both fold MAEs for one phi candidate."""
    fold_scores = []
    for beta, offset, cp_idx, train_dates, true_log, horizon in fold_cache:
        pred = _forecast_model_batch_tf(
            beta, offset, cp_idx, train_dates, horizon, phi
        )
        score = tf.reduce_mean(tf.abs(tf.math.log1p(pred) - true_log), axis=1)
        fold_scores.append(score)
    # 2 折 MAE 取平均
    return (fold_scores[0] + fold_scores[1]) * 0.5


def _choose_params_batch_gpu_chunk_eager(values_matrix, dates):
    """Evaluate the original 108 parameter candidates for every GPU batch row."""
    values, dates = _validated_batch_history(values_matrix, dates)
    if len(values) == 0:
        return [], np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    _check_tensorflow_gpu()
    candidate_params = []
    candidate_scores = []
    with tf.device('/GPU:0'):
        values_tf = tf.constant(values, dtype=tf.float64)

        # 1. itertools.product 打平前 3 层 cp/ridge/recency 循环 (27 种组合)
        for cp, ridge, recency in product(CP_GRID, RIDGE_GRID, RECENCY_GRID):
            fold_cache = _gpu_fold_cache(values_tf, dates, cp, ridge, recency)

            # 3. 遍历 4 种 phi 参数算 Loss (共计 27 x 4 = 108 组候选)
            for phi in PHI_GRID:
                candidate_scores.append(_gpu_phi_score(fold_cache, phi))
                candidate_params.append({
                    'cp_lookback': cp,
                    'ridge': ridge,
                    'recency': recency,
                    'phi': phi,
                })

        # 4. 堆叠得分矩阵与最佳参数计算
        score_matrix = tf.stack(candidate_scores, axis=0)
        tf.debugging.assert_all_finite(score_matrix, 'Non-finite GPU cross-validation score')

        best_index = tf.argmin(score_matrix, axis=0, output_type=tf.int32).numpy()
        best_score = tf.reduce_min(score_matrix, axis=0).numpy()
        sorted_score = tf.sort(score_matrix, axis=0)
        score_gap = (sorted_score[1] - sorted_score[0]).numpy()

    # 5. 结果合法性校验
    if np.any(~np.isfinite(best_score)) or np.any(best_index < 0):
        raise FloatingPointError('No finite GPU cross-validation score')

    best_params = [dict(candidate_params[int(i)]) for i in best_index]
    return best_params, best_score, score_gap


_TF_CANDIDATE_GRAPH_CACHE = {}
_TF_CANDIDATE_GRAPH_FAILURES = set()


def _build_tf_candidate_score_graph(dates):
    """Build a float64 graph with the original 108 candidates and two folds.

    This private builder has no device requirement so tests can compare graph
    and eager TensorFlow on CPU. Production calls it under /GPU:0. Calendar
    arrays are captured once, and the [None, 35] signature covers full and final
    partial batches without retracing. No XLA or precision change is enabled.

    Both loops use parallel_iterations=1: at most one parameter combination and
    one IRLS iteration are in flight per loop, bounding working memory by the
    configured slot batch size. The two validation fits use distinct day axes.
    """
    dates, _ = _validated_dates(dates, 35)
    dtype = tf.float64
    zero = tf.constant(0.0, dtype=dtype)
    log_cap = tf.constant(_LOG_COUNT_MAX, dtype=dtype)
    count_cap = tf.constant(SAFE_INT64_FLOAT_MAX, dtype=dtype)
    recencies = tf.constant([0.97, 0.99, 1.0], dtype=dtype)

    def build_fold(cp, train_n, horizon):
        train_dates = dates[:train_n]
        scale = max(train_n - 1, 1)
        cp_idx = None if cp is None else train_n - cp
        if cp_idx is not None and (cp_idx < 7 or cp_idx > train_n - 7):
            cp_idx = None
        x_metrix_np = build_features(train_dates, scale, cp_idx)
        n, p = x_metrix_np.shape
        x_metrix = tf.constant(x_metrix_np, dtype=dtype)
        x_batch = x_metrix[None, :, :]
        age = tf.constant(n - 1 - np.arange(n, dtype=np.float64), dtype=dtype)
        penalties_np = []
        for ridge in (0.1, 1.0, 10.0):
            penalty = np.eye(p, dtype=np.float64) * ridge
            penalty[0, 0] = 0.0
            penalties_np.append(penalty)
        penalties = tf.constant(np.stack(penalties_np), dtype=dtype)
        scale_tf = tf.constant(float(scale), dtype=dtype)
        x_last = float(n - 1) / float(scale)
        x_last_tf = tf.constant(x_last, dtype=dtype)
        cp_distance = None if cp_idx is None else tf.constant(
            max(0.0, x_last - float(cp_idx) / float(scale)), dtype=dtype
        )
        future_dates = pd.date_range(
            train_dates[-1] + pd.Timedelta(days=1), periods=horizon, freq='D'
        )
        weekdays = future_dates.dayofweek.to_numpy()
        seasonal_matrix = tf.constant(np.column_stack([
            (weekdays == weekday).astype(np.float64) for weekday in range(6)
        ]), dtype=dtype)
        h = np.arange(1, horizon + 1, dtype=np.float64)
        damping = tuple(tf.constant(_damped_sum(h, phi), dtype=dtype)
                        for phi in (0.8, 0.9, 0.95, 0.98))

        @tf.function(
            input_signature=[
                tf.TensorSpec([None, train_n], dtype),
                tf.TensorSpec([None, horizon], dtype),
                tf.TensorSpec([], tf.int32),
                tf.TensorSpec([], tf.int32),
            ],
            autograph=False,
        )
        def score_fold(y, true_log_y, ridge_index, recency_index):
            y = tf.debugging.assert_all_finite(y, 'Non-finite GPU regression target')
            batch = tf.shape(y)[0]
            base_weight = tf.pow(tf.gather(recencies, recency_index), age)
            penalty = tf.gather(penalties, ridge_index)
            weights = tf.broadcast_to(base_weight[None, :], [batch, n])
            beta = tf.zeros([batch, p], dtype=dtype)
            active = tf.ones([batch], dtype=tf.bool)

            def iteration(i, weights, beta, active):
                a_metrix = tf.matmul(x_batch, weights[:, :, None] * x_batch, transpose_a=True)
                a_metrix = a_metrix + penalty[None, :, :]
                b = tf.matmul(x_batch, (weights * y)[:, :, None], transpose_a=True)
                beta_new = tf.linalg.solve(a_metrix, b)[:, :, 0]
                residual = y - tf.matmul(beta_new, x_metrix, transpose_b=True)
                median_residual = _tf_row_median(residual)
                mad = _tf_row_median(tf.abs(residual - median_residual[:, None]))
                scale_mad = tf.constant(1.4826, dtype=dtype) * mad + tf.constant(1e-8, dtype=dtype)
                threshold = tf.constant(1.345, dtype=dtype) * scale_mad
                abs_residual = tf.abs(residual)
                huber_weight = tf.where(
                    abs_residual > threshold[:, None],
                    threshold[:, None] / tf.maximum(abs_residual, tf.constant(1e-300, dtype=dtype)),
                    tf.ones_like(abs_residual),
                )
                new_weights = base_weight[None, :] * huber_weight
                converged = tf.reduce_max(tf.abs(beta_new - beta), axis=1) < tf.constant(1e-8, dtype=dtype)
                beta = tf.where(active[:, None], beta_new, beta)
                still_active = active & ~converged
                weights = tf.where(still_active[:, None], new_weights, weights)
                return i + 1, weights, beta, still_active

            _, weights, beta, active = tf.while_loop(
                lambda i, weights, beta, active: i < 10,
                iteration,
                (tf.constant(0), weights, beta, active),
                parallel_iterations=1,
            )
            beta = tf.debugging.assert_all_finite(beta, 'Non-finite GPU ridge coefficients')
            residual = y - tf.matmul(beta, x_metrix, transpose_b=True)
            recent_offset = _tf_row_median(residual[:, -min(7, n):])
            recent_offset = tf.debugging.assert_all_finite(recent_offset, 'Non-finite GPU recent offset')

            global_trend = beta[:, 1]
            idx = 2
            level = beta[:, 0] + global_trend * x_last_tf
            slope = global_trend / scale_tf
            if cp_idx is not None:
                change_trend = beta[:, idx]
                idx += 1
                level = level + change_trend * cp_distance
                slope = slope + change_trend / scale_tf
            level = level + recent_offset
            seasonal = tf.matmul(beta[:, idx:], seasonal_matrix, transpose_b=True)
            scores = []
            for damp_sum in damping:
                # Keep each candidate's arithmetic/reduction in the original
                # order; phi only changes this forecast and never the fit.
                z_hat = level[:, None] + slope[:, None] * damp_sum[None, :] + seasonal
                z_hat = tf.debugging.assert_all_finite(z_hat, 'Non-finite GPU log forecast')
                pred = tf.clip_by_value(
                    tf.math.expm1(tf.clip_by_value(z_hat, zero, log_cap)),
                    zero, count_cap,
                )
                scores.append(tf.reduce_mean(tf.abs(tf.math.log1p(pred) - true_log_y), axis=1))
            return tf.stack(scores, axis=0)

        return score_fold

    # Only six fit graphs are constructed. Ridge/recency are scalar tensor
    # arguments, so changing them does not create one graph per candidate.
    fold_pairs = tuple(
        (build_fold(cp, 21, 14), build_fold(cp, 28, 7))
        for cp in (None, 7, 14)
    )

    @tf.function(input_signature=[tf.TensorSpec([None, 35], dtype)], autograph=False)
    def score_candidates(values):
        # Validation is performed by the public NumPy entry point; this graph
        # also keeps the original finite checks at fit and forecast boundaries.
        log_values = tf.math.log1p(values)
        blocks = tf.TensorArray(
            dtype=dtype, size=27, element_shape=tf.TensorShape([4, None])
        )

        def iteration(candidate_index, blocks):
            cp_index = candidate_index // 9
            ridge_index = (candidate_index // 3) % 3
            recency_index = candidate_index % 3

            def run_pair(pair):
                first = pair[0](log_values[:, :21], log_values[:, 21:35], ridge_index, recency_index)
                second = pair[1](log_values[:, :28], log_values[:, 28:35], ridge_index, recency_index)
                # add_n / 2 matches the existing two-fold score aggregation.
                return tf.add_n([first, second]) / tf.constant(2.0, dtype=dtype)

            scores = tf.switch_case(cp_index, branch_fns=(
                lambda: run_pair(fold_pairs[0]),
                lambda: run_pair(fold_pairs[1]),
                lambda: run_pair(fold_pairs[2]),
            ))
            return candidate_index + 1, blocks.write(candidate_index, scores)

        _, blocks = tf.while_loop(
            lambda candidate_index, blocks: candidate_index < 27,
            iteration, (tf.constant(0), blocks), parallel_iterations=1,
        )
        scores = tf.reshape(blocks.stack(), [108, tf.shape(values)[0]])
        return tf.debugging.assert_all_finite(scores, 'Non-finite GPU cross-validation score')

    return score_candidates


def _get_tf_candidate_score_graph(dates, device='/GPU:0'):
    """Reuse at most seven weekly calendars per TensorFlow runtime/device."""
    key = (id(tf), str(device), tuple(int(day) for day in dates.dayofweek))
    graph = _TF_CANDIDATE_GRAPH_CACHE.get(key)
    if graph is None:
        started = time.perf_counter()
        with tf.device(device):
            graph = _build_tf_candidate_score_graph(dates)
            graph.get_concrete_function()
        _TF_CANDIDATE_GRAPH_CACHE[key] = graph
        logging.info(
            'TensorFlow candidate graph traced: device=%s, weekday=%d, elapsed=%.3fs; '
            'first execution may also optimize the graph',
            device, int(dates[0].dayofweek), time.perf_counter() - started,
        )
    return graph


def _choose_params_batch_gpu_chunk(values_matrix, dates):
    """Run all original CV fits in a cached float64 TensorFlow graph."""
    values, dates = _validated_batch_history(values_matrix, dates)
    if len(values) == 0:
        return [], np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    _check_tensorflow_gpu()
    graph_key = (id(tf), '/GPU:0', tuple(int(day) for day in dates.dayofweek))
    if graph_key in _TF_CANDIDATE_GRAPH_FAILURES:
        return _choose_params_batch_gpu_chunk_eager(values, dates)

    # 1. 明确定义参数空间
    cp_grid = (None, 7, 14)
    ridge_grid = (0.1, 1.0, 10.0)
    recency_grid = (0.97, 0.99, 1.0)
    phi_grid = (0.8, 0.9, 0.95, 0.98)

    # 2. 用 product 生成笛卡尔积（推导式只保留 1 层，逻辑极度清晰）
    candidate_params = [
        {'cp_lookback': cp, 'ridge': ridge, 'recency': recency, 'phi': phi}
        for cp, ridge, recency, phi in product(cp_grid, ridge_grid, recency_grid, phi_grid)
    ]
    try:
        with tf.device('/GPU:0'):
            graph = _get_tf_candidate_score_graph(dates)
            score_matrix = graph(tf.convert_to_tensor(values, dtype=tf.float64))
            best_index = tf.argmin(score_matrix, axis=0, output_type=tf.int32).numpy()
            best_score = tf.reduce_min(score_matrix, axis=0).numpy()
            sorted_score = tf.sort(score_matrix, axis=0)
            score_gap = (sorted_score[1] - sorted_score[0]).numpy()
    except Exception as exc:
        # Keep the original TensorFlow operators as a compatibility path for
        # runtimes that cannot trace or execute this graph. Avoid retrying the
        # failed graph for every chunk; the task still owns CPU fallback if
        # the original GPU implementation also fails.
        _TF_CANDIDATE_GRAPH_FAILURES.add(graph_key)
        _TF_CANDIDATE_GRAPH_CACHE.pop(graph_key, None)
        logging.warning(
            'TensorFlow candidate graph failed; using original eager GPU '
            'operators for this calendar: %s: %s', type(exc).__name__, exc,
        )
        return _choose_params_batch_gpu_chunk_eager(values, dates)
    if np.any(~np.isfinite(best_score)) or np.any(best_index < 0):
        raise FloatingPointError('No finite GPU cross-validation score')
    return [dict(candidate_params[int(i)]) for i in best_index], best_score, score_gap


def choose_params_batch_gpu(values_matrix, dates, batch_size=8192):
    """Tune each slot independently using TensorFlow float64 on a real GPU.

    Returns (params_list, cv_scores) in input slot order. Missing TensorFlow,
    missing GPUs, or failed GPU operations raise for the task's CPU fallback.
    Near-tied winners are refined with scalar NumPy to retain candidate order.
    Other floating-point differences between GPU and CPU remain possible.
    """
    values, dates = _validated_batch_history(values_matrix, dates)
    batch_size = _positive_batch_integer(batch_size, 'batch_size')
    if len(values) == 0:
        return [], np.empty(0, dtype=np.float64)
    params_all, scores_all = [], []
    refined_total = 0
    batch_elapsed = 0.0
    refinement_elapsed = 0.0
    for start in range(0, len(values), batch_size):
        end = min(start + batch_size, len(values))
        started = time.perf_counter()
        params, scores, gaps = _choose_params_batch_gpu_chunk(values[start:end], dates)
        batch_elapsed += time.perf_counter() - started
        scores = np.asarray(scores, dtype=np.float64)
        gaps = np.asarray(gaps, dtype=np.float64)
        if np.any(~np.isfinite(scores)) or np.any(~np.isfinite(gaps)):
            raise FloatingPointError('Non-finite GPU candidate scores or score gaps')
        # Every candidate gives exactly zero on all-zero histories. The GPU
        # argmin already selects the first candidate, so refinement adds no
        # information for these frequently occurring slots.
        zero_rows = np.all(values[start:end] == 0.0, axis=1)
        ambiguous = np.flatnonzero(
            (gaps <= 1e-11 * np.maximum(1.0, np.abs(scores))) & ~zero_rows
        )
        started = time.perf_counter()
        for local_index in ambiguous:
            index = int(local_index)
            params[index], scores[index] = choose_params(values[start + index], dates)
        refinement_elapsed += time.perf_counter() - started
        params_all.extend(params)
        scores_all.append(scores)
        refined_total += len(ambiguous)
        logging.info('GPU batch auto-tune progress: %d/%d slots, tie_refined=%d',
                     end, len(values), len(ambiguous))
    if refined_total:
        logging.info('GPU batch auto-tune scalar tie refinement total: %d slots',
                     refined_total)
    logging.info(
        'GPU auto-tune timing: slots=%d, batch_compute_elapsed=%.3fs, '
        'cpu_tie_refinement_elapsed=%.3fs, tie_refined=%d; batch compute includes transfers',
        len(values), batch_elapsed, refinement_elapsed, refined_total,
    )
    return params_all, np.concatenate(scores_all)


# NumPy batch APIs. These functions share the scalar model's validated helpers.
def _validated_matrix(values_matrix, dates):
    values = np.asarray(values_matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 35:
        raise ValueError('values_matrix must have shape [N, 35].')
    if np.any(~np.isfinite(values)):
        raise ValueError('values_matrix contains NaN or Inf.')
    if np.any(values < 0):
        raise ValueError('values_matrix must be non-negative.')
    dates, order = _validated_dates(dates, 35)
    if not np.array_equal(order, np.arange(35)):
        values = values[:, order]
    return values, dates


def _batch_positive_int(value, name):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a positive integer') from exc
    if isinstance(value, (bool, np.bool_)) or number < 1 or number != float(value):
        raise ValueError(f'{name} must be a positive integer')
    return number


def _solve_batch_ridge(a_metrix, b, beta):
    """Solve every normal equation, degrading per-row to pinv on failure."""
    try:
        return np.linalg.solve(a_metrix, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        beta_new = np.empty_like(beta)
        for row in range(len(beta)):
            try:
                beta_new[row] = np.linalg.solve(a_metrix[row], b[row])
            except np.linalg.LinAlgError:
                beta_new[row] = np.linalg.pinv(a_metrix[row]) @ b[row]
        return beta_new


def _validated_robust_ridge_inputs(x_metrix, y):
    if x_metrix.ndim != 2 or y.ndim != 2 or x_metrix.shape[0] != y.shape[1]:
        raise ValueError('x_metrix and y must have shapes [days, features] and [batch, days].')
    if np.any(~np.isfinite(x_metrix)) or np.any(~np.isfinite(y)):
        raise ValueError('Robust regression inputs must be finite.')


def _huber_weights(residual, base_weight):
    """Compute per-row Huber weights for the current residuals."""
    centered = residual - np.median(residual, axis=1)[:, None]
    threshold = 1.345 * (1.4826 * np.median(np.abs(centered), axis=1) + 1e-8)
    abs_residual = np.abs(residual)
    huber_weight = np.ones_like(residual)
    mask = abs_residual > threshold[:, None]
    np.divide(threshold[:, None], np.maximum(abs_residual, 1e-300),
              out=huber_weight, where=mask)
    return base_weight[None, :] * huber_weight


def _robust_ridge_batch_np(x_metrix, y, ridge=1.0, recency=0.99, max_iter=10):
    """Solve independent robust regressions, freezing each converged row."""
    x_metrix = np.asarray(x_metrix, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _validated_robust_ridge_inputs(x_metrix, y)
    n, p = x_metrix.shape
    batch = len(y)
    if batch == 0:
        return np.empty((0, p)), np.empty(0)
    base_weight = np.power(float(recency), n - 1 - np.arange(n, dtype=np.float64))
    penalty = np.eye(p, dtype=np.float64) * float(ridge)
    penalty[0, 0] = 0.0
    weights = np.broadcast_to(base_weight, (batch, n)).copy()
    beta = np.zeros((batch, p), dtype=np.float64)
    active = np.ones(batch, dtype=bool)
    for _ in range(max_iter):
        a_metrix = np.einsum('np,bn,nq->bpq', x_metrix, weights, x_metrix, optimize=True)
        a_metrix += penalty[None, :, :]
        b = np.einsum('np,bn->bp', x_metrix, weights * y, optimize=True)
        beta_new = _solve_batch_ridge(a_metrix, b, beta)
        if np.any(~np.isfinite(beta_new)):
            raise FloatingPointError('Non-finite batch robust ridge coefficients')
        residual = y - beta_new @ x_metrix.T
        new_weights = _huber_weights(residual, base_weight)
        converged = np.max(np.abs(beta_new - beta), axis=1) < 1e-8
        beta[active] = beta_new[active]
        active &= ~converged
        weights[active] = new_weights[active]
        if not np.any(active):
            break
    residual = y - beta @ x_metrix.T
    return beta, np.median(residual[:, -min(7, n):], axis=1)


def _forecast_model_batch_np(beta, recent_offset, cp_idx, train_dates, horizon, phi):
    """The scalar trend forecast, evaluated for a matrix of fitted models."""
    beta = np.asarray(beta, dtype=np.float64)
    recent_offset = np.asarray(recent_offset, dtype=np.float64)
    scale = max(len(train_dates) - 1, 1)
    idx = 2
    change_trend = np.zeros(len(beta))
    if cp_idx is not None:
        change_trend = beta[:, idx]
        idx += 1
    x_last = float(len(train_dates) - 1) / scale
    level = beta[:, 0] + beta[:, 1] * x_last
    if cp_idx is not None:
        level += change_trend * max(0.0, x_last - float(cp_idx) / scale)
    slope = beta[:, 1] / scale + change_trend / scale
    level += recent_offset
    h = np.arange(1, horizon + 1, dtype=np.float64)
    damp_sum = _damped_sum(h, phi)
    weekdays = pd.date_range(train_dates[-1] + pd.Timedelta(days=1),
                             periods=horizon, freq='D').dayofweek.to_numpy()
    seasonal_matrix = np.column_stack([(weekdays == d).astype(np.float64) for d in range(6)])
    seasonal = beta[:, idx:] @ seasonal_matrix.T
    return _safe_expm1(level[:, None] + slope[:, None] * damp_sum[None, :] + seasonal)


def _choose_params_batch_cpu_chunk(values_matrix, dates):
    values, dates = _validated_matrix(values_matrix, dates)
    count = len(values)
    if count == 0:
        return [], np.empty(0), np.empty(0)
    fold_inputs = []
    for train_n, horizon, scale, _, seasonal_matrix, damp, features \
            in _cv_calendar_inputs_np(dates):
        fold_inputs.append((
            train_n, scale, np.log1p(values[:, :train_n]),
            np.log1p(values[:, train_n:train_n + horizon]), seasonal_matrix, damp, features,
        ))
    best_score = np.full(count, np.inf)
    second_best_score = np.full(count, np.inf)
    best_index = np.full(count, -1, dtype=np.int16)
    candidates = []
    for cp in (None, 7, 14):
        for ridge in (0.1, 1.0, 10.0):
            for recency in (0.97, 0.99, 1.0):
                cache = []
                for train_n, scale, z, true_log, seasonal_matrix, damp, features in fold_inputs:
                    cp_idx, x = features[cp]
                    beta, offset = _robust_ridge_batch_np(x, z, ridge, recency)
                    level, slope, seasonal = _cv_batch_trend_components_np(
                        beta, offset, cp_idx, train_n, scale, seasonal_matrix,
                    )
                    cache.append((level, slope, seasonal, true_log, damp))
                for phi in (0.8, 0.9, 0.95, 0.98):
                    score = np.zeros(count)
                    for level, slope, seasonal, true_log, damp in cache:
                        pred = _safe_expm1(
                            level[:, None] + slope[:, None] * damp[phi][None, :] + seasonal,
                        )
                        score += np.mean(np.abs(np.log1p(pred) - true_log), axis=1)
                    score /= len(cache)
                    score = np.where(np.isfinite(score), score, np.inf)
                    improved = score < best_score
                    second_best_score = np.where(improved, best_score,
                                                 np.minimum(second_best_score, score))
                    best_score[improved] = score[improved]
                    best_index[improved] = len(candidates)
                    candidates.append({'cp_lookback': cp, 'ridge': ridge,
                                       'recency': recency, 'phi': phi})
    if np.any(best_index < 0):
        raise FloatingPointError('No finite cross-validation score for one or more slots')
    return ([dict(candidates[int(index)]) for index in best_index], best_score,
            second_best_score - best_score)


def _run_batch_serial(process_range, ranges, n_slots):
    params_all = [None] * n_slots
    scores_all = np.empty(n_slots)
    refined = 0
    iterator = map(process_range, ranges)
    for batch_index, (start, end, params, scores, ties) in enumerate(iterator, start=1):
        params_all[start:end] = params
        scores_all[start:end] = scores
        refined += ties
        if batch_index % 10 == 0 or end == n_slots:
            logging.info('CPU batch auto-tune progress: %d/%d slots', end, n_slots)
    return params_all, scores_all, refined


def _run_batch_parallel(process_range, ranges, n_slots, workers):
    params_all = [None] * n_slots
    scores_all = np.empty(n_slots)
    refined = 0
    worker_count = min(workers, len(ranges))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        range_iterator = iter(ranges)
        pending = {executor.submit(process_range, next(range_iterator))
                   for _ in range(worker_count)}
        completed_batches = 0
        completed_slots = 0
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                start, end, params, scores, ties = future.result()
                params_all[start:end] = params
                scores_all[start:end] = scores
                refined += ties
                completed_batches += 1
                completed_slots += end - start
                if completed_batches % 10 == 0 or completed_batches == len(ranges):
                    logging.info('CPU batch auto-tune progress: %d/%d slots', completed_slots, n_slots)
                item = next(range_iterator, None)
                if item is not None:
                    pending.add(executor.submit(process_range, item))
    return params_all, scores_all, refined


def choose_params_batch_cpu(values_matrix, dates, batch_size=512, workers=4):
    values, dates = _validated_matrix(values_matrix, dates)
    batch_size = _batch_positive_int(batch_size, 'batch_size')
    workers = _batch_positive_int(workers, 'workers')
    n_slots = len(values)
    if n_slots == 0:
        return [], np.empty(0)
    ranges = [(start, min(start + batch_size, n_slots)) for start in range(0, n_slots, batch_size)]

    def process_range(item):
        start, end = item
        chunk = values[start:end]
        nonzero = np.flatnonzero(np.any(chunk != 0.0, axis=1))
        # Every candidate scores exactly zero for an all-zero history. Its
        # scalar tie winner is therefore the first candidate, with no fitting.
        first = {'cp_lookback': None, 'ridge': 0.1, 'recency': 0.97, 'phi': 0.8}
        result_params = [dict(first) for _ in chunk]
        result_scores = np.zeros(len(chunk))
        if len(nonzero) == 0:
            return start, end, result_params, result_scores, 0
        params, scores, gaps = _choose_params_batch_cpu_chunk(chunk[nonzero], dates)
        ambiguous = np.flatnonzero(gaps <= 1e-11 * np.maximum(1.0, np.abs(scores)))
        for local_index in ambiguous:
            params[local_index], scores[local_index] = choose_params(chunk[nonzero[local_index]], dates)
        for local_index, chunk_index in enumerate(nonzero):
            result_params[chunk_index] = params[local_index]
        result_scores[nonzero] = scores
        return start, end, result_params, result_scores, len(ambiguous)

    if workers == 1 or len(ranges) == 1:
        params_all, scores_all, refined = _run_batch_serial(process_range, ranges, n_slots)
    else:
        params_all, scores_all, refined = _run_batch_parallel(process_range, ranges, n_slots, workers)
    if refined:
        logging.info('CPU batch auto-tune scalar tie refinement total: %d slots', refined)
    return params_all, scores_all


def _fit_trend_forecast_batch_np(values_matrix, dates, params_list, batch_size=2048):
    values = np.asarray(values_matrix, dtype=np.float64)
    batch_size = _batch_positive_int(batch_size, 'batch_size')
    pred_trend = np.empty((len(values), FORECAST_HORIZON))
    groups = {}
    for index, params in enumerate(params_list):
        key = (params['cp_lookback'], params['ridge'], params['recency'], params['phi'])
        groups.setdefault(key, []).append(index)
    for (cp, ridge, recency, phi), index_list in groups.items():
        indices = np.asarray(index_list, dtype=np.int64)
        cp_idx = None if cp is None else len(dates) - int(cp)
        if cp_idx is not None and (cp_idx < 7 or cp_idx > len(dates) - 7):
            cp_idx = None
        x_metrix = build_features(dates, max(len(dates) - 1, 1), cp_idx)
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            beta, offset = _robust_ridge_batch_np(x_metrix, np.log1p(values[selected]), ridge, recency)
            pred_trend[selected] = _forecast_model_batch_np(
                beta, offset, cp_idx, dates, FORECAST_HORIZON, phi)
    return pred_trend


def _batch_reduction(values, operation='mean', quantile=0.1):
    """Reduce the last axis without overflowing sums or the even-size median."""
    values = np.asarray(values, dtype=np.float64)
    original_shape = values.shape[:-1]
    rows = values.reshape(-1, values.shape[-1])
    maximum = np.max(np.abs(rows), axis=1)
    divisor = rows.shape[1] if operation == 'mean' else 2
    ordinary = maximum <= np.finfo(np.float64).max / max(divisor, 1)
    result = np.empty(len(rows))

    def reduce_rows(x):
        if operation == 'mean':
            return np.mean(x, axis=1)
        if operation == 'median':
            return np.median(x, axis=1)
        return np.quantile(x, quantile, axis=1)

    if np.any(ordinary):
        result[ordinary] = reduce_rows(rows[ordinary])
    if np.any(~ordinary):
        result[~ordinary] = (reduce_rows(rows[~ordinary] / maximum[~ordinary, None])
                             * maximum[~ordinary])
    return result.reshape(original_shape)


def _batch_finite_ratio(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(np.asarray(numerator, dtype=float),
                                                 np.asarray(denominator, dtype=float))
    maximum = np.finfo(np.float64).max
    # Multiplying max by min(denominator, 1) cannot overflow.
    safe = numerator <= maximum * np.minimum(denominator, 1.0)
    result = np.full(numerator.shape, maximum)
    np.divide(numerator, denominator, out=result, where=safe)
    return result


def _forecast_v64_experts_batch_np(values, dates, pred_trend, return_diagnostics=False):
    """Vectorized V6.0--V6.4 expert blends for one bounded chunk."""
    n_slots = len(values)
    horizon = FORECAST_HORIZON
    pred_trend, trend_guard_diag = _guard_trend_predictions(values, pred_trend)
    h = np.arange(1, horizon + 1, dtype=np.float64)
    last7_mean = _batch_reduction(values[:, -7:])
    last14_mean = _batch_reduction(values[:, -14:])
    level_anchor = 0.5 * last7_mean + 0.5 * last14_mean
    overall_mean = _batch_reduction(values)
    weekday_factors = np.ones((n_slots, 7))
    weekdays_hist = dates.dayofweek.to_numpy()
    for weekday in range(7):
        mask = weekdays_hist == weekday
        count = int(np.sum(mask))
        weekday_mean = _batch_reduction(values[:, mask])
        raw_factor = np.ones(n_slots)
        np.divide(weekday_mean, overall_mean, out=raw_factor, where=overall_mean > 0)
        weekday_factors[:, weekday] = 1.0 + float(count) / (count + 20.0) * (raw_factor - 1.0)
    future_weekdays = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon,
                                    freq='D').dayofweek.to_numpy()
    pred_level = _safe_count_product(level_anchor[:, None], weekday_factors[:, future_weekdays])
    weekly_means = _batch_reduction(values.reshape(n_slots, 5, 7))
    weekly_changes = np.diff(np.log1p(weekly_means), axis=1)
    recent_changes = weekly_changes[:, -3:]
    weighted_change = (0.2 * recent_changes[:, 0] + 0.3 * recent_changes[:, 1]
                       + 0.5 * recent_changes[:, 2])
    daily_template = 0.8 * values[:, -7:] + 0.2 * last7_mean[:, None]
    day_index = np.arange(horizon) % 7
    dir_sum = _damped_sum((np.arange(horizon) // 7 + 1).astype(float), 0.95)
    pred_growth = _safe_count_product(
        daily_template[:, day_index],
        np.exp(np.clip(weighted_change, 0.0, np.log(1.5))[:, None] * dir_sum[None, :]))
    pred_decline = _safe_count_product(
        daily_template[:, day_index],
        np.exp(np.clip(weighted_change, np.log(1.0 / 1.5), 0.0)[:, None] * dir_sum[None, :]))

    last_change = weekly_changes[:, -1]
    previous_changes = weekly_changes[:, :-1]
    last_sign = np.sign(last_change)
    consistency = np.mean(np.sign(previous_changes) == last_sign[:, None], axis=1)
    consistency[np.abs(last_change) < 1e-12] = 0.0
    shock_ratio = np.abs(last_change) / (np.median(np.abs(previous_changes), axis=1) + 1e-8)
    previous_sign = np.sign(np.median(previous_changes, axis=1))
    same_direction = (last_sign != 0) & (previous_sign != 0) & (last_sign == previous_sign)
    trend_weight = consistency / np.maximum(1.0, shock_ratio)
    persistent = consistency >= 0.999999
    mostly = (~persistent) & same_direction & (consistency >= 2.0 / 3.0)
    trend_weight[persistent] = 1.0
    trend_weight[mostly] = np.maximum(0.7, consistency[mostly] / np.sqrt(np.maximum(1.0, shock_ratio[mostly])))
    trend_weight = np.clip(trend_weight, 0.1, 1.0)
    median_recent = np.median(recent_changes, axis=1)
    growth_weight = np.where(np.all(recent_changes > 0, axis=1),
                             np.clip((median_recent - 0.05) / 0.15, 0.0, 0.75), 0.0)
    decline_weight = np.where(np.all(recent_changes < 0, axis=1),
                              np.clip((-median_recent - 0.05) / 0.15, 0.0, 0.75), 0.0)
    direction_sum = growth_weight + decline_weight
    scale_mask = direction_sum > 0.75
    growth_weight[scale_mask] *= 0.75 / direction_sum[scale_mask]
    decline_weight[scale_mask] *= 0.75 / direction_sum[scale_mask]
    residual_weight = np.maximum(0.0, 1.0 - growth_weight - decline_weight)
    mixed = _finite_count(residual_weight[:, None] * pred_trend
                          + growth_weight[:, None] * pred_growth
                          + decline_weight[:, None] * pred_decline)
    pred = _finite_count(trend_weight[:, None] * mixed + (1.0 - trend_weight)[:, None] * pred_level)

    recent = values[:, -4:]
    recent_level = _batch_reduction(recent, 'median')
    baseline_level = _batch_reduction(values[:, -18:-4], 'median')
    level_ratio = _batch_finite_ratio(recent_level + 1.0, baseline_level + 1.0)
    shift_up = np.log1p(recent_level) - np.log1p(baseline_level) >= 0
    persistence = np.where(
        shift_up,
        np.mean((recent + 1.0) / 2.0 >= baseline_level[:, None] + 1.0, axis=1),
        np.mean(recent + 1.0 <= 0.5 * (baseline_level[:, None] + 1.0), axis=1))
    ratio_strength = np.where(shift_up, level_ratio, 1.0 / np.maximum(level_ratio, 1e-12))
    level_shift_active = (ratio_strength >= 4.0) & (persistence >= 0.75)
    shift_weight = np.zeros(n_slots)
    shift_weight[level_shift_active] = 0.65 + 0.3 * np.clip(
        (np.log(ratio_strength[level_shift_active]) - np.log(4.0)) / (np.log(20.0) - np.log(4.0)), 0.0, 1.0)
    last3_changes = np.diff(np.log1p(values[:, -3:]), axis=1)
    ramping_up = level_shift_active & shift_up & np.all(last3_changes > 0, axis=1)
    ramping_down = level_shift_active & (~shift_up) & np.all(last3_changes < 0, axis=1)
    ramping = ramping_up | ramping_down
    shift_anchor = _batch_reduction(values[:, -3:], 'median')
    shift_anchor[ramping] = 0.7 * values[ramping, -1] + 0.3 * shift_anchor[ramping]
    daily_log_change = np.zeros(n_slots)
    daily_log_change[ramping] = np.clip(np.median(last3_changes[ramping], axis=1), -np.log(1.35), np.log(1.35))
    daily_log_change[ramping_up] = np.maximum(0.0, daily_log_change[ramping_up])
    daily_log_change[ramping_down] = np.minimum(0.0, daily_log_change[ramping_down])
    shift_prediction = _safe_count_product(
        shift_anchor[:, None], np.exp(daily_log_change[:, None] * _damped_sum(h, 0.55)[None, :]))
    pred = _finite_count((1.0 - shift_weight)[:, None] * pred + shift_weight[:, None] * shift_prediction)

    positive_consistency = np.mean(recent_changes > 0, axis=1)
    negative_consistency = np.mean(recent_changes < 0, axis=1)
    soft_up = ((~level_shift_active) & (recent_changes[:, -1] > 0) & (recent_changes[:, -2] > 0)
               & (weighted_change > 0.015) & (positive_consistency >= 2.0 / 3.0))
    soft_down = ((~level_shift_active) & (recent_changes[:, -1] < 0) & (recent_changes[:, -2] < 0)
                 & (weighted_change < -0.015) & (negative_consistency >= 2.0 / 3.0))
    soft_weight = np.zeros(n_slots)
    soft_active = soft_up | soft_down
    soft_weight[soft_active] = np.clip((np.abs(weighted_change[soft_active]) - 0.015) / 0.06, 0.0, 0.75)
    soft_active = soft_weight > 0
    soft_up &= soft_active
    soft_down &= soft_active
    soft_trust = trend_weight.copy()
    trust_floor = 0.75 + 0.2 * np.clip(soft_weight / 0.75, 0.0, 1.0) / np.sqrt(np.maximum(1.0, shock_ratio / 1.5))
    soft_trust[soft_active] = np.clip(np.maximum(trend_weight[soft_active], trust_floor[soft_active]), 0.1, 0.95)
    for mask, directional_weight, expert_prediction in (
            (soft_up, growth_weight, pred_growth), (soft_down, decline_weight, pred_decline)):
        if np.any(mask):
            expert_weight = np.maximum(directional_weight[mask], soft_weight[mask])
            directional = ((1.0 - expert_weight)[:, None] * pred_trend[mask]
                           + expert_weight[:, None] * expert_prediction[mask])
            pred[mask] = _finite_count(soft_trust[mask, None] * directional
                                       + (1.0 - soft_trust[mask, None]) * pred_level[mask])

    # Saturation only needs rates through +/-45%; clip the logarithm first.
    # This preserves its weights while avoiding unnecessary exp(huge) values.
    weighted_rate = np.expm1(np.minimum(weighted_change, np.log1p(0.45)))
    rate_strength = np.abs(weighted_rate)
    saturation_strength = np.zeros(n_slots)
    saturation_mask = (~level_shift_active) & soft_active & (rate_strength > 0.2)
    saturation_strength[saturation_mask] = np.clip((rate_strength[saturation_mask] - 0.2) / 0.25, 0.0, 1.0)
    saturation_weight = saturation_strength[:, None] * (1.0 - np.exp(-h[None, :] / 3.0))
    anchor = _finite_count(_batch_reduction(values[:, -7:], 'median'))
    pred = _finite_count((1.0 - saturation_weight) * pred + saturation_weight * anchor[:, None])

    # The decay expert is meaningless for inactive/rising slots. Do not even
    # evaluate its exponent for them: 0 * inf would otherwise yield NaN.
    latest_rate = np.expm1(np.minimum(last_change, 0.0))
    prior_positive_fraction = np.mean(weekly_changes[:, -4:-1] > 0, axis=1)
    prominence = _batch_finite_ratio(weekly_means[:, -2],
                                     np.maximum(_batch_reduction(weekly_means[:, :3], 'median'), 1e-12))
    peak_active = ((~level_shift_active) & (weekly_means[:, -2] >= weekly_means[:, -3])
                   & (weekly_means[:, -2] > weekly_means[:, -1]) & (latest_rate <= -0.1)
                   & (prior_positive_fraction >= 2.0 / 3.0) & (prominence >= 1.15))
    peak_strength = np.zeros(n_slots)
    peak_strength[peak_active] = np.clip((np.abs(latest_rate[peak_active]) - 0.1) / 0.12, 0.0, 1.0)
    effective_peak = peak_strength > 0
    if np.any(effective_peak):
        peak_values = values[effective_peak]
        peak_anchor = _batch_reduction(peak_values[:, -7:], 'median')
        historical_floor = _batch_reduction(peak_values, 'quantile', 0.1)
        daily_decay = last_change[effective_peak] / 7.0 * np.clip(prominence[effective_peak], 1.0, 1.8)
        with np.errstate(under='ignore'):
            decay = _safe_count_product(peak_anchor[:, None], np.exp(daily_decay[:, None] * h[None, :]))
        long_floor = np.minimum(historical_floor, decay[:, 13])
        decay[:, 14:] = np.maximum(decay[:, 14:], long_floor[:, None])
        peak_weight = peak_strength[effective_peak, None] * (1.0 - np.exp(-h[None, :] / 2.0))
        pred[effective_peak] = _finite_count((1.0 - peak_weight) * pred[effective_peak] + peak_weight * decay)
    output = _finite_count(pred)
    return (output, trend_guard_diag) if return_diagnostics else output


def forecast_v64_batch_cpu(values_matrix, dates, params_list, fit_batch_size=2048,
                           return_diagnostics=False):
    """Forecast [N, 63] with individualized params and bounded expert matrices.

    Numerical and final trend-envelope guards match forecast_v64. Normal V6.4 expert rules,
    including soft direction, recent saturation, and peak reversion, are retained.
    Date sorting always reorders the corresponding history columns too.
    With return_diagnostics=True, return (predictions, diagnostics), where each
    diagnostic is a [N] array in input slot order. Otherwise return predictions
    alone, as before. Parameter tuning remains separate and unchanged.
    """
    values, dates = _validated_matrix(values_matrix, dates)
    fit_batch_size = _batch_positive_int(fit_batch_size, 'fit_batch_size')
    return_diagnostics = _as_bool(return_diagnostics, 'return_diagnostics')
    validated_params = check_params(params_list, values)
    # Group the complete population by parameters so each small regression
    # solve can use a substantial batch. Reuse this one [N,63] output buffer.
    output = _fit_trend_forecast_batch_np(values, dates, validated_params, fit_batch_size)
    if return_diagnostics:
        diagnostics = {
            key: np.empty(len(values), dtype=np.int64 if key == 'trend_guard_days' else np.float64)
            for key in TREND_GUARD_DIAGNOSTICS
        }
    for start in range(0, len(values), fit_batch_size):
        end = min(start + fit_batch_size, len(values))
        chunk = values[start:end]
        result = _forecast_v64_experts_batch_np(
            chunk, dates, output[start:end], return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            output[start:end], chunk_diagnostics = result
            for key in TREND_GUARD_DIAGNOSTICS:
                diagnostics[key][start:end] = chunk_diagnostics[key]
        else:
            output[start:end] = result
    return (output, diagnostics) if return_diagnostics else output


def check_params(params_list, values):
    if len(params_list) != len(values):
        raise ValueError('params_list length must equal number of slots.')
    # Validate each distinct dictionary once, preserving per-slot parameter
    # ownership without repeating expensive scalar model work.
    validated_params = []
    params_cache = {}
    for params in params_list:
        if not isinstance(params, dict):
            raise ValueError('Each params_list entry must be a dictionary.')
        cache_key = repr(sorted(params.items()))
        if cache_key not in params_cache:
            params_cache[cache_key] = _validate_params(params)
        validated_params.append(params_cache[cache_key])
    return validated_params

