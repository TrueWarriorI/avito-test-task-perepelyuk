"""
Функции построения признаков из events.csv для проекта приоритизации лидов.

Все функции соблюдают строгое ограничение задачи: используются только
события с event_ts < assignment_ts. Функции применяются одинаково
к train и test, чтобы гарантировать идентичную логику построения
признаков на обеих выборках.
"""

import numpy as np
import pandas as pd

EVENT_TYPES = ["item_view", "search", "favorite", "chat_open", "call_click"]
CTX_SEQ_CATEGORIES = ["c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08"]
DEFAULT_CUSTOM_WINDOWS_DAYS = (2, 5, 45, 60)


def filter_valid_events(events: pd.DataFrame, assignment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Присоединяет assignment_ts к событиям по lead_id и оставляет только
    события, доступные на момент назначения обращения (event_ts < assignment_ts).

    Parameters
    ----------
    events : pd.DataFrame
        Исходная таблица событий с колонками lead_id, event_ts, event_type,
        item_price_log, src_slot, ctx_seq.
    assignment_df : pd.DataFrame
        Таблица train или test с колонками lead_id, assignment_ts.

    Returns
    -------
    pd.DataFrame
        События, связанные с assignment_df, прошедшие фильтр по времени,
        с добавленной колонкой assignment_ts и days_since_event.
    """
    merged = events.merge(
        assignment_df[["lead_id", "assignment_ts"]], on="lead_id", how="inner"
    )
    valid = merged[merged["event_ts"] < merged["assignment_ts"]].copy()

    valid["days_since_event"] = (
        valid["assignment_ts"] - valid["event_ts"]
    ).dt.total_seconds() / (24 * 3600)

    return valid


def build_recency_features(valid_events: pd.DataFrame, lead_ids: pd.Series) -> pd.DataFrame:
    """
    Строит признаки давности активности: часов с последнего события
    (в целом и по каждому типу отдельно) и часов с первого события.
    """
    lead_index = pd.Index(lead_ids, name="lead_id")

    # Давность последнего события в целом
    last_event_hours = (
        valid_events.groupby("lead_id")["days_since_event"].min() * 24
    ).reindex(lead_index).rename("ev_recency_hours")

    # Давность первого события (возраст интереса)
    first_event_hours = (
        valid_events.groupby("lead_id")["days_since_event"].max() * 24
    ).reindex(lead_index).rename("ev_first_seen_hours")

    features = pd.concat([last_event_hours, first_event_hours], axis=1)

    # Давность последнего события каждого типа отдельно
    for event_type in EVENT_TYPES:
        type_events = valid_events[valid_events["event_type"] == event_type]
        type_recency = (
            type_events.groupby("lead_id")["days_since_event"].min() * 24
        ).reindex(lead_index).rename(f"ev_recency_hours_{event_type}")
        features = pd.concat([features, type_recency], axis=1)

    return features


def build_window_count_features(
    valid_events: pd.DataFrame,
    lead_ids: pd.Series,
    windows_days: tuple = DEFAULT_CUSTOM_WINDOWS_DAYS,
) -> pd.DataFrame:
    """
    Строит счетчики событий (общий и по каждому типу) на заданных
    кастомных окнах, не пересекающихся с готовыми окнами train/test
    (1d, 3d, 7d, 14d, 30d, 90d).
    """
    lead_index = pd.Index(lead_ids, name="lead_id")
    features = pd.DataFrame(index=lead_index)

    for window in windows_days:
        window_events = valid_events[valid_events["days_since_event"] <= window]

        total_count = (
            window_events.groupby("lead_id").size().reindex(lead_index).fillna(0)
        )
        features[f"ev_count_total_{window}d"] = total_count

        type_counts = (
            window_events.groupby(["lead_id", "event_type"])
            .size()
            .unstack(fill_value=0)
            .reindex(lead_index)
            .fillna(0)
        )
        for event_type in EVENT_TYPES:
            column_name = f"ev_count_{event_type}_{window}d"
            features[column_name] = type_counts[event_type] if event_type in type_counts.columns else 0

    return features


def build_intensity_features(
    count_features: pd.DataFrame,
    windows_days: tuple = DEFAULT_CUSTOM_WINDOWS_DAYS,
) -> pd.DataFrame:
    """
    Строит производные признаки интенсивности: отношение активности
    в коротком окне к активности в длинном (ускорение/затухание интереса).
    Короткое и длинное окна берутся как минимальное и максимальное
    из переданного списка windows_days.
    """
    features = pd.DataFrame(index=count_features.index)

    short_window, long_window = min(windows_days), max(windows_days)
    short_col = f"ev_count_total_{short_window}d"
    long_col = f"ev_count_total_{long_window}d"

    # Отношение защищено от деления на 0: если long_count = 0, отношение
    # не определено и остается NaN (сигнал "нет истории вообще")
    features[f"ev_ratio_{short_window}d_{long_window}d"] = (
        count_features[short_col] / count_features[long_col].replace(0, np.nan)
    )

    return features


def build_events_per_day_feature(
    recency_features: pd.DataFrame, total_count: pd.Series
) -> pd.Series:
    """
    Средняя интенсивность событий в день с момента первого события:
    total_count / max(ev_first_seen_hours / 24, 1).
    """
    days_since_first = (recency_features["ev_first_seen_hours"] / 24).clip(lower=1)
    return (total_count / days_since_first).rename("ev_events_per_day")


def build_context_features(valid_events: pd.DataFrame, lead_ids: pd.Series) -> pd.DataFrame:
    """
    Строит признаки на основе src_slot (позиция показа) и ctx_seq
    (технический контекст сессии): средний и минимальный src_slot,
    доля событий по каждой категории ctx_seq.
    """
    lead_index = pd.Index(lead_ids, name="lead_id")
    features = pd.DataFrame(index=lead_index)

    src_slot_stats = valid_events.groupby("lead_id")["src_slot"].agg(["mean", "min"])
    features["ev_src_slot_mean"] = src_slot_stats["mean"].reindex(lead_index)
    features["ev_src_slot_min"] = src_slot_stats["min"].reindex(lead_index)

    ctx_counts = (
        valid_events.groupby(["lead_id", "ctx_seq"])
        .size()
        .unstack(fill_value=0)
        .reindex(lead_index)
        .fillna(0)
    )
    ctx_total = ctx_counts.sum(axis=1).replace(0, np.nan)
    for category in CTX_SEQ_CATEGORIES:
        column_name = f"ev_ctx_share_{category}"
        if category in ctx_counts.columns:
            features[column_name] = ctx_counts[category] / ctx_total
        else:
            features[column_name] = np.nan

    return features


HIGH_INTENT_EVENT_TYPES = ["chat_open", "call_click"]
RARE_CTX_SEQ_CATEGORIES = ["c03", "c05", "c07"]
SESSION_GAP_HOURS = 2.0


def build_sequence_features(valid_events: pd.DataFrame, lead_ids: pd.Series) -> pd.DataFrame:
    """
    Строит признаки, отражающие порядок и структуру событий, а не только
    их объем и давность: тип первого/последнего события, число различных
    типов событий, давность последнего события высокого намерения
    (chat_open/call_click), число сессий активности (события с разрывом
    более SESSION_GAP_HOURS считаются разными сессиями), тренд позиции
    показа (src_slot) и признак того, что именно последнее событие
    относится к редкой категории ctx_seq (c03/c05/c07).
    """
    lead_index = pd.Index(lead_ids, name="lead_id")
    valid_sorted = valid_events.sort_values(["lead_id", "event_ts"])

    last_row = valid_sorted.groupby("lead_id").tail(1).set_index("lead_id")
    first_row = valid_sorted.groupby("lead_id").head(1).set_index("lead_id")

    last_event_type = last_row["event_type"].reindex(lead_index).rename("ev_last_event_type")
    first_event_type = first_row["event_type"].reindex(lead_index).rename("ev_first_event_type")

    n_distinct_event_types = (
        valid_events.groupby("lead_id")["event_type"].nunique()
        .reindex(lead_index).fillna(0).rename("ev_n_distinct_event_types")
    )

    high_intent_events = valid_events[valid_events["event_type"].isin(HIGH_INTENT_EVENT_TYPES)]
    high_intent_recency_hours = (
        (high_intent_events.groupby("lead_id")["days_since_event"].min() * 24)
        .reindex(lead_index).rename("ev_high_intent_recency_hours")
    )

    def _count_sessions(group: pd.DataFrame) -> int:
        timestamps = group.sort_values("event_ts")["event_ts"]
        if len(timestamps) == 0:
            return 0
        gap_hours = timestamps.diff().dt.total_seconds() / 3600
        return int((gap_hours > SESSION_GAP_HOURS).sum()) + 1

    session_count = (
        valid_events.groupby("lead_id").apply(_count_sessions)
        .reindex(lead_index).fillna(0).rename("ev_session_count")
    )
    total_event_count = valid_events.groupby("lead_id").size().reindex(lead_index).fillna(0)
    events_per_session = (total_event_count / session_count.replace(0, np.nan)).rename(
        "ev_events_per_session"
    )

    src_slot_trend = (
        (last_row["src_slot"] - first_row["src_slot"]).reindex(lead_index).rename("ev_src_slot_trend")
    )

    last_event_is_rare_ctx = (
        last_row["ctx_seq"].isin(RARE_CTX_SEQ_CATEGORIES).reindex(lead_index)
        .fillna(False).astype(int).rename("ev_last_event_is_rare_ctx")
    )

    return pd.concat(
        [
            last_event_type, first_event_type, n_distinct_event_types,
            high_intent_recency_hours, session_count, events_per_session,
            src_slot_trend, last_event_is_rare_ctx,
        ],
        axis=1,
    )


def build_event_features(
    events: pd.DataFrame,
    assignment_df: pd.DataFrame,
    windows_days: tuple = DEFAULT_CUSTOM_WINDOWS_DAYS,
) -> pd.DataFrame:
    """
    Основная функция сборки всех признаков из events.csv для заданной
    таблицы обращений (train или test).

    Parameters
    ----------
    events : pd.DataFrame
        Исходная таблица событий.
    assignment_df : pd.DataFrame
        train или test с колонками lead_id, assignment_ts.
    windows_days : tuple
        Кастомные окна в днях для признаков объема активности.

    Returns
    -------
    pd.DataFrame
        Таблица признаков, индексированная lead_id, готовая к join
        с assignment_df по lead_id.
    """
    lead_ids = assignment_df["lead_id"]
    valid_events = filter_valid_events(events, assignment_df)

    recency_features = build_recency_features(valid_events, lead_ids)
    count_features = build_window_count_features(valid_events, lead_ids, windows_days)
    intensity_features = build_intensity_features(count_features, windows_days)
    context_features = build_context_features(valid_events, lead_ids)
    sequence_features = build_sequence_features(valid_events, lead_ids)
    activity_pattern_features = build_activity_pattern_features(valid_events, lead_ids)

    max_window = max(windows_days)
    events_per_day = build_events_per_day_feature(
        recency_features, count_features[f"ev_count_total_{max_window}d"]
    )

    # Индикатор наличия хотя бы одного валидного события
    has_events = (
        valid_events.groupby("lead_id").size().reindex(pd.Index(lead_ids, name="lead_id"))
        .fillna(0)
        .gt(0)
        .astype(int)
        .rename("ev_has_events")
    )

    all_features = pd.concat(
        [
            recency_features, count_features, intensity_features, events_per_day,
            context_features, sequence_features, activity_pattern_features, has_events,
        ],
        axis=1,
    )
    all_features.index.name = "lead_id"

    return all_features.reset_index()


def build_activity_pattern_features(valid_events: pd.DataFrame, lead_ids: pd.Series) -> pd.DataFrame:
    """
    Строит признаки паттернов активности: отношение событий высокого
    намерения к событиям интереса (conversion intent ratio), длительность
    периода активности (span в часах), статистики позиции показа
    (максимальная позиция src_slot и разброс), час и день недели
    последнего события, число событий за последние 6 часов до назначения
    (плотное окно свежести, дополняющее существующие 2d/5d/45d/60d).
    """
    lead_index = pd.Index(lead_ids, name="lead_id")

    high_intent = valid_events[valid_events["event_type"].isin(HIGH_INTENT_EVENT_TYPES)].groupby("lead_id").size()
    interest_events = valid_events[valid_events["event_type"].isin(["item_view", "favorite"])].groupby("lead_id").size()
    intent_conversion_ratio = (
        (high_intent / interest_events.replace(0, np.nan))
        .reindex(lead_index).rename("ev_intent_conversion_ratio")
    )

    activity_span = valid_events.groupby("lead_id").agg(first_ts=("event_ts", "min"), last_ts=("event_ts", "max"))
    span_hours = (
        ((activity_span["last_ts"] - activity_span["first_ts"]).dt.total_seconds() / 3600)
        .reindex(lead_index).rename("ev_span_hours")
    )

    src_slot_max = valid_events.groupby("lead_id")["src_slot"].max().reindex(lead_index).rename("ev_src_slot_max")
    src_slot_min = valid_events.groupby("lead_id")["src_slot"].min().reindex(lead_index)
    src_slot_range = (src_slot_max - src_slot_min).rename("ev_src_slot_range")

    last_event_ts = valid_events.groupby("lead_id")["event_ts"].max().reindex(lead_index)
    last_event_hour = last_event_ts.dt.hour.rename("ev_last_event_hour")
    last_event_weekday = last_event_ts.dt.dayofweek.rename("ev_last_event_weekday")

    tight_recent_count = (
        valid_events[valid_events["days_since_event"] <= 0.25].groupby("lead_id").size()
        .reindex(lead_index).fillna(0).rename("ev_count_total_6h")
    )

    return pd.concat(
        [
            intent_conversion_ratio, span_hours, src_slot_max, src_slot_range,
            last_event_hour, last_event_weekday, tight_recent_count,
        ],
        axis=1,
    )
