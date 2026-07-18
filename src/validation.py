"""
Валидационная схема для проекта приоритизации лидов.

Реализует time-based кросс-валидацию по датам назначения обращений
(expanding window), поскольку данные имеют временную структуру и
случайный K-Fold для них неприменим.
"""

import numpy as np
import pandas as pd


def build_date_folds(
    unique_dates: np.ndarray,
    val_days: int,
    step_days: int,
    min_train_days: int,
):
    """
    Строит фолды для time-based кросс-валидации по уникальным датам.

    Используется схема expanding window: обучающая часть - все даты до
    начала валидационного блока, валидационный блок - непрерывный отрезок
    val_days дней. Между фолдами валидационный блок сдвигается назад
    во времени на step_days дней, после чего порядок фолдов разворачивается
    в хронологический.

    Parameters
    ----------
    unique_dates : array-like
        Уникальные даты назначения (сортировка выполняется внутри функции).
    val_days : int
        Число дней в валидационном блоке.
    step_days : int
        Сдвиг между валидационными блоками соседних фолдов.
    min_train_days : int
        Минимальное число дней в обучающей части, фолды с меньшим
        обучающим окном не создаются.

    Returns
    -------
    list of dict
        Каждый элемент содержит fold_id, train_dates, val_dates.
    """
    unique_dates = np.asarray(sorted(unique_dates))
    n_dates = len(unique_dates)

    folds = []
    val_end = n_dates

    while True:
        val_start = val_end - val_days
        train_end = val_start

        if val_start < 0 or train_end < min_train_days:
            break

        folds.append(
            {
                "train_dates": unique_dates[:train_end],
                "val_dates": unique_dates[val_start:val_end],
            }
        )
        val_end = val_start - step_days

    folds = folds[::-1]
    for fold_id, fold in enumerate(folds, start=1):
        fold["fold_id"] = fold_id

    return folds


def get_fold_indices(df: pd.DataFrame, fold: dict, date_column: str = "assignment_date"):
    """
    Возвращает булевы маски train и val для строк DataFrame по датам фолда.
    """
    train_mask = df[date_column].isin(fold["train_dates"])
    val_mask = df[date_column].isin(fold["val_dates"])
    return train_mask, val_mask
