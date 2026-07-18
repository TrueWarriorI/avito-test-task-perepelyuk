"""
Метрики качества для проекта приоритизации лидов.

Daily Average Precision - основная метрика задачи: Average Precision
считается отдельно для каждой уникальной даты назначения обращения,
затем значения усредняются по датам.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def daily_average_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
    dates: np.ndarray,
    return_details: bool = False,
):
    """
    Расчет Daily Average Precision.

    Average Precision считается отдельно для каждой уникальной даты
    назначения, затем значения усредняются по датам. Дни без единого
    представителя обоих классов исключаются из усреднения.

    Parameters
    ----------
    y_true : array-like
        Истинные значения target, 0 или 1.
    y_score : array-like
        Предсказанные score модели.
    dates : array-like
        Дата назначения обращения для каждого объекта, той же длины,
        что y_true и y_score.
    return_details : bool, default False
        Если True, дополнительно возвращается таблица AP по дням.

    Returns
    -------
    float
        Значение Daily Average Precision.
    pd.DataFrame, опционально
        Таблица с колонками assignment_date, n_leads, n_positive, ap,
        включенная в расчет только для дней, у которых есть оба класса.
    """
    frame = pd.DataFrame(
        {
            "assignment_date": np.asarray(dates),
            "y_true": np.asarray(y_true),
            "y_score": np.asarray(y_score),
        }
    )

    daily_records = []
    skipped_days = 0

    for date_value, group in frame.groupby("assignment_date"):
        n_positive = group["y_true"].sum()
        n_leads = len(group)

        if n_positive == 0 or n_positive == n_leads:
            skipped_days += 1
            continue

        day_ap = average_precision_score(group["y_true"], group["y_score"])
        daily_records.append(
            {
                "assignment_date": date_value,
                "n_leads": n_leads,
                "n_positive": n_positive,
                "ap": day_ap,
            }
        )

    details = pd.DataFrame(daily_records)

    if len(details) == 0:
        raise ValueError(
            "Ни один день не содержит оба класса target, "
            "Daily Average Precision не может быть рассчитан"
        )

    if skipped_days > 0:
        print(
            f"Внимание: {skipped_days} дней исключены из расчета Daily AP "
            f"из-за отсутствия обоих классов target"
        )

    daily_ap_value = details["ap"].mean()

    if return_details:
        return daily_ap_value, details

    return daily_ap_value
