"""Лабораторная работа № 5. Алгоритм метода наименьших квадратов."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Таблица 1. Столбцы: y, x1, x2, x3, x4, x5.
HARVEST = np.array([
    [9.7, 1.59, 0.26, 2.05, 0.32, 0.14],
    [8.4, 0.34, 0.28, 0.46, 0.59, 0.66],
    [9, 2.53, 0.31, 2.46, 0.3, 0.31],
    [9.9, 4.63, 0.4, 6.44, 0.43, 0.59],
    [9.6, 2.16, 0.26, 2.16, 0.39, 0.16],
    [8.6, 2.16, 0.3, 2.69, 0.32, 0.17],
    [12.5, 0.68, 0.29, 0.73, 0.42, 0.23],
    [7.6, 0.35, 0.26, 0.42, 0.21, 0.08],
    [6.9, 0.52, 0.24, 0.49, 0.2, 0.08],
    [13.5, 3.42, 0.31, 3.02, 1.37, 0.73],
    [9.7, 1.78, 0.3, 3.19, 0.73, 0.17],
    [10.7, 2.4, 0.32, 3.3, 0.25, 0.14],
    [12.1, 9.36, 0.4, 11.51, 0.39, 0.38],
    [9.7, 1.72, 0.28, 2.26, 0.82, 0.17],
    [7, 0.59, 0.29, 0.6, 0.13, 0.35],
    [7.2, 0.28, 0.26, 0.3, 0.09, 0.15],
    [8.2, 1.64, 0.29, 1.44, 0.2, 0.08],
    [8.4, 0.09, 0.22, 0.05, 0.43, 0.2],
    [13.1, 0.08, 0.25, 0.03, 0.73, 0.2],
    [8.7, 1.36, 0.26, 0.17, 0.99, 0.42],
])

# Таблица 2. Столбцы соответствуют количеству ядер в CORES.
CORES = np.array([1, 2, 3, 4, 6, 12])
TIMES = np.array([
    [113, 86, 74, 73, 81, 88],
    [216, 153, 129, 127, 139, 142],
    [69, 64, 57, 53, 54, 61],
    [87, 74, 62, 60, 58, 64],
    [299, 240, 232, 225, 232, 245],
    [299, 251, 226, 227, 237, 242],
    [44, 29, 27, 26, 28, 38],
    [112, 69, 65, 61, 58, 69],
    [110, 67, 63, 59, 56, 69],
    [349, 288, 264, 259, 245, 262],
    [342, 287, 253, 248, 253, 254],
    [218, 178, 160, 142, 155, 166],
    [230, 176, 163, 142, 152, 156],
    [231, 173, 165, 142, 148, 158],
    [229, 172, 155, 138, 151, 159],
    [230, 173, 150, 141, 151, 160],
    [112, 100, 82, 83, 83, 89],
    [115, 99, 71, 79, 72, 79],
    [115, 101, 72, 76, 78, 87],
    [112, 98, 82, 85, 82, 87],
    [111, 96, 82, 83, 85, 86],
    [107, 98, 77, 77, 79, 79],
    [105, 102, 81, 77, 74, 80],
    [106, 100, 80, 76, 74, 81],
])


def mnk(m, x, y):
    """Возвращает матрицу измерений C, оператор L и вектор коэффициентов."""
    factors = np.asarray(x, dtype=float)
    if factors.ndim == 1 and m == 1:
        factors = factors[:, None]
    y = np.asarray(y, dtype=float)
    if factors.ndim != 2 or factors.shape != (y.size, m) or y.ndim != 1:
        raise ValueError("Требуются m факторов и одно значение y на наблюдение.")
    C = np.column_stack((np.ones(y.size), factors))
    if np.linalg.matrix_rank(C) < m + 1:
        raise ValueError("Столбцы C линейно зависимы.")
    # Решаем (C.T @ C) @ L = C.T, получая L = (C.T @ C)^(-1) @ C.T.
    L = np.linalg.solve(C.T @ C, C.T)
    return C, L, L @ y


def r_squared(y, predicted):
    return 1 - np.sum((y - predicted) ** 2) / np.sum((y - y.mean()) ** 2)


def quadratic_factors(x):
    return np.column_stack((x, x ** 2))


def plot_times(ax, means, theta):
    grid = np.linspace(CORES.min(), CORES.max(), 300)
    ax.scatter(CORES, means, color="#174e61", label="Среднее по 24 запросам", zorder=3)
    ax.plot(grid, theta[0] + theta[1] * grid + theta[2] * grid**2,
            color="#bd582e", label="Квадратичная модель")
    ax.set(xlabel="Количество ядер", ylabel="Время, с", xticks=CORES)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)


def main():
    y = HARVEST[:, 0]
    C, L, theta = mnk(5, HARVEST[:, 1:], y)
    print("Урожайность. Коэффициенты:", theta)
    print("R² =", r_squared(y, C @ theta))
    print("Пять факторов объясняют примерно половину разброса урожайности.")

    # Каждому измерению времени сопоставляем число ядер его столбца.
    x = np.tile(CORES, TIMES.shape[0])
    t = TIMES.ravel()
    print("Коэффициент Пирсона по всем парам:", np.corrcoef(x, t)[0, 1])
    print("Линейная связь числа ядер со временем запроса слабая и отрицательная.")
    means = TIMES.mean(axis=0)
    C, L, theta = mnk(2, quadratic_factors(CORES), means)
    print("Время запросов. Коэффициенты:", theta)
    print("R² по средним =", r_squared(means, C @ theta))
    print("Ядра | Среднее время, с | Модель, с")
    for cores, mean, fitted in zip(CORES, means, C @ theta):
        print(f"{cores:4d} | {mean:15.3f} | {fitted:9.3f}")
    print("Среднее время сначала убывает, затем растёт. Минимум среди измерений "
          "достигнут при 4 ядрах. Парабола объясняет около 80 % разброса средних.")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    plot_times(ax, means, theta)
    fig.savefig(Path(__file__).with_name("correlation.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
