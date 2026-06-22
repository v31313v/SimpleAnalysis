
import subprocess
import sys

for lib in ["numpy", "pandas", "matplotlib"]:
    try:
        __import__(lib)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", lib])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math


# 1. Получить Dataset (данные)

np.random.seed(42)
random_data = np.random.randint(-10000, 10001, size=1000)
data_series = pd.Series(random_data)


print("ФРАГМЕНТ СГЕНЕРИРОВАННЫХ ДАННЫХ")
print("Первые 10 значений:")
print(data_series.head(10).to_string(index=False))
print("\nПоследние 10 значений:")
print(data_series.tail(10).to_string(index=False))



def clean_data(series):

    print("ОЧИСТКА ДАННЫХ")

    initial = len(series)

    if not pd.api.types.is_integer_dtype(series):
        series = series.fillna(0).astype(int)

    mask = (series < -10000) | (series > 10000)
    if mask.sum() > 0:
        series = series[~mask]

    if series.isnull().sum() > 0:
        series = series.fillna(series.median())

    dup = series.duplicated().sum()
    print(f"Дубликатов: {dup}")
    print(f"Элементов после очистки: {len(series)} (удалено: {initial - len(series)})")
    return series


data_series = clean_data(data_series)

# 2. Рассчитать стандартные числовые характеристики

min_val = data_series.min()
max_val = data_series.max()
sum_val = data_series.sum()
std_val = data_series.std()

value_counts = data_series.value_counts()
repeated_count = (value_counts > 1).sum()

print("СТАНДАРТНЫЕ ЧИСЛОВЫЕ ХАРАКТЕРИСТИКИ")
print(f"Минимальное значение: {min_val}")
print(f"Максимальное значение: {max_val}")
print(f"Сумма чисел: {sum_val}")
print(f"Среднеквадратическое отклонение: {std_val:.2f}")
print(f"Количество повторяющихся значений: {repeated_count}")

# 3. Визуализация данных

# 3.1 Линейный график
plt.figure(figsize=(10, 5))
plt.plot(data_series.values, color='steelblue', linewidth=0.8)
plt.title('Линейный график исходных данных')
plt.xlabel('Индекс')
plt.ylabel('Значение')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 3.2 Гистограмма (округление до сотен)
rounded_data = np.round(data_series.values, -2)

plt.figure(figsize=(10, 6))
plt.hist(rounded_data, bins=40, color='coral', edgecolor='black', alpha=0.7)
plt.title('Гистограмма данных (округление до сотен)')
plt.xlabel('Округлённое значение')
plt.ylabel('Частота')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# 4. Сформировать DataFrame

df = pd.DataFrame()
df['Исходные'] = data_series.values
df['По возрастанию'] = data_series.sort_values(ascending=True).values
df['По убыванию'] = data_series.sort_values(ascending=False).values


print("DATAFRAME (первые 10 строк)")
print(df.head(10).to_string())



# 5. Визуализация промежуточного анализа

plt.figure(figsize=(10, 6))
plt.plot(df.index, df['По возрастанию'], color='green', linewidth=0.6, label='По возрастанию')
plt.plot(df.index, df['По убыванию'], color='red', linewidth=0.6, label='По убыванию')
plt.title('Отсортированные значения: по возрастанию и убыванию')
plt.xlabel('Порядковый номер')
plt.ylabel('Значение')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# 6. Тестирование


print("ТЕСТИРОВАНИЕ МОДУЛЕЙ")

# Тест 1: генерация
t1 = np.random.randint(-10000, 10001, size=1000)
assert len(t1) == 1000
assert t1.min() >= -10000
assert t1.max() <= 10000
print("[PASS] Тест 1: генерация данных")

# Тест 2: очистка
t2 = pd.Series([-15000, 0, 500, None, 9999])
t2_clean = clean_data(t2)
assert len(t2_clean) == 4
assert t2_clean.isnull().sum() == 0
print("[PASS] Тест 2: очистка данных")

# Тест 3: статистики
t3 = pd.Series([1, 2, 2, 3, 4, 4, 5])
assert t3.min() == 1
assert t3.max() == 5
assert t3.sum() == 21
assert (t3.value_counts() > 1).sum() == 2
print("[PASS] Тест 3: расчёт статистик")

# Тест 4: DataFrame
t4 = pd.DataFrame()
t4['Исходные'] = t3.values
t4['По возрастанию'] = t3.sort_values(ascending=True).values
t4['По убыванию'] = t3.sort_values(ascending=False).values
assert list(t4['По возрастанию']) == [1, 2, 2, 3, 4, 4, 5]
assert list(t4['По убыванию']) == [5, 4, 4, 3, 2, 2, 1]
print("[PASS] Тест 4: формирование DataFrame")
print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ")
