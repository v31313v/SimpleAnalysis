
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math


# 1. Получить Dataset (данные)

np.random.seed(42)
random_data = np.random.randint(-10000, 10001, size=1000)
data_series = pd.Series(random_data)


# 2. Рассчитать стандартные числовые характеристики


min_val = data_series.min()
value_counts = data_series.value_counts()
repeated_count = (value_counts > 1).sum()
max_val = data_series.max()
sum_val = data_series.sum()
std_val = data_series.std()


print("СТАНДАРТНЫЕ ЧИСЛОВЫЕ ХАРАКТЕРИСТИКИ НАБОРА ДАННЫХ")
print(f"Минимальное значение: {min_val}")
print(f"Количество повторяющихся значений: {repeated_count}")
print(f"Максимальное значение: {max_val}")
print(f"Сумма чисел: {sum_val}")
print(f"Среднеквадратическое отклонение: {std_val:.2f}")



# 3. Визуализировать данные по заданным критериям


# 3.1. Линейный график
plt.figure(figsize=(10, 5))
plt.plot(data_series.values, color='steelblue', linewidth=0.8)
plt.title('Линейный график исходных данных')
plt.xlabel('Индекс')
plt.ylabel('Значение')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 3.2. Гистограмма
rounded_data = np.round(data_series.values, -2)

plt.figure(figsize=(10, 6))
plt.hist(rounded_data, bins=40, color='coral', edgecolor='black', alpha=0.7)
plt.title('Гистограмма данных (округление до сотен)')
plt.xlabel('Округлённое значение')
plt.ylabel('Частота')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# 4. Сформировать Dataframe из данных Series


df = pd.DataFrame()
df['Исходные'] = data_series.values
# Столбец с сортировкой по возрастанию
df['По возрастанию'] = data_series.sort_values(ascending=True).values
# Столбец с сортировкой по убыванию
df['По убыванию'] = data_series.sort_values(ascending=False).values


# 5. Визуализировать данные промежуточного анализа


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