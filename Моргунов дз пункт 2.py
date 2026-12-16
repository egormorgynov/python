import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

df = pd.read_excel('Wine.xlsx', sheet_name='Wine', nrows=178)

df = df[['target', 'alcohol', 'hue']]
print(df.isna().sum())
df = df.dropna()

alcohol = df['alcohol']
hue = df['hue']

group0 = alcohol[df['target'] == 0]
group1 = alcohol[df['target'] == 1]
group2 = alcohol[df['target'] == 2]


for name, x in [('Все', alcohol), ('Класс 0', group0),
                ('Класс 1', group1), ('Класс 2', group2)]:

    print(name)
    print(x.describe())
    print('Мода', x.mode())
    print('Дисперсия', x.var())
    print('Размах', x.max() - x.min())
    print('Асимметрия', x.skew())
    print('Эксцесс', x.kurt())

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1

    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    print('IQR', iqr)
    print('Выбросы', ((x < low) | (x > high)).sum())


df['alcohol_group'] = pd.cut(
    alcohol,
    bins=[0, 12.5, 13.5, 20],
    labels=['Низкое', 'Среднее', 'Высокое']
)

table = pd.crosstab(df['target'], df['alcohol_group'])
print(table)
print(pd.crosstab(df['target'], df['alcohol_group'], normalize='index') * 100)


chi2, p, dof, expected = stats.chi2_contingency(table)

print('Хи-квадрат', chi2)
print('Степени свободы', dof)
print('Минимальная ожидаемая частота', expected.min())
print('p-value', p)


print('Пирсон', alcohol.corr(hue, method='pearson'))
print('Спирмен', alcohol.corr(hue, method='spearman'))
print('Кендалл', alcohol.corr(hue, method='kendall'))


reg = stats.linregress(hue, alcohol)
print('Коэффициент регрессии', reg.slope)


s0, p0 = stats.shapiro(group0)
s1, p1 = stats.shapiro(group1)

print('Шапиро класс 0', p0)
print('Шапиро класс 1', p1)


u, p = stats.mannwhitneyu(group0, group1, alternative='two-sided')

print('U', u)
print('p-value', p)


plt.hist([group0, group1], bins=10, density=True,
         label=['Класс 0', 'Класс 1'])
plt.xlabel('Alcohol')
plt.ylabel('Плотность')
plt.legend()
plt.show()