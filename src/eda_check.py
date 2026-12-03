import pandas as pd
import numpy as np

train = pd.read_csv('data/train.csv', parse_dates=['date'])
test = pd.read_csv('data/test.csv', parse_dates=['date'])
stores = pd.read_csv('data/stores.csv')
oil = pd.read_csv('data/oil.csv', parse_dates=['date'])
hol = pd.read_csv('data/holidays_events.csv', parse_dates=['date'])
trans = pd.read_csv('data/transactions.csv', parse_dates=['date'])
sub = pd.read_csv('data/sample_submission.csv')

print('train:', train.shape, train['date'].min(), '->', train['date'].max())
print('test:', test.shape, test['date'].min(), '->', test['date'].max(), 'ids:', test['id'].min(), '..', test['id'].max())
print('sub:', sub.shape, 'matches test ids:', (sub['id'] == test['id']).all())
print('stores:', train['store_nbr'].nunique(), 'families:', train['family'].nunique())
print('nulls train:', train.isna().sum().to_dict())
print('nulls test:', test.isna().sum().to_dict())
print('nulls oil:', oil.isna().sum().to_dict())

all_dates = pd.date_range(train['date'].min(), train['date'].max(), freq='D')
missing_dates = sorted(list(set(all_dates) - set(train['date'].unique())))
print('Missing dates in train:', [str(d.date()) for d in missing_dates])

store_sales = train.groupby(['store_nbr', 'date'])['sales'].sum().reset_index()
first_open = store_sales[store_sales['sales'] > 0].groupby('store_nbr')['date'].min()
print('\nStores opening after 2013-01-02:')
print(first_open[first_open > '2013-01-02'].sort_values())

merged = store_sales.merge(first_open.rename('open_date'), on='store_nbr')
closed_after_open = merged[(merged['date'] >= merged['open_date']) & (merged['sales'] == 0)]
print('\nClosed store-days after opening count:', len(closed_after_open))
print('Dates with >= 10 stores closed:\n', closed_after_open.groupby('date').size()[lambda s: s >= 10])
print('Store closed counts per store (top 10):\n', closed_after_open.groupby('store_nbr').size().sort_values(ascending=False).head(10))

last60 = train[train['date'] > '2017-06-16'].groupby(['store_nbr', 'family'])['sales'].sum()
last90 = train[train['date'] > '2017-05-17'].groupby(['store_nbr', 'family'])['sales'].sum()
last180 = train[train['date'] > '2017-02-16'].groupby(['store_nbr', 'family'])['sales'].sum()
print('\nZero-sales pairs last 60d:', (last60 == 0).sum(), '90d:', (last90 == 0).sum(), '180d:', (last180 == 0).sum())

print('\nHolidays in 2017-08:')
print(hol[(hol['date'] >= '2017-08-01') & (hol['date'] <= '2017-08-31')])

print('\nHolidays in 2016-08:')
print(hol[(hol['date'] >= '2016-08-01') & (hol['date'] <= '2016-08-31')])

sos = train[train['family'] == 'SCHOOL AND OFFICE SUPPLIES'].groupby('date')['sales'].sum()
for yr in [2015, 2016, 2017]:
    s = sos[(sos.index >= f'{yr}-07-15') & (sos.index <= f'{yr}-09-10')]
    m1 = s[s.index <= f'{yr}-08-15'].mean()
    m2 = s[(s.index >= f'{yr}-08-16') & (s.index <= f'{yr}-08-31')].mean()
    print(f'SOS {yr}: Jul15-Aug15 mean={m1:.1f}, Aug16-31 mean={m2:.1f}')

print('\nonpromotion sum before 2014-04-01:', train[train['date'] < '2014-04-01']['onpromotion'].sum())
print('onpromotion sum in test:', test['onpromotion'].sum(), 'nonzero:', (test['onpromotion'] > 0).sum())

# Earthquake check
daily = train.groupby('date')['sales'].sum()
print('\nDaily sales around 2016-04-16 earthquake:')
print('2016-04-01..15 mean:', daily['2016-04-01':'2016-04-15'].mean())
print('2016-04-16..30 mean:', daily['2016-04-16':'2016-04-30'].mean())
print('2016-05-01..15 mean:', daily['2016-05-01':'2016-05-15'].mean())
print('2016-05-16..31 mean:', daily['2016-05-16':'2016-05-31'].mean())
