import csv
import pandas as pd

with open('data/nber_business_cycle_dates.csv', 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    raw_rows = list(reader)

header = ['peak', 'trough', 'contraction_months', 'expansion_months', 'cycle_trough_to_trough_months', 'cycle_peak_to_peak_months']
data_rows = []
for row in raw_rows[2:]:
    parts = [p.strip() for p in row if p.strip()]
    if len(parts) >= 2:
        while len(parts) < 6:
            parts.append('')
        data_rows.append(parts[:6])

df = pd.DataFrame(data_rows, columns=header)
df.to_csv('data/nber_business_cycle_dates.csv', index=False)
print(f'Successfully saved NBER business cycles: {len(df)} rows')
print(df.tail(6))
