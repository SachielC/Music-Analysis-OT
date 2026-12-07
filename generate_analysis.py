"""
Script to execute the 3 Next Steps:
1. Preprocess & join Billboard Number Ones with FRED economic indicators.
2. Generate the four visual trendline figures.
3. Compute regression tables (OLS and era interaction models).
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 150

print("--- STEP 1: Preprocessing & Data Integration ---")

# 1. Load Primary Song Data
songs_path = os.path.join(DATA_DIR, "billboard_number_ones_1958_2025.csv")
df_songs = pd.read_csv(songs_path)
df_songs['date'] = pd.to_datetime(df_songs['date'], utc=True).dt.tz_localize(None)
df_songs['year'] = df_songs['date'].dt.year
df_songs['year_month'] = df_songs['date'].dt.to_period('M').astype(str)

# Handle minor missing values in audio metrics
audio_cols = ['bpm', 'happiness', 'energy', 'danceability', 'loudness_d_b', 'acousticness', 'length_sec']
for col in audio_cols:
    if col in df_songs.columns:
        df_songs[col] = pd.to_numeric(df_songs[col], errors='coerce')
        df_songs[col] = df_songs[col].fillna(df_songs[col].median())

# Binary minor key flag
df_songs['is_minor'] = df_songs['simplified_key'].astype(str).str.endswith('m').astype(int)

# Binary explicit flag
df_songs['explicit_flag'] = pd.to_numeric(df_songs['explicit'], errors='coerce').fillna(0).astype(int)

# 2. Load Economic Data
unrate = pd.read_csv(os.path.join(DATA_DIR, "fred_unrate.csv"))
unrate['year_month'] = pd.to_datetime(unrate['observation_date']).dt.to_period('M').astype(str)
unrate['unemployment_rate'] = pd.to_numeric(unrate['UNRATE'], errors='coerce')
unrate['unemp_yoy_change'] = unrate['unemployment_rate'] - unrate['unemployment_rate'].shift(12)

cpi = pd.read_csv(os.path.join(DATA_DIR, "fred_cpiaucsl.csv"))
cpi['year_month'] = pd.to_datetime(cpi['observation_date']).dt.to_period('M').astype(str)
cpi['cpi'] = pd.to_numeric(cpi['CPIAUCSL'], errors='coerce')
cpi['inflation_yoy'] = (cpi['cpi'] - cpi['cpi'].shift(12)) / cpi['cpi'].shift(12) * 100

sent = pd.read_csv(os.path.join(DATA_DIR, "fred_umcsent.csv"))
sent['year_month'] = pd.to_datetime(sent['observation_date']).dt.to_period('M').astype(str)
sent['consumer_sentiment'] = pd.to_numeric(sent['UMCSENT'], errors='coerce')

rec = pd.read_csv(os.path.join(DATA_DIR, "fred_usrec.csv"))
rec['year_month'] = pd.to_datetime(rec['observation_date']).dt.to_period('M').astype(str)
rec['recession'] = pd.to_numeric(rec['USREC'], errors='coerce')

sp500 = pd.read_csv(os.path.join(DATA_DIR, "fred_sp500_monthly_1960_present.csv"))
sp500['year_month'] = pd.to_datetime(sp500['observation_date']).dt.to_period('M').astype(str)
sp500['stock_index'] = pd.to_numeric(sp500['SPASTT01USM661N'], errors='coerce')
sp500['stock_yoy_change'] = (sp500['stock_index'] - sp500['stock_index'].shift(12)) / sp500['stock_index'].shift(12) * 100

# Merge economic features
econ_df = unrate[['year_month', 'unemployment_rate', 'unemp_yoy_change']]
econ_df = econ_df.merge(cpi[['year_month', 'cpi', 'inflation_yoy']], on='year_month', how='left')
econ_df = econ_df.merge(sent[['year_month', 'consumer_sentiment']], on='year_month', how='left')
econ_df = econ_df.merge(rec[['year_month', 'recession']], on='year_month', how='left')
econ_df = econ_df.merge(sp500[['year_month', 'stock_index', 'stock_yoy_change']], on='year_month', how='left')

# Merge song level master
master_df = df_songs.merge(econ_df, on='year_month', how='left')

# Era flags
master_df['time_trend'] = (master_df['date'] - master_df['date'].min()).dt.days / 365.25
master_df['time_trend_sq'] = master_df['time_trend'] ** 2
master_df['streaming_era'] = (master_df['date'] >= '2012-03-01').astype(int)

# Group lyrical topics into primary clusters
def cluster_topic(t):
    t_str = str(t).lower()
    if any(k in t_str for k in ['party', 'dance', 'celebrat', 'club', 'escap']):
        return 'Party & Escapism'
    elif any(k in t_str for k in ['heartbreak', 'breakup', 'loss', 'pain', 'sad', 'cheating']):
        return 'Heartbreak & Pain'
    elif any(k in t_str for k in ['love', 'romance', 'crush', 'devotion', 'affection']):
        return 'Romantic Love'
    elif any(k in t_str for k in ['swagger', 'money', 'wealth', 'fame', 'success', 'flex']):
        return 'Swagger & Wealth'
    else:
        return 'Other / Storytelling'

master_df['topic_cluster'] = master_df['lyrical_topic'].apply(cluster_topic)

# Save Master Dataset
master_csv_path = os.path.join(DATA_DIR, "billboard_economic_merged_master.csv")
master_df.to_csv(master_csv_path, index=False)
print(f"Master merged dataset saved to {master_csv_path} ({len(master_df)} songs)")

# Monthly aggregation for time series analysis
monthly_audio = master_df.groupby('year_month').agg({
    'happiness': 'mean',
    'energy': 'mean',
    'danceability': 'mean',
    'bpm': 'mean',
    'length_sec': 'mean',
    'acousticness': 'mean',
    'is_minor': 'mean',
    'explicit_flag': 'mean',
    'song': 'count'
}).rename(columns={'song': 'number_one_songs_count'}).reset_index()

monthly_master = monthly_audio.merge(econ_df, on='year_month', how='left')
monthly_master['date'] = pd.to_datetime(monthly_master['year_month'] + '-01')
monthly_master = monthly_master.sort_values('date').reset_index(drop=True)
monthly_master['streaming_era'] = (monthly_master['date'] >= '2012-03-01').astype(int)
monthly_master['time_trend'] = (monthly_master['date'] - monthly_master['date'].min()).dt.days / 365.25
monthly_master['time_trend_sq'] = monthly_master['time_trend'] ** 2

monthly_csv_path = os.path.join(DATA_DIR, "billboard_economic_monthly.csv")
monthly_master.to_csv(monthly_csv_path, index=False)
print(f"Monthly time-series dataset saved to {monthly_csv_path} ({len(monthly_master)} months)")

# Annual aggregation for smoothed trendlines
annual_master = master_df.groupby('year').agg({
    'happiness': 'mean',
    'energy': 'mean',
    'danceability': 'mean',
    'bpm': 'mean',
    'length_sec': 'mean',
    'acousticness': 'mean',
    'is_minor': 'mean',
    'explicit_flag': 'mean',
    'unemployment_rate': 'mean',
    'consumer_sentiment': 'mean',
    'inflation_yoy': 'mean',
    'recession': 'max',
    'song': 'count'
}).rename(columns={'song': 'number_one_songs_count'}).reset_index()


print("\n--- STEP 2: Generating 4 Visual Trendline Figures ---")

# Precompute NBER recession periods for plotting
rec_spans = []
in_rec = False
start_date = None
for idx, row in monthly_master.iterrows():
    if row['recession'] == 1 and not in_rec:
        in_rec = True
        start_date = row['date']
    elif row['recession'] == 0 and in_rec:
        in_rec = False
        rec_spans.append((start_date, row['date']))
if in_rec:
    rec_spans.append((start_date, monthly_master['date'].iloc[-1]))

# FIGURE 1: Macro Audio Mood Trends & Economic Downturns
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})

for s, e in rec_spans:
    ax1.axvspan(s, e, color='lightgray', alpha=0.55, label='NBER Recession' if s == rec_spans[0][0] else "")
    ax2.axvspan(s, e, color='lightgray', alpha=0.55)

# Rolling 3-year (36 month) averages
roll = monthly_master.set_index('date').rolling('1095D', min_periods=6).mean(numeric_only=True)

ax1.plot(roll.index, roll['happiness'], color='#1f77b4', linewidth=2.5, label='Valence (Happiness)')
ax1.plot(roll.index, roll['energy'], color='#d62728', linewidth=2.5, label='Energy')
ax1.plot(roll.index, roll['danceability'], color='#2ca02c', linewidth=2.5, label='Danceability')
ax1.set_ylabel('Audio Mood Score (0 - 100)', fontsize=12, fontweight='bold')
ax1.set_title('Figure 1: Long-Term Macro Trendline of Popular Music Mood vs. Economic Downturns (1958–2025)\n(Shaded areas denote NBER Recessions; 3-Year Rolling Means of Billboard #1 Hits)', fontsize=13, fontweight='bold', pad=12)
ax1.legend(loc='lower left', frameon=True, framealpha=0.9)
ax1.set_ylim(35, 90)

ax2_twin = ax2.twinx()
p1, = ax2.plot(monthly_master['date'], monthly_master['unemployment_rate'], color='#4a148c', linewidth=2.0, label='Civilian Unemployment Rate (%)')
p2, = ax2_twin.plot(monthly_master['date'], monthly_master['consumer_sentiment'], color='#e65100', linewidth=1.8, linestyle='--', label='Univ. of Michigan Consumer Sentiment')
ax2.set_ylabel('Unemployment Rate (%)', color='#4a148c', fontsize=11, fontweight='bold')
ax2_twin.set_ylabel('Consumer Sentiment Index', color='#e65100', fontsize=11, fontweight='bold')
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.legend(handles=[p1, p2], loc='upper right', frameon=True, framealpha=0.9)
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
fig1_path = os.path.join(OUTPUT_DIR, "fig1_macro_audio_economic_trends.png")
plt.savefig(fig1_path, dpi=200)
plt.close()
print(f"Figure 1 saved to {fig1_path}")


# FIGURE 2: Compositional Shifts (Duration & BPM, Key & Acousticness)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

for s, e in rec_spans:
    ax1.axvspan(s, e, color='lightgray', alpha=0.55)
    ax2.axvspan(s, e, color='lightgray', alpha=0.55)

# Panel A: Song Length (seconds) and Tempo (BPM)
ax1_twin = ax1.twinx()
p1, = ax1.plot(roll.index, roll['length_sec'], color='#8c564b', linewidth=2.5, label='Song Duration (seconds)')
p2, = ax1_twin.plot(roll.index, roll['bpm'], color='#e377c2', linewidth=2.0, linestyle='-.', label='Tempo (BPM)')
ax1.axvline(pd.to_datetime('2012-03-01'), color='black', linestyle=':', linewidth=1.5, label='Streaming Era Begins (2012)')
ax1.set_ylabel('Duration (Seconds)', color='#8c564b', fontsize=11, fontweight='bold')
ax1_twin.set_ylabel('Tempo (BPM)', color='#e377c2', fontsize=11, fontweight='bold')
ax1.set_title('Figure 2: Compositional Architecture Over Time — Song Duration, Tempo, Key, and Acousticness\n(Demonstrating Streaming-Era Contraction and Minor-Key Ascendance)', fontsize=13, fontweight='bold', pad=12)
ax1.legend(handles=[p1, p2], loc='upper left', frameon=True, framealpha=0.9)

# Panel B: Minor Key % and Acousticness
p3, = ax2.plot(roll.index, roll['is_minor'] * 100, color='#7f7f7f', linewidth=2.3, label='% Minor Key (Darker Tonality)')
p4, = ax2.plot(roll.index, roll['acousticness'], color='#bcbd22', linewidth=2.3, linestyle='--', label='Acousticness Score (0-100)')
ax2.set_ylabel('Percent / Score (%)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.legend(handles=[p3, p4], loc='upper right', frameon=True, framealpha=0.9)
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
fig2_path = os.path.join(OUTPUT_DIR, "fig2_compositional_trends_duration_bpm.png")
plt.savefig(fig2_path, dpi=200)
plt.close()
print(f"Figure 2 saved to {fig2_path}")


# FIGURE 3: Lyrical Content & Cultural Topics Over Time
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

for s, e in rec_spans:
    ax1.axvspan(s, e, color='lightgray', alpha=0.55)
    ax2.axvspan(s, e, color='lightgray', alpha=0.55)

# Panel A: Explicit Lyrics %
annual_dates = pd.to_datetime(annual_master['year'].astype(str) + '-07-01')
ax1.plot(annual_dates, annual_master['explicit_flag'] * 100, color='#d62728', marker='o', linewidth=2.2, label='% Explicit Lyrics in #1 Hits')
ax1.axvline(pd.to_datetime('2012-03-01'), color='black', linestyle=':', linewidth=1.5, label='Streaming Era Begins (2012)')
ax1.set_ylabel('% Explicit Content', fontsize=11, fontweight='bold')
ax1.set_title('Figure 3: Cultural Evolution of Billboard #1 Lyrics — Explicitness and Lyrical Topic Shares\n(Shaded areas denote NBER Recessions)', fontsize=13, fontweight='bold', pad=12)
ax1.legend(loc='upper left', frameon=True, framealpha=0.9)
ax1.set_ylim(-2, 100)

# Panel B: Lyrical Topics Share by Decade/Year
topic_yr = master_df.groupby(['year', 'topic_cluster']).size().unstack(fill_value=0)
topic_yr_pct = topic_yr.div(topic_yr.sum(axis=1), axis=0) * 100
topic_roll = topic_yr_pct.rolling(5, min_periods=2).mean(numeric_only=True)
topic_dates = pd.to_datetime(topic_roll.index.astype(str) + '-07-01')

for col in ['Party & Escapism', 'Heartbreak & Pain', 'Romantic Love', 'Swagger & Wealth']:
    if col in topic_roll.columns:
        ax2.plot(topic_dates, topic_roll[col], linewidth=2.2, label=f'Topic: {col}')

ax2.set_ylabel('Topic Share (% of #1 Hits)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', frameon=True, framealpha=0.9)
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
fig3_path = os.path.join(OUTPUT_DIR, "fig3_lyrical_topics_and_explicitness.png")
plt.savefig(fig3_path, dpi=200)
plt.close()
print(f"Figure 3 saved to {fig3_path}")


# FIGURE 4: Detrended Anomaly & The 2008 Great Recession Case Study
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Panel A: Detrended Danceability Anomaly
# Estimate quadratic trend
time_fit = np.polyfit(monthly_master['time_trend'], monthly_master['danceability'], 2)
trend_vals = np.polyval(time_fit, monthly_master['time_trend'])
monthly_master['danceability_residual'] = monthly_master['danceability'] - trend_vals

for s, e in rec_spans:
    ax1.axvspan(s, e, color='lightgray', alpha=0.55)

ax1.plot(monthly_master['date'], monthly_master['danceability_residual'], color='#2ca02c', alpha=0.4, label='Monthly Residual')
roll_res = monthly_master.set_index('date')['danceability_residual'].rolling('730D', min_periods=4).mean()
ax1.plot(roll_res.index, roll_res, color='#1b5e20', linewidth=2.5, label='2-Yr Rolling Residual Anomaly')
ax1.axhline(0, color='red', linestyle='--', linewidth=1.2)
ax1.set_ylabel('Danceability Anomaly (Detrended Residual)', fontsize=11, fontweight='bold')
ax1.set_xlabel('Year', fontsize=11, fontweight='bold')
ax1.set_title('(A) Detrended Danceability Anomaly Across Business Cycles (1958–2025)', fontsize=11, fontweight='bold')
ax1.legend(loc='upper left', frameon=True, framealpha=0.9)

# Panel B: Zoom-in Event Study on the 2008 Great Recession
sub_08 = monthly_master[(monthly_master['date'] >= '2006-01-01') & (monthly_master['date'] <= '2013-12-31')].copy()
ax2_twin = ax2.twinx()

p1, = ax2.plot(sub_08['date'], sub_08['danceability'].rolling(3, min_periods=1).mean(), color='#2ca02c', linewidth=2.3, label='Danceability')
p2, = ax2.plot(sub_08['date'], sub_08['energy'].rolling(3, min_periods=1).mean(), color='#d62728', linewidth=2.3, linestyle='-.', label='Energy')
p3, = ax2_twin.plot(sub_08['date'], sub_08['unemployment_rate'], color='#4a148c', linewidth=2.5, linestyle='--', label='Unemployment Rate (%)')

# Shade 2007-12 to 2009-06
ax2.axvspan(pd.to_datetime('2007-12-01'), pd.to_datetime('2009-06-30'), color='lightgray', alpha=0.6, label='Great Recession')
ax2.set_ylabel('Audio Score (Danceability / Energy)', fontsize=11, fontweight='bold')
ax2_twin.set_ylabel('Civilian Unemployment Rate (%)', color='#4a148c', fontsize=11, fontweight='bold')
ax2.set_xlabel('Year', fontsize=11, fontweight='bold')
ax2.set_title('(B) The "Recession Pop" Phenomenon During the Great Recession (2006–2013)', fontsize=11, fontweight='bold')
ax2.legend(handles=[p1, p2, p3], loc='upper left', frameon=True, framealpha=0.9)

plt.tight_layout()
fig4_path = os.path.join(OUTPUT_DIR, "fig4_recession_event_studies_and_detrending.png")
plt.savefig(fig4_path, dpi=200)
plt.close()
print(f"Figure 4 saved to {fig4_path}")


print("\n--- STEP 3: Econometric Regression Analysis & Hypothesis Testing ---")

# Sample splits
df_rq1 = master_df[(master_df['year'] >= 1958) & (master_df['year'] <= 2019)].copy()
df_full = master_df.copy()

print(f"RQ1 sample (1958-2019): {len(df_rq1)} songs")
print(f"Full sample (1958-2025): {len(df_full)} songs")

# Regression 1: Audio Mood ~ Recession Indicator + Secular Trend (RQ1)
models_rq1 = {}
dependent_vars = ['happiness', 'energy', 'danceability', 'bpm']

print("\n" + "="*80)
print("TABLE 1: RQ1 HISTORICAL RECESSION EFFECT ON AUDIO MOOD (1958–2019)")
print("Model: Metric ~ Recession + Time_Trend + Time_Trend^2")
print("="*80)

results_table_1 = []
for var in dependent_vars:
    formula = f"{var} ~ recession + time_trend + time_trend_sq"
    fit = smf.ols(formula, data=df_rq1).fit()
    models_rq1[var] = fit
    rec_coef = fit.params['recession']
    rec_se = fit.bse['recession']
    rec_pval = fit.pvalues['recession']
    trend_coef = fit.params['time_trend']
    trend_pval = fit.pvalues['time_trend']
    r2 = fit.rsquared
    results_table_1.append({
        'Dependent Var': var.capitalize(),
        'Recession Coef': f"{rec_coef:.3f}",
        'Recession SE': f"({rec_se:.3f})",
        'Recession p-value': f"{rec_pval:.4f}",
        'Trend Coef': f"{trend_coef:.3f}",
        'Trend p-value': f"{trend_pval:.4f}",
        'R-squared': f"{r2:.4f}"
    })

t1_df = pd.DataFrame(results_table_1)
print(t1_df.to_string(index=False))

# Regression 2: Continuous Macro Drivers (Unemployment YoY & Consumer Sentiment)
print("\n" + "="*80)
print("TABLE 2: RQ1 CONTINUOUS ECONOMIC DRIVERS (1958–2019)")
print("Model: Metric ~ Unemployment_YoY_Change + Consumer_Sentiment + Time_Trend + Time_Trend^2")
print("="*80)

results_table_2 = []
for var in dependent_vars:
    sub = df_rq1.dropna(subset=[var, 'unemp_yoy_change', 'consumer_sentiment'])
    formula = f"{var} ~ unemp_yoy_change + consumer_sentiment + time_trend + time_trend_sq"
    fit = smf.ols(formula, data=sub).fit()
    results_table_2.append({
        'Dependent Var': var.capitalize(),
        'Unemp YoY Coef': f"{fit.params['unemp_yoy_change']:.3f}",
        'Unemp p-val': f"{fit.pvalues['unemp_yoy_change']:.4f}",
        'Sent Coef': f"{fit.params['consumer_sentiment']:.3f}",
        'Sent p-val': f"{fit.pvalues['consumer_sentiment']:.4f}",
        'R-squared': f"{fit.rsquared:.4f}"
    })

t2_df = pd.DataFrame(results_table_2)
print(t2_df.to_string(index=False))

# Regression 3: RQ3 Streaming Era Interaction Model (1958–2025)
print("\n" + "="*80)
print("TABLE 3: RQ3 STREAMING ERA INTERACTION MODEL (1958–2025)")
print("Model: Metric ~ Recession * Streaming_Era + Time_Trend + Time_Trend^2")
print("="*80)

results_table_3 = []
for var in dependent_vars:
    sub = df_full.dropna(subset=[var, 'recession', 'streaming_era'])
    formula = f"{var} ~ recession * streaming_era + time_trend + time_trend_sq"
    fit = smf.ols(formula, data=sub).fit()
    results_table_3.append({
        'Dependent Var': var.capitalize(),
        'Recession Coef': f"{fit.params['recession']:.3f}",
        'Recession p-val': f"{fit.pvalues['recession']:.4f}",
        'Streaming Coef': f"{fit.params['streaming_era']:.3f}",
        'Streaming p-val': f"{fit.pvalues['streaming_era']:.4f}",
        'Interaction (Rec*Stream)': f"{fit.params['recession:streaming_era']:.3f}",
        'Interaction p-val': f"{fit.pvalues['recession:streaming_era']:.4f}",
        'R-squared': f"{fit.rsquared:.4f}"
    })

t3_df = pd.DataFrame(results_table_3)
print(t3_df.to_string(index=False))

# Save regression tables to CSV
t1_df.to_csv(os.path.join(OUTPUT_DIR, "table1_rq1_recession_audio.csv"), index=False)
t2_df.to_csv(os.path.join(OUTPUT_DIR, "table2_rq1_macro_drivers.csv"), index=False)
t3_df.to_csv(os.path.join(OUTPUT_DIR, "table3_rq3_streaming_interaction.csv"), index=False)
print(f"\nAll regression summary tables saved to {OUTPUT_DIR}")
