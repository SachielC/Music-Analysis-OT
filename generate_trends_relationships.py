"""
Generate Figures 5, 6, 7 and correlation tables for the Trends & Relationships section.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 140

df = pd.read_csv(os.path.join(DATA_DIR, 'billboard_economic_merged_master.csv'))
df['date'] = pd.to_datetime(df['date'])

# -------------------------------------------------------------
# 1. CORRELATION HEATMAP (Figure 5)
# -------------------------------------------------------------
features = [
    'year', 'bpm', 'happiness', 'energy', 'danceability', 
    'loudness_d_b', 'acousticness', 'length_sec', 'intro_length_sec',
    'fade_out', 'is_minor', 'explicit_flag', 'weeks_at_number_one',
    'front_person_age', 'stock_index'
]

feature_labels = [
    'Year', 'Tempo (BPM)', 'Happiness (Valence)', 'Energy', 'Danceability',
    'Loudness (dB)', 'Acousticness', 'Song Length (sec)', 'Intro Length (sec)',
    'Fade Out (dummy)', 'Minor Key (dummy)', 'Explicit Lyrics', 'Weeks at #1',
    'Artist Age', 'S&P 500 Index'
]

sub = df[features].apply(pd.to_numeric, errors='coerce')
corr = sub.corr()

plt.figure(figsize=(13, 11))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', vmin=-0.8, vmax=0.8,
            xticklabels=feature_labels, yticklabels=feature_labels, linewidths=0.6,
            cbar_kws={'label': 'Pearson Correlation Coefficient (r)', 'shrink': 0.8})
plt.title('Figure 5: Correlation Heatmap of Billboard Hot 100 #1 Musical, Structural & Economic Features (1958–2025)',
          fontsize=13, fontweight='bold', pad=15)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
fig5_path = os.path.join(OUTPUT_DIR, 'fig5_feature_correlation_heatmap.png')
plt.savefig(fig5_path, dpi=200)
plt.close()
print(f"Figure 5 saved to {fig5_path}")

# Correlation Ranking Tables
unstacked = corr.unstack()
unstacked = unstacked[unstacked < 0.999].sort_values(ascending=False)
pairs_seen = set()
top_pos = []
top_neg = []

for idx, val in unstacked.items():
    pair = tuple(sorted(idx))
    if pair in pairs_seen:
        continue
    pairs_seen.add(pair)
    top_pos.append({'Feature 1': idx[0], 'Feature 2': idx[1], 'Correlation': round(val, 3)})

# Sort ascending for negative
unstacked_neg = corr.unstack().sort_values(ascending=True)
pairs_seen_neg = set()
for idx, val in unstacked_neg.items():
    pair = tuple(sorted(idx))
    if pair in pairs_seen_neg or val > 0:
        continue
    pairs_seen_neg.add(pair)
    top_neg.append({'Feature 1': idx[0], 'Feature 2': idx[1], 'Correlation': round(val, 3)})

pos_df = pd.DataFrame(top_pos[:10])
neg_df = pd.DataFrame(top_neg[:10])

pos_df.to_csv(os.path.join(OUTPUT_DIR, 'top_positive_correlations.csv'), index=False)
neg_df.to_csv(os.path.join(OUTPUT_DIR, 'top_negative_correlations.csv'), index=False)
print("Top correlations saved to CSV")

# -------------------------------------------------------------
# 2. MAJOR MUSICAL TRENDS & INFLECTIONS (Figure 6)
# -------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

inflections = [
    (1964, 'British Invasion (1964)'),
    (1977, 'Disco Era (1977)'),
    (1991, 'SoundScan Era (1991)'),
    (2010, 'Streaming Origin (~2010)')
]

annual = df.groupby('year').agg({
    'happiness': 'mean', 'energy': 'mean', 'danceability': 'mean',
    'length_sec': 'mean', 'intro_length_sec': 'mean',
    'is_minor': 'mean', 'fade_out': 'mean',
    'stock_index': 'mean', 'loudness_d_b': 'mean'
}).reset_index()

annual_roll = annual.set_index('year').rolling(3, min_periods=1).mean()

# Panel A: Audio Mood Dynamics
ax = axes[0, 0]
ax.plot(annual_roll.index, annual_roll['happiness'], color='#1f77b4', linewidth=2.5, label='Valence (Happiness)')
ax.plot(annual_roll.index, annual_roll['energy'], color='#d62728', linewidth=2.5, label='Energy')
ax.plot(annual_roll.index, annual_roll['danceability'], color='#2ca02c', linewidth=2.5, label='Danceability')
for yr, label in inflections:
    ax.axvline(yr, color='gray', linestyle=':', alpha=0.7)
ax.set_ylabel('Score (0 - 100)', fontweight='bold')
ax.set_title('(A) Audio Mood Dynamics (Valence, Energy, Danceability)', fontweight='bold', fontsize=11)
ax.legend(loc='lower left', framealpha=0.9)

# Panel B: Song Duration & Intro Length
ax = axes[0, 1]
ax2 = ax.twinx()
p1, = ax.plot(annual_roll.index, annual_roll['length_sec'], color='#8c564b', linewidth=2.5, label='Song Duration (sec)')
p2, = ax2.plot(annual_roll.index, annual_roll['intro_length_sec'], color='#e377c2', linewidth=2.0, linestyle='--', label='Intro Length (sec)')
ax.axvline(2010, color='red', linestyle='--', linewidth=1.5, label='Streaming Era Takeoff (~2010)')
ax.set_ylabel('Song Duration (sec)', color='#8c564b', fontweight='bold')
ax2.set_ylabel('Intro Length (sec)', color='#e377c2', fontweight='bold')
ax.set_title('(B) Compositional Contraction: Song Duration & Intro Length', fontweight='bold', fontsize=11)
ax.legend(handles=[p1, p2], loc='upper right', framealpha=0.9)

# Panel C: Structural Shifts (Minor Key & Fade Out)
ax = axes[1, 0]
ax.plot(annual_roll.index, annual_roll['is_minor'] * 100, color='#7f7f7f', linewidth=2.5, label='% Minor Key Tonality')
ax.plot(annual_roll.index, annual_roll['fade_out'] * 100, color='#bcbd22', linewidth=2.5, linestyle='--', label='% Songs with Fade Out')
ax.axvline(2010, color='red', linestyle='--', linewidth=1.5)
ax.set_ylabel('Percentage of #1 Songs (%)', fontweight='bold')
ax.set_xlabel('Year', fontweight='bold')
ax.set_title('(C) Structural Shifts: Minor Keys Ascendance & Fade Out Extinction', fontweight='bold', fontsize=11)
ax.legend(loc='center left', framealpha=0.9)

# Panel D: Genre Market Share Evolution
ax = axes[1, 1]
df['decade_half'] = (df['year'] // 5) * 5
top_genres = ['Pop', 'Rock', 'Funk/Soul', 'Electronic/Dance', 'Hip Hop']
genre_5yr = pd.crosstab(df['decade_half'], df['cdr_genre'], normalize='index') * 100
genre_colors = ['#1f77b4', '#e65100', '#2ca02c', '#d62728', '#9467bd']
for g, color in zip(top_genres, genre_colors):
    if g in genre_5yr.columns:
        ax.plot(genre_5yr.index, genre_5yr[g], label=g, color=color, linewidth=2.2, marker='o')
ax.set_ylabel('Share of #1 Hits (%)', fontweight='bold')
ax.set_xlabel('5-Year Period Starting', fontweight='bold')
ax.set_title('(D) Genre Evolution: Collapse of Rock & Rise of Hip Hop/Dance', fontweight='bold', fontsize=11)
ax.legend(loc='upper right', framealpha=0.9)

plt.tight_layout()
fig6_path = os.path.join(OUTPUT_DIR, 'fig6_major_musical_trends_inflections.png')
plt.savefig(fig6_path, dpi=200)
plt.close()
print(f"Figure 6 saved to {fig6_path}")

# -------------------------------------------------------------
# 3. CROSS-FEATURE RELATIONSHIPS (Figure 7)
# -------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Panel A: Song Length vs S&P 500 Index (RQ1 Hypothesis)
ax = axes[0, 0]
sub_sp = df.dropna(subset=['stock_index', 'length_sec']).copy()
r_val = sub_sp[['stock_index', 'length_sec']].corr().iloc[0, 1]
scatter = ax.scatter(sub_sp['stock_index'], sub_sp['length_sec'], c=sub_sp['year'], cmap='viridis', alpha=0.6, s=45)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Year', fontweight='bold')
m, b = np.polyfit(sub_sp['stock_index'], sub_sp['length_sec'], 1)
ax.plot(sub_sp['stock_index'], m*sub_sp['stock_index'] + b, color='red', linestyle='--', linewidth=2.2, label=f'Linear Fit (r = {r_val:.2f})')
ax.set_xlabel('Total Share Price / S&P 500 Index', fontweight='bold')
ax.set_ylabel('Song Length (seconds)', fontweight='bold')
ax.set_title('(A) Song Length vs. S&P 500 Equity Index (Testing RQ1 Hypothesis)', fontweight='bold', fontsize=11)
ax.legend(loc='lower right', framealpha=0.9)

# Panel B: Loudness vs Energy (The Loudness War)
ax = axes[0, 1]
sub_le = df.dropna(subset=['loudness_d_b', 'energy']).copy()
r_le = sub_le[['loudness_d_b', 'energy']].corr().iloc[0, 1]
scatter2 = ax.scatter(sub_le['loudness_d_b'], sub_le['energy'], c=sub_le['year'], cmap='plasma', alpha=0.6, s=45)
cbar2 = plt.colorbar(scatter2, ax=ax)
cbar2.set_label('Year', fontweight='bold')
m2, b2 = np.polyfit(sub_le['loudness_d_b'], sub_le['energy'], 1)
ax.plot(sub_le['loudness_d_b'], m2*sub_le['loudness_d_b'] + b2, color='blue', linestyle='--', linewidth=2.2, label=f'Linear Fit (r = +{r_le:.2f})')
ax.set_xlabel('Loudness (dB)', fontweight='bold')
ax.set_ylabel('Energy (0 - 100)', fontweight='bold')
ax.set_title('(B) Loudness vs. Energy: Audio Mastering & Compression (r = +0.67)', fontweight='bold', fontsize=11)
ax.legend(loc='upper left', framealpha=0.9)

# Panel C: Danceability vs Happiness Across Eras
ax = axes[1, 0]
pre = df[df['year'] < 2010]
post = df[df['year'] >= 2010]
r_pre = pre[['happiness', 'danceability']].corr().iloc[0, 1]
r_post = post[['happiness', 'danceability']].corr().iloc[0, 1]
ax.scatter(pre['happiness'], pre['danceability'], color='#1f77b4', alpha=0.45, label=f'Pre-Streaming (< 2010, r = +{r_pre:.2f})', s=40)
ax.scatter(post['happiness'], post['danceability'], color='#d62728', alpha=0.75, label=f'Streaming Era (2010-2025, r = +{r_post:.2f})', s=50, marker='^')
ax.set_xlabel('Happiness (Valence)', fontweight='bold')
ax.set_ylabel('Danceability', fontweight='bold')
ax.set_title('(C) Decoupling of Danceability & Happiness Across Technological Eras', fontweight='bold', fontsize=11)
ax.legend(loc='lower right', framealpha=0.9)

# Panel D: Distribution of Weeks at Number One by Era
ax = axes[1, 1]
df['era_group'] = pd.cut(df['year'], bins=[1958, 1980, 2000, 2010, 2026], labels=['1958-1980\n(Vinyl/Radio)', '1981-2000\n(Cassette/CD)', '2001-2010\n(iTunes/Digital)', '2011-2025\n(Streaming)'])
sns.boxplot(x='era_group', y='weeks_at_number_one', data=df, palette='Blues', ax=ax, width=0.5, boxprops=dict(alpha=0.8))
ax.set_ylabel('Weeks at Number One', fontweight='bold')
ax.set_xlabel('Technological Distribution Era', fontweight='bold')
ax.set_title('(D) Super-Hit Concentration: Distribution of Weeks at #1 by Era', fontweight='bold', fontsize=11)

plt.tight_layout()
fig7_path = os.path.join(OUTPUT_DIR, 'fig7_feature_relationships_and_sp500.png')
plt.savefig(fig7_path, dpi=200)
plt.close()
print(f"Figure 7 saved to {fig7_path}")
