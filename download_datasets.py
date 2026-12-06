"""
Script to download all datasets required for the Recession Pop / Billboard 587 Project.
"""

import os
import sys
import time
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

DATASETS = [
    # 1. Primary Billboard Hot 100 Number Ones (TidyTuesday 2025-08-26 by Chris Dalla Riva)
    {
        "filename": "billboard_number_ones_1958_2025.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-08-26/billboard.csv",
        "description": "Primary dataset: Billboard Hot 100 Number Ones (1958-2025) with audio features, lyrics, genre, bpm, energy, danceability, happiness, keys"
    },
    {
        "filename": "billboard_topics.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2025/2025-08-26/topics.csv",
        "description": "Lyrical topics lookup table from Chris Dalla Riva's database"
    },
    # 2. Economic Datasets (FRED & NBER)
    {
        "filename": "fred_unemployment_unrate.csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE",
        "description": "FRED Civilian Unemployment Rate (Monthly, Percent)"
    },
    {
        "filename": "fred_cpi_cpiaucsl.csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL",
        "description": "FRED Consumer Price Index for All Urban Consumers (Monthly CPI)"
    },
    {
        "filename": "fred_consumer_sentiment_umcsent.csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UMCSENT",
        "description": "University of Michigan Consumer Sentiment Index (Monthly)"
    },
    {
        "filename": "fred_nber_recessions_usrec.csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC",
        "description": "FRED NBER-based Recession Indicators (Monthly binary indicator: 1 = recession, 0 = expansion)"
    },
    {
        "filename": "fred_sp500.csv",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
        "description": "FRED S&P 500 Daily Index (referenced in RQ1 proposal for song length vs S&P 500)"
    },
    # 3. Supplementary Broader Music Datasets
    {
        "filename": "top_10000_spotify_1960_now.csv",
        "url": "https://raw.githubusercontent.com/ugurst/music-recommendation-system/main/top_10000_1960-now.csv",
        "description": "Top 10,000 Spotify Songs 1960-Now with audio features and popularity scores"
    },
    {
        "filename": "music_dataset_1950_2019_tcc_ceds.csv",
        "url": "https://raw.githubusercontent.com/ovonmizener/project4-databootcamp/main/Resources/tcc_ceds_music.csv",
        "description": "Music Dataset 1950-2019 (Saurabh Shahane / Luan Moura et al.) with lyrics, mood scores, and genre"
    },
    {
        "filename": "billboard_hot100_weekly_1958_2021.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-09-14/billboard.csv",
        "description": "Complete weekly Billboard Hot 100 rankings history (1958-2021)"
    },
    {
        "filename": "billboard_audio_features_1958_2021.csv",
        "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-09-14/audio_features.csv",
        "description": "Spotify audio features for Billboard Hot 100 charting tracks (1958-2021)"
    }
]

def download_file(item):
    filename = item["filename"]
    url = item["url"]
    dest_path = os.path.join(DATA_DIR, filename)
    print(f"\n--- Downloading: {filename} ---")
    print(f"URL: {url}")
    print(f"Desc: {item['description']}")
    
    t0 = time.time()
    try:
        response = requests.get(url, headers=HEADERS, stream=True, timeout=30)
        response.raise_for_status()
        
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
                    
        elapsed = time.time() - t0
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"SUCCESS: Saved {filename} ({size_mb:.2f} MB in {elapsed:.1f}s)")
        
        # Verify CSV
        try:
            df = pd.read_csv(dest_path, nrows=5)
            print(f"Verified CSV: columns={len(df.columns)}, preview columns={list(df.columns[:6])}")
        except Exception as e_csv:
            print(f"CSV read check note: {e_csv}")
            
        return True, size_mb
    except Exception as e:
        print(f"ERROR downloading {filename}: {e}")
        return False, 0.0

def main():
    print(f"Downloading datasets into {DATA_DIR}...")
    results = []
    for item in DATASETS:
        success, size = download_file(item)
        results.append((item["filename"], success, size))
        
    print("\n" + "="*60)
    print("DOWNLOAD SUMMARY")
    print("="*60)
    for name, success, size in results:
        status_str = f"OK ({size:.2f} MB)" if success else "FAILED"
        print(f" - {name:<40} : {status_str}")

if __name__ == "__main__":
    main()
