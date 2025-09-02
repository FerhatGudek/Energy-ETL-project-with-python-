import os
import pandas as pd
import numpy as np
from scipy import sparse
import argparse

def process_data(input_csv: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    
    df = pd.read_csv(input_csv, parse_dates=["timestamp"])
    df.set_index("timestamp", inplace=True)

    
    daily_summary = df.resample("D").agg({
        "value": ["sum", "mean", "max", "min"]
    })
    daily_summary.columns = ["_".join(col) for col in daily_summary.columns]
    csv_path = os.path.join(output_dir, "daily_summary.csv")
    daily_summary.to_csv(csv_path)

    
    df_resampled = df.resample("min").mean().ffill()

    values = df_resampled["value"].values
    window_size = 7 * 24 * 60  # 7 gün = 10080 dakika

    if len(values) < window_size:
        raise ValueError("En az 7 günlük veri gerekli.")

    X = np.lib.stride_tricks.sliding_window_view(values, window_shape=window_size)
    npz_path = os.path.join(output_dir, "features_7day.npz")
    sparse.save_npz(npz_path, sparse.csr_matrix(X))
#numpy.lib.stride_tricks, NumPy'nin bir alt modülüdür ve bir dizinin (array) bellek düzenini değiştirmeden, yeni "görünümler" (views) oluşturmaya yarayan araçlar sunar
    print("Günlük özet CSV dosyası:", csv_path)
    print("7 günlük öznitelik vektörleri (npz):", npz_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_csv", required=True, help="Girdi CSV dosyası")
    parser.add_argument("--out-dir", dest="output_dir", required=True, help="Çıktı klasörü")
    args = parser.parse_args()

    process_data(args.input_csv, args.output_dir)

# bu kod yapay zekadan da yardım alınarak yapılmıştır !