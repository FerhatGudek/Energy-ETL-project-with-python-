import pandas as pd
import numpy as np


timestamps = pd.date_range(start="2025-01-01", periods=60*24*10, freq="T")
values = np.random.uniform(2, 10, size=len(timestamps))

df = pd.DataFrame({"timestamp": timestamps, "value": values})
df.to_csv("raw.csv", index=False)

print("raw.csv dosyası oluşturuldu.")
