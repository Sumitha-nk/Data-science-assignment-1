import pandas as pd
import numpy as np

file_path = "health care diabetes.csv"
df = pd.read_csv(file_path)

numeric_df = df.select_dtypes(include='number')

stats_table = pd.DataFrame({
    "Mean": numeric_df.mean(),
    "Median": numeric_df.median(),
    "Mode": numeric_df.mode().iloc[0],
    "Variance": numeric_df.var(),
    "Standard Deviation": numeric_df.std()
}).round(6)

print("\n================ PANDAS STATISTICAL TABLE ================\n")
print(stats_table)


data_np = numeric_df.to_numpy()

print("\n================ NUMPY OPERATIONS ================\n")

print("Min values:\n", np.nanmin(data_np, axis=0))
print("Max values:\n", np.nanmax(data_np, axis=0))

print("\nPercentiles (25,50,75):\n",
      np.nanpercentile(data_np, [25,50,75], axis=0))

mean_np = np.nanmean(data_np, axis=0)
std_np = np.nanstd(data_np, axis=0)

print("\nNumPy Mean:\n", mean_np)
print("\nNumPy Std:\n", std_np)

zscore_data = (data_np - mean_np) / std_np
print("\nZ-score sample (first 5 rows):\n", zscore_data[:5])