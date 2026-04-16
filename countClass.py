import pandas as pd
import numpy as np
df = pd.read_csv('./data_preprocessed_final.csv', low_memory=False)

print(df['Label'].value_counts())