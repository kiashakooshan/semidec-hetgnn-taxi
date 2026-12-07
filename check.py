import pandas as pd
df = pd.read_csv(r"C:\Users\SARIR\Downloads\taxi_2016-04-05.csv")
print(len(df))
print(df.head())
print(df.dtypes)