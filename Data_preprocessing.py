import numpy as np
import pandas as pd
import seaborn as sbs
import matplotlib.pyplot as plt
df=pd.read_csv('insurance.csv')
print("Original datase::")
print(df.head())
df_cleaned=df.copy()
print("Original shape:")
print(df_cleaned.shape)
print("\nDuplicate Records:", df_cleaned.duplicated().sum())
df_cleaned = df_cleaned.drop_duplicates()
print(df_cleaned.shape)
print(df_cleaned.isnull().sum())
print(df_cleaned.dtypes)
print(df_cleaned['sex'].value_counts())
# Mapping(Manual encoding)
df_cleaned['sex']=df_cleaned['sex'].map({"male":0, "female":1})
print(df_cleaned.head())
print(df_cleaned['smoker'].value_counts())
# Mapping(Manual encoding)
df_cleaned['smoker']=df_cleaned['smoker'].map({"no":0, "yes":1})
print(df_cleaned.head())
# Renaming
df_cleaned=df_cleaned.rename(columns={
   'sex':'Is_Female',
    "smoker":"Is_Smoker"
})
print(df_cleaned)
print(df_cleaned['region'].value_counts())
# One hot encoding
df_cleaned=pd.get_dummies(df_cleaned,columns=['region'],drop_first=True,dtype=int)
print(df_cleaned)
