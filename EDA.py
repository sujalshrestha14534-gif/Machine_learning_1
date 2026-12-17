import numpy as np
import pandas as pd
import seaborn as sbs
import matplotlib.pyplot as plt
import warnings
df=pd.read_csv('insurance.csv')
print(df)
# To print the shape of data(row,column)
print(df.shape)
# To print first five row data
print(df.head())
# To display the summary of dataframe
print(df.info())
# To find stastics
print(df.describe())
print(df.isnull().sum())
# To find duplicates
print("Duplicates:", df.duplicated().sum())
categorical_cols = ['sex', 'smoker', 'region']

for col in categorical_cols:
    print(df[col].value_counts())
print(df.columns)
numeric_columns=['age','bmi','children','charges']
for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sbs.histplot(df[col],kde=True,bins=20)
    plt.show()
sbs.countplot(x=df['children'])
plt.show()
sbs.countplot(x=df['age'])
plt.show()
sbs.countplot(df['smoker'])
plt.show()
for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sbs.boxplot(x=df[col])
    plt.show()
plt.figure(figsize=(8,4))
sbs.heatmap(df.corr(numeric_only=True),annot=True)
plt.show()

warnings.filterwarnings("ignore")