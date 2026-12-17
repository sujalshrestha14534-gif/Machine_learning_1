import numpy as np
import pandas as pd
import seaborn as sbs
import matplotlib.pyplot as plt
df=pd.read_csv('insurance.csv')
print(df.head())
df_cleaned=df.copy()
plt.figure(figsize=(6,4))
sbs.histplot(df['bmi'])
plt.show()
# Creating bins("""Bins are intervals or groups used to divide continuous numerical data into smaller ranges""")
df_cleaned['bmi_category']=pd.cut(
    df_cleaned['bmi'],
    bins=[0,18.5,24.9,29.9,float('inf')],
    labels=["Underweight","Normal","Overweight","Obese"]
)
df_cleaned=pd.get_dummies(df_cleaned,columns=['bmi_category'],drop_first=True,dtype=int)
print(df_cleaned)
print(df_cleaned.columns)

# Feature scaling
"""Feature scaling is a technique in Machine Learning used 
to bring different features (columns) of a dataset into a similar range or scale."""
from sklearn.preprocessing import StandardScaler
cols=['age','bmi','children']
scaler=StandardScaler()
df_cleaned[cols]=scaler.fit_transform(df_cleaned[cols])
print(df_cleaned)
# Calculate correlation

correlation = df.corr(numeric_only=True)

# Find correlation with charges

charges_corr = correlation['charges'].sort_values(ascending=False)
print(charges_corr)

# Visualize correlation using heatmap

plt.figure(figsize=(10, 6))
sbs.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()