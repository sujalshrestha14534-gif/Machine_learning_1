import numpy as np
import pandas as pd
import seaborn as sbs
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
df=pd.read_csv('heart.csv')
print(df)
# print(df.columns)

# print(df.shape)

# print(df.info())

# print(df.describe())

# print("Sum of duplicates:")
# print(df.duplicated().sum())

# print(df['HeartDisease'].value_counts())
# plt.figure(figsize=(6,4))
# df['HeartDisease'].value_counts().plot(kind="bar")
# plt.show()

# print(df.isnull().sum())

# def plotting(var,num):
#     plt.subplot(2,2,num)
#     sbs.histplot(df[var],kde=True)
# plotting('Age',1)
# plotting('RestingBP',2)
# plotting('Cholesterol',3)
# plotting('MaxHR',4)
# plt.tight_layout()
# plt.show()

# print(df['Cholesterol'].value_counts())
# df_mean=df.loc[df['Cholesterol']!=0,'Cholesterol'].mean()
# print("\nMean of cholesterol=",df_mean)
# df['Cholesterol']=df['Cholesterol'].replace(0,df_mean)
# df['Cholesterol']=df['Cholesterol'].round(2)
# print("\n\nThe new values of cholestrol are:\n",df['Cholesterol'])

# print(df['RestingBP'].value_counts())
# df_mean=df.loc[df['RestingBP']!=0,'RestingBP'].mean()
# print("\nMean of Resting BP=",df_mean)
# df['RestingBP']=df['RestingBP'].replace(0,df_mean)
# df['RestingBP']=df['RestingBP'].round(2)
# print("\n\nThe new values of Resting BP are:\n",df['RestingBP'])

# import sheryanalysis as sh
# sh.analyze(df)


# """" Count Plot for the sex"""
# sbs.countplot(x=df['Sex'],hue=df['HeartDisease'])
# plt.show()

# "Count plot for the chest pain type"
# sbs.countplot(x=df['ChestPainType'],hue=df['HeartDisease'])
# plt.show()

# "Count plot for the chest Fasting BP"
# sbs.countplot(x=df['FastingBS'],hue=df['HeartDisease'])
# plt.show()

# sbs.boxplot(x='HeartDisease',y='Cholesterol',data=df)
# plt.show()

df_cleaned=pd.get_dummies(df,drop_first=True)
df_cleaned=df_cleaned.astype(int)
print(df_cleaned)

from sklearn.preprocessing import StandardScaler
numerical_cols=['Age','RestingBP','Cholesterol','MaxHR','Oldpeak']
scaler=StandardScaler()
df_cleaned[numerical_cols]=scaler.fit_transform(df_cleaned[numerical_cols])
print(df_cleaned.head())