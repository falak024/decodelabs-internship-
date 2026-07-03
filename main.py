import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df =pd.read_csv("dataset.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())

numeric_cols = ['Quantity','UnitPrice']

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = ['Product','PaymentMethod','OrderStatus']

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

Q1 = df['Quantity'].quantile(0.25)
Q3 = df['Quantity'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR
print(lower, upper)

Q1 = df['UnitPrice'].quantile(0.25)
Q3 = df['UnitPrice'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR

df['UnitPrice'] = df['UnitPrice'].clip(lower, upper)

Q1 = df['Quantity'].quantile(0.25)
Q3 = df['Quantity'].quantile(0.75)
IQR = Q3 - Q1
lower_q = Q1 - 1.5*IQR
upper_q = Q3 + 1.5*IQR
df['Quantity'] = df['Quantity'].clip(lower_q, upper_q)

df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

df['HighValueOrder'] = np.where(
    df['TotalAmount'] > 1000,
    1,
    0
)

df['CouponCode'] = df['CouponCode'].fillna('NoCoupon')

df['OrderSize'] = pd.cut(
    df['Quantity'],
    bins=[0,2,4,10],
    labels=['Small','Medium','Large']
)

df['PriceCategory'] = pd.cut(
    df['UnitPrice'],
    bins=[0,200,500,float('inf')],
    labels=['Low','Medium','High']
)

df['RevenuePerCustomer'] = (
    df.groupby('CustomerID')['TotalAmount']
      .transform('sum')
)

df['DiscountUsed'] = np.where(df['CouponCode']=="NoCoupon",0,1)

df['AverageItemPrice'] = df['TotalPrice']/df['Quantity']

df['CartEfficiency'] = df['Quantity']/df['ItemsInCart']

sns.countplot(x='Product',data=df)
plt.xticks(rotation=45)
plt.show()

sns.countplot(x='OrderStatus',data=df)
plt.xticks(rotation=45)
plt.show()

sns.histplot(df['UnitPrice'],kde=True)
plt.show()

sns.boxplot(x=df['UnitPrice'])
plt.show()

numeric_df = df.select_dtypes(include=np.number)
plt.figure(figsize=(8,5))
sns.heatmap(numeric_df.corr(),annot=True)
plt.show()

df.to_csv(
    "cleaned_ecommerce_dataset.csv",
    index=False
)
print("File Saved Successfully")



