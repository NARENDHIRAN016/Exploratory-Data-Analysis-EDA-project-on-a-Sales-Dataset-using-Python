# -----------------------------
# IMPORT LIBRARIES

# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# -----------------------------
# LOAD DATA
# -----------------------------
csv_path = os.path.join(os.path.dirname(__file__), "data", "sales_data.csv")
df = pd.read_csv(csv_path)

# -----------------------------
# BASIC EXPLORATION
# -----------------------------
print("First 5 rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# DATA CLEANING
# -----------------------------
# Convert date columns
df['Order_Date'] = pd.to_datetime(df['Order_Date'])
df['Ship_Date'] = pd.to_datetime(df['Ship_Date'])

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Drop duplicates if any
df.drop_duplicates(inplace=True)

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df['Order_Year'] = df['Order_Date'].dt.year
df['Order_Month'] = df['Order_Date'].dt.month
df['Order_Month_Name'] = df['Order_Date'].dt.month_name()
df['Shipping_Days'] = (df['Ship_Date'] - df['Order_Date']).dt.days

# -----------------------------
# UNIVARIATE ANALYSIS
# -----------------------------
# Sales distribution
sns.histplot(df['Sales'], bins=30, kde=True)
plt.title("Sales Distribution")
plt.show()

# Profit distribution
sns.histplot(df['Profit'], bins=30, kde=True)
plt.title("Profit Distribution")
plt.show()

# -----------------------------
# SALES OVER TIME
# -----------------------------
monthly_sales = df.groupby(['Order_Year', 'Order_Month'])['Sales'].sum().reset_index()

sns.lineplot(data=monthly_sales, x='Order_Month', y='Sales', hue='Order_Year', marker='o')
plt.title("Monthly Sales Trend")
plt.show()

# -----------------------------
# CATEGORY ANALYSIS
# -----------------------------
category_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)

category_sales.plot(kind='bar')
plt.title("Sales by Category")
plt.ylabel("Total Sales")
plt.show()

# -----------------------------
# PROFIT BY CATEGORY
# -----------------------------
category_profit = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)

category_profit.plot(kind='bar', color='green')
plt.title("Profit by Category")
plt.ylabel("Total Profit")
plt.show()

# -----------------------------
# REGION ANALYSIS
# -----------------------------
region_sales = df.groupby('Region')['Sales'].sum()

sns.barplot(x=region_sales.index, y=region_sales.values)
plt.title("Sales by Region")
plt.show()

# -----------------------------
# TOP PRODUCTS
# -----------------------------
top_products = df.groupby('Product_Name')['Sales'].sum().sort_values(ascending=False).head(10)

top_products.plot(kind='barh')
plt.title("Top 10 Products by Sales")
plt.gca().invert_yaxis()
plt.show()

# -----------------------------
# DISCOUNT VS PROFIT
# -----------------------------
sns.scatterplot(x='Discount', y='Profit', data=df)
plt.title("Discount vs Profit")
plt.show()

# -----------------------------
# CUSTOMER SEGMENT ANALYSIS
# -----------------------------
segment_sales = df.groupby('Segment')['Sales'].sum()

segment_sales.plot(kind='pie', autopct='%1.1f%%')
plt.title("Sales by Customer Segment")
plt.ylabel("")
plt.show()

# -----------------------------
# CORRELATION HEATMAP
# -----------------------------
numeric_df = df[['Sales', 'Quantity', 'Discount', 'Profit', 'Shipping_Days']]

sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------
# KEY INSIGHTS
# -----------------------------
print("\nKey Insights:")
print("- High discounts often reduce profit")
print("- Certain categories generate high sales but low profit")
print("- Seasonal trends observed in monthly sales")
print("- Consumer segment contributes the most revenue")
