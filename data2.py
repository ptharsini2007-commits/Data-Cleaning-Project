import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data.csv")

print("\n========== DATA PREVIEW ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

print("\n========== COLUMN NAMES ==========")
print(df.columns)

df.columns = df.columns.str.strip()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(include='object').columns

for col in numeric_cols:
    df[col].fillna(df[col].median(), inplace=True)

for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing values handled successfully!")


duplicate_count = df.duplicated().sum()

print("\nDuplicate Rows Found :", duplicate_count)

df.drop_duplicates(inplace=True)

print("Duplicates removed successfully!")

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower_limit) &
            (df[col] <= upper_limit)]

print("\nOutliers removed successfully!")

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

sns.set_style("darkgrid")

for col in numeric_cols:

    plt.figure(figsize=(8, 5))

    sns.histplot(df[col], bins=20, kde=True)

    plt.title(f"Distribution of {col}")

    plt.xlabel(col)
    plt.ylabel("Count")

    plt.show()

for col in numeric_cols:

    plt.figure(figsize=(8, 5))

    sns.boxplot(x=df[col])

    plt.title(f"Boxplot of {col}")

    plt.show()

if len(numeric_cols) > 1:

    plt.figure(figsize=(12, 7))

    correlation_matrix = df[numeric_cols].corr()

    sns.heatmap(correlation_matrix,
                annot=True,
                cmap="viridis",
                linewidths=0.5)

    plt.title("Correlation Heatmap")

    plt.show()

for col in categorical_cols:

    plt.figure(figsize=(10, 5))

    df[col].value_counts().plot(kind='bar')

    plt.title(f"Bar Chart of {col}")

    plt.xlabel(col)
    plt.ylabel("Count")

    plt.xticks(rotation=45)

    plt.show()

if len(numeric_cols) >= 2:

    plt.figure(figsize=(8, 5))

    sns.scatterplot(x=df[numeric_cols[0]],
                    y=df[numeric_cols[1]])

    plt.title(f"{numeric_cols[0]} vs {numeric_cols[1]}")

    plt.show()

if len(numeric_cols) > 1:

    sns.pairplot(df[numeric_cols])

    plt.show()

df.to_csv("cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("===================================")

print("\nKey Tasks Performed:")
print("✔ Missing values handled")
print("✔ Duplicate rows removed")
print("✔ Outliers removed")
print("✔ Statistical analysis completed")
print("✔ Data visualizations created")
print("✔ Cleaned dataset exported")
