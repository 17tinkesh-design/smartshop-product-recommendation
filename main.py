import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

df=pd.read_csv("data/BigBasket Products.csv")

print("Product data")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nTotal Products:", len(df))

print("\nTotal Categories:", df["category"].nunique())

print("\nProduct Categories:")
print(df["category"].value_counts())

# Reset DataFrame index
df = df.reset_index(drop=True)

print("\nAfter Removing Missing Product Names:")
print("Total Products:", len(df))
print("Missing Product Names:", df["product"].isnull().sum())

# Replace missing brand names
df["brand"] = df["brand"].fillna("Unknown")

print("\nAfter Handling Missing Brands:")
print("Missing Brands:", df["brand"].isnull().sum())

# Replace missing descriptions
df["description"] = df["description"].fillna("")

print("\nAfter Handling Missing Descriptions:")
print("Missing Descriptions:", df["description"].isnull().sum())

# we keep missing rating as it is(NaN)

# Final data cleaning check
print("\n===== DATA CLEANING SUMMARY =====")

print("Missing Product Names:", df["product"].isnull().sum())
print("Missing Brands:", df["brand"].isnull().sum())
print("Missing Descriptions:", df["description"].isnull().sum())
print("Missing Ratings:", df["rating"].isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nFinal Dataset Shape:", df.shape)

# Save cleaned dataset
df.to_csv("data/cleaned_products.csv", index=False)

print("\nCleaned dataset saved successfully")

import matplotlib.pyplot as plt

# Product Category Visualization
category_counts = df["category"].value_counts()

plt.figure(figsize=(12, 6))

category_counts.plot(kind="bar")

plt.title("Number of Products in Each Category")
plt.xlabel("Product Category")
plt.ylabel("Number of Products")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.show()

# Product Price Analysis
print("\n===== PRODUCT PRICE ANALYSIS =====")

print("Sale Price Statistics:")
print(df["sale_price"].describe())

print("\nMarket Price Statistics:")
print(df["market_price"].describe())

import matplotlib.pyplot as plt

# Product Price Distribution
plt.figure(figsize=(10, 6))

plt.hist(df["sale_price"], bins=30)

plt.title("Distribution of Product Sale Prices")
plt.xlabel("Sale Price")
plt.ylabel("Number of Products")

plt.tight_layout()
plt.show()

# Average Sale Price by Category
avg_price = df.groupby("category")["sale_price"].mean()

avg_price = avg_price.sort_values(ascending=False)

print("\n===== AVERAGE SALE PRICE BY CATEGORY =====")
print(avg_price)

# Visualization
plt.figure(figsize=(12, 6))

avg_price.plot(kind="bar")

plt.title("Average Sale Price by Category")
plt.xlabel("Product Category")
plt.ylabel("Average Sale Price")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Product Rating Analysis
print("\n===== PRODUCT RATING ANALYSIS =====")

print("Rating Statistics:")
print(df["rating"].describe())

print("\nAverage Rating:")
print(df["rating"].mean())

print("\nProducts Without Ratings:")
print(df["rating"].isnull().sum())

# Product Rating Distribution
plt.figure(figsize=(10, 6))

plt.hist(df["rating"].dropna(), bins=10)

plt.title("Distribution of Product Ratings")
plt.xlabel("Product Rating")
plt.ylabel("Number of Products")

plt.tight_layout()
plt.show()

# Top 10 Brands
top_brands = df["brand"].value_counts().head(10)

print("\n===== TOP 10 BRANDS =====")
print(top_brands)

plt.figure(figsize=(10, 6))

top_brands.plot(kind="bar")

plt.title("Top 10 Brands by Number of Products")
plt.xlabel("Brand")
plt.ylabel("Number of Products")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Top 10 Subcategories
top_subcategories = df["sub_category"].value_counts().head(10)

print("\n===== TOP 10 SUBCATEGORIES =====")
print(top_subcategories)

plt.figure(figsize=(10, 6))

top_subcategories.plot(kind="bar")

plt.title("Top 10 Product Subcategories")
plt.xlabel("Subcategory")
plt.ylabel("Number of Products")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Calculate Product Discount
df["discount_percent"] = (
    (df["market_price"] - df["sale_price"])
    / df["market_price"]
) * 100

# Avoid invalid calculations for zero market prices
df.loc[df["market_price"] <= 0, "discount_percent"] = float("nan")

print("\n===== PRODUCT DISCOUNT ANALYSIS =====")

print(df["discount_percent"].describe())

# Discount Distribution
plt.figure(figsize=(10, 6))

plt.hist(df["discount_percent"].dropna(), bins=30)

plt.title("Distribution of Product Discounts")
plt.xlabel("Discount Percentage")
plt.ylabel("Number of Products")

plt.tight_layout()
plt.show()

# Prepare Product Features

df["combined_features"] = (
    df["product"].fillna("").astype(str) + " " +
    df["category"].fillna("").astype(str) + " " +
    df["sub_category"].fillna("").astype(str) + " " +
    df["brand"].fillna("").astype(str) + " " +
    df["type"].fillna("").astype(str) + " " +
    df["description"].fillna("").astype(str)
)

print("\n===== COMBINED PRODUCT FEATURES =====")
print(df[["product", "combined_features"]].head())

# Convert Text into Numerical Values

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["combined_features"])

print("\n===== TF-IDF RESULT =====")
print("TF-IDF Matrix Shape:", tfidf_matrix.shape)

# Create Product Similarity Model

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

model.fit(tfidf_matrix)

print("\nProduct Similarity Model Created Successfully!")


# Product Recommendation Function

def recommend_products(product_name):

    matches = df.index[
        df["product"].str.lower() == product_name.lower()
    ].tolist()

    if not matches:
        print("Product not found!")
        return

    product_index = matches[0]

    n = min(30, len(df))

    distances, indices = model.kneighbors(
        tfidf_matrix[product_index],
        n_neighbors=n
    )

    print("\n===== RECOMMENDED PRODUCTS =====")
    print("Selected Product:", df.iloc[product_index]["product"])

    seen = set()
    count = 0

    for index, distance in zip(indices[0], distances[0]):

        row = df.iloc[index]
        name = row["product"]

        if index == product_index or name.lower() in seen:
            continue

        seen.add(name.lower())

        rating = row["rating"]

        if pd.isna(rating):
            rating = "Not Rated"

        print("\nProduct:", name)
        print("Category:", row["category"])
        print("Price: ₹", row["sale_price"])
        print("Rating:", rating)

        count += 1

        if count == 5:
            break

# Test Recommendation System

recommend_products("Water Bottle - Orange")
