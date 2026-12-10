import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

# Load dataset using cache
@st.cache_data
def load_data():

    data = pd.read_csv("data/cleaned_products.csv")

    data = data.reset_index(drop=True)

    return data


df = load_data()

total_products = len(df)
total_categories = df["category"].nunique()

# Reset index
df = df.reset_index(drop=True)

st.set_page_config(
    page_title="SmartShop",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #FFFFFF;
}

h1 {
    color: #2563EB !important;
    text-align: center;
    font-size: 42px !important;
}

h2, h3, p, label {
    color: #1E293B !important;
}

.stSelectbox label {
    font-size: 18px !important;
    font-weight: bold;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #F1F5F9;
    border-radius: 8px;
}

.stButton button {
    background-color: #2563EB;
    color: white !important;
    border-radius: 8px;
    padding: 12px 25px;
    font-size: 16px;
    font-weight: bold;
    width: 100%;
}

[data-testid="stMetricValue"] {
    color: #2563EB;
    font-size: 25px;
}

</style>
""", unsafe_allow_html=True)

# Combine product information
df["combined_features"] = (
    df["product"].fillna("").astype(str) + " " +
    df["category"].fillna("").astype(str) + " " +
    df["sub_category"].fillna("").astype(str) + " " +
    df["brand"].fillna("").astype(str) + " " +
    df["type"].fillna("").astype(str) + " " +
    df["description"].fillna("").astype(str)
)

# Convert text into numerical values
# Build recommendation model using cache
@st.cache_resource
def build_model(features):

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(features)

    recommendation_model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    recommendation_model.fit(matrix)

    return vectorizer, matrix, recommendation_model


tfidf, tfidf_matrix, model = build_model(
    df["combined_features"].tolist()
)

# Application heading
st.title("🛍️ SmartShop")

st.subheader("Product Recommendation System")

st.write(
    "Discover products similar to your favourite products!"
)

st.divider()

# SmartShop Statistics
col1, col2 = st.columns(2)

col1.metric("Total Products", total_products)
col2.metric("Total Categories", total_categories)

# Category Selection
categories = sorted(df["category"].dropna().unique())

selected_category = st.selectbox(
    "Select Product Category",
    categories
)

# Filter Products
filtered_products = df[
    df["category"] == selected_category
]

product_list = sorted(
    filtered_products["product"].dropna().unique()
)

selected_product = st.selectbox(
    "Select a Product",
    product_list
)

# Display Selected Product Details
selected_details = df[
    df["product"] == selected_product
].iloc[0]

st.subheader("Selected Product Details")
st.write(f"Product: **{selected_product}**")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Category", selected_details["category"])

with col2:
    st.metric("Sale Price", f"₹{selected_details['sale_price']}")

with col3:
    rating = selected_details["rating"]

    st.metric(
        "Customer Rating",
        "Not Rated" if pd.isna(rating) else rating
    )

# Recommendation button
recommend_button = st.button(
    "Get Recommendations"
)


if recommend_button:

    matches = df.index[
        df["product"].str.casefold()
        == selected_product.casefold()
    ].tolist()

    product_index = matches[0]

    distances, indices = model.kneighbors(
        tfidf_matrix[product_index],
        n_neighbors=min(50, len(df))
    )

    recommendations = []
    seen = set()

    for index, distance in zip(indices[0], distances[0]):

        product = df.iloc[index]

        if index == product_index:
            continue

        name = product["product"]

        if name.casefold() in seen:
            continue

        seen.add(name.casefold())

        similarity = (1 - distance) * 100

        recommendations.append({
            "Product": name,
            "Category": product["category"],
            "Brand": product["brand"],
            "Price": product["sale_price"],
            "Rating": (
                product["rating"]
                if pd.notna(product["rating"])
                else "Not Rated"
            ),
            "Similarity": f"{similarity:.2f}%"
        })

        if len(recommendations) == 5:
            break

    st.subheader("Products You May Also Like")
    st.caption("Top 5 similar products based on product information.")

    if recommendations:
        st.dataframe(
            pd.DataFrame(recommendations),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No similar products found.")

# Application Footer
st.divider()

st.markdown(
    "<center>Developed with ❤️ using Python, "
    "Pandas, Scikit-learn and Streamlit</center>",
    unsafe_allow_html=True
)        

