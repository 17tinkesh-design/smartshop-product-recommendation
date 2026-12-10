SmartShop – Product Recommendation System

A content-based product recommendation system built using Python and Machine Learning. SmartShop recommends similar products based on product information such as name, category, brand, type, and description.

## Live Demo

Try the application here:

https://smartshop-recommendation.streamlit.app/

Project Overview

SmartShop helps users discover related products through an interactive web application. It uses TF-IDF vectorization and cosine similarity to identify products with similar features.

Features

- Product recommendation based on product information.
- Category-wise product filtering.
- Displays product details such as category, brand, sale price, and rating.
- Shows similarity percentage for recommended products.
- Interactive web interface built with Streamlit.
- Manual evaluation of recommendation relevance.

Technologies Used

- Programming Language: Python
- Data Processing: Pandas, NumPy
- Data Visualization: Matplotlib, Seaborn
- Machine Learning: Scikit-learn
- Web Application: Streamlit
- Recommendation Techniques: TF-IDF and Cosine Similarity

How It Works

1. Loads and cleans the BigBasket product dataset.
2. Combines relevant product information into text features.
3. Converts product text into numerical vectors using TF-IDF.
4. Uses a Nearest Neighbors model with cosine distance.
5. Finds and displays similar products based on the selected product.

Project Structure

Product-Recommendation/
│
├── data/
├── screenshots/
├── notebooks/
├── src/
├── .streamlit/
│   └── config.toml
│
├── app.py
├── main.py
├── evaluation.md
├── requirements.txt
├── .gitignore
└── README.md

Installation and Setup

1. Clone the repository

git clone https://github.com/17tinkesh-design/smartshop-product-recommendation.git

2. Open the project folder

cd Product-Recommendation

3. Create a virtual environment

python -m venv .venv

4. Activate the virtual environment

For Windows:

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

6. Add the dataset

Download the BigBasket Products dataset from its original Kaggle source and place the CSV file in the "data/" folder.

Ensure the dataset filename matches the filename expected by the project.

If the cleaned dataset is not included, run the data preparation script first to generate it.

7. Run the application

python -m streamlit run app.py

Dataset

The project uses the BigBasket Products dataset containing product details such as product name, category, sub-category, brand, sale price, market price, rating, and description.

Recommendation Method

SmartShop uses a content-based filtering approach.

- TF-IDF: Converts product text into numerical feature vectors.
- Cosine Similarity: Measures similarity between product vectors.
- Nearest Neighbors: Identifies products with similar features.

Evaluation

The recommendation system was manually evaluated using different product categories to check the relevance of recommended products.

Future Improvement

- Personalized recommendations using user preferences.
- Improved recommendation ranking.
- Product search and advanced filtering.
- Deployment as an online web application.

Author

Developed as a Machine Learning and Python project.