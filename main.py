import pandas as pd
from sklearn.neighbors import NearestNeighbors

print("Program started...\n")

# STEP 1: Load datasets
books = pd.read_csv("books.csv")
ratings = pd.read_csv("ratings.csv")

print("Datasets loaded successfully!")

# STEP 2: Merge datasets
data = pd.merge(ratings, books, on="book_id")

# STEP 3: Keep required columns only
data = data[['user_id', 'book_id', 'rating', 'title']]

# STEP 4: Remove missing values
data = data.dropna()

# STEP 5: Reduce dataset size (faster for beginners)
# Only keep books with at least 50 ratings
book_counts = data['title'].value_counts()
popular_books = book_counts[book_counts >= 50].index
data = data[data['title'].isin(popular_books)]

# STEP 6: Create pivot table
pivot = data.pivot_table(index='title', columns='user_id', values='rating')
pivot.fillna(0, inplace=True)

print("Pivot table created!")

# STEP 7: Train model
model = NearestNeighbors(n_neighbors=6, metric='cosine')
model.fit(pivot)

print("Model trained successfully!")

# STEP 8: Recommendation function
def recommend_book(book_name):
    if book_name not in pivot.index:
        print("\n❌ Book not found!\n")
        print("Try one of these:\n")
        print(pivot.index.tolist()[:10])
        return
    
    index = pivot.index.get_loc(book_name)
    distances, suggestions = model.kneighbors([pivot.iloc[index]])

    print("\n📚 Recommended Books:\n")
    for i in suggestions[0][1:]:  # skip first (same book)
        print(pivot.index[i])

# STEP 9: Take input
book_name = input("\nEnter a book name: ")
recommend_book(book_name)