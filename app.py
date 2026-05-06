import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Book Recommender", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>

/* 🌸 BACKGROUND */
html, body, [class*="css"]  {
    background-color: #ff1493 !important;
}

/* 🌸 SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #ffe4ec !important;
}

/* 🌸 TITLE */
h1{
    text-align: center;
    color: #696969 !important;
}

/* 🌸 TEXT */
h2, h3, h4 {
    color: #d63384 !important;
}

/* 🌸 BUTTONS */
.stButton>button {
    background-color: #ffb6c1;
    color: black;
    border-radius: 12px;
    border: none;
}
.stButton>button:hover {
    background-color: #ff69b4;
    color: white;
}

/* 🌸 CARDS */
.card {
    background-color: #ffd6e0;
    padding: 12px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(255,105,180,0.2);
}

/* 🌸 SEPARATOR */
hr {
    border: 1px solid #ffb6c1;
}

</style>
""", unsafe_allow_html=True)

st.markdown("<h1>📚 Book Recommendation System</h1>", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    books = pd.read_csv("books.csv", usecols=["book_id","title","authors","image_url","average_rating"])
    ratings = pd.read_csv("ratings.csv", usecols=["user_id","book_id","rating"])
    return books, ratings

books, ratings = load_data()

# ---------------- PREPARE ----------------
@st.cache_data
def prepare_data(books, ratings):
    data = pd.merge(ratings, books, on="book_id")
    pivot = data.pivot_table(index='title', columns='user_id', values='rating').fillna(0)
    return pivot

pivot = prepare_data(books, ratings)

# ---------------- MODEL ----------------
@st.cache_resource
def train_model(pivot):
    model = NearestNeighbors(n_neighbors=6, metric='cosine')
    model.fit(pivot)
    return model

model = train_model(pivot)

# ---------------- FAST LOOKUP (FIXED) ----------------
books_unique = books.drop_duplicates('title')

book_map = books_unique.set_index('book_id').to_dict('index')
title_to_id = books_unique.set_index('title')['book_id'].to_dict()

# ---------------- SESSION ----------------
if "favorites" not in st.session_state:
    st.session_state.favorites = []

if "show" not in st.session_state:
    st.session_state.show = False

# ---------------- SIDEBAR ----------------
st.sidebar.header("🔍 Choose a Book")
selected_book = st.sidebar.selectbox("Select a book:", pivot.index.tolist())

if st.sidebar.button(" Recommend"):
    st.session_state.show = True

# ---------------- RECOMMEND ----------------
def recommend(book_name):
    index = pivot.index.get_loc(book_name)
    _, suggestions = model.kneighbors([pivot.iloc[index]])
    return suggestions[0][1:]

# ---------------- DISPLAY CARDS ----------------
def show_cards(indices):
    cols = st.columns(5)

    for i, idx in enumerate(indices):
        title = pivot.index[idx]

        if title not in title_to_id:
            continue

        book_id = title_to_id[title]
        info = book_map[book_id]

        with cols[i % 5]:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.image(info['image_url'], use_container_width=True)
            st.markdown(f"**{title}**")
            st.caption(info['authors'])
            st.caption(f"⭐ {info['average_rating']}")

            if st.button("♡", key=f"fav_{title}_{i}"):
                if title not in st.session_state.favorites:
                    st.session_state.favorites.append(title)
                    st.success("Added to favorites")

            st.markdown("</div>", unsafe_allow_html=True)

# ---------------- SHOW RECOMMENDATIONS ----------------
if st.session_state.show:
    st.subheader("Recommended Books")
    results = recommend(selected_book)
    show_cards(results)

# ---------------- FAVORITES ----------------
# ---------------- FAVORITES ----------------
st.markdown("---")
st.subheader("Your Favorite Books")

if len(st.session_state.favorites) == 0:
    st.write("No favorite books yet")
else:
    cols = st.columns(5)

    for i, title in enumerate(st.session_state.favorites):

        if title not in title_to_id:
            continue

        book_id = title_to_id[title]
        info = book_map[book_id]

        with cols[i % 5]:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.image(info['image_url'], use_container_width=True)
            st.markdown(f"**{title}**")
            st.caption(info['authors'])
            st.caption(f"⭐ {info['average_rating']}")

            # ❌ REMOVE BUTTON
            if st.button("ㄨ ", key=f"remove_{title}_{i}"):
                st.session_state.favorites.remove(title)
                st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

# ---------------- TOP BOOKS ----------------
st.markdown("---")
st.subheader("Most Beloved Books")

top_books = books.sort_values(by="average_rating", ascending=False).drop_duplicates("title").head(5)

cols = st.columns(5)

for i, (_, row) in enumerate(top_books.iterrows()):
    with cols[i % 5]:
        st.image(row['image_url'], use_container_width=True)
        st.markdown(f"**{row['title']}**")
        st.caption(row['authors'])
        st.caption(f"⭐ {row['average_rating']}")