import streamlit as st
import feedparser
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Gemini API Setup
genai.configure(api_key="AIzaSyC5aynhef2O3dzxD-howin-ylkD_agMb3k")
model = genai.GenerativeModel("gemini-1.5-flash")  # or "gemini-pro"

# Fetch News
def fetch_news(topic="world"):
    feed = feedparser.parse(f"https://news.google.com/rss/search?q={topic}")
    articles = [{
        "title": entry.title,
        "link": entry.link,
        "summary": entry.summary
    } for entry in feed.entries[:20]]
    return articles

# Cluster Articles
def cluster_articles(articles, n_clusters=5):
    texts = [a["title"] + " " + a["summary"] for a in articles]
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)

    clusters = {}
    for i, label in enumerate(labels):
        clusters.setdefault(label, []).append(articles[i])
    return clusters

# Gemini Summarization
def summarize_cluster(articles):
    content = "\n".join(f"- {a['title']}: {a['summary']}" for a in articles)
    prompt = f"Summarize the following global news into a single paragraph:\n{content}"
    response = model.generate_content(prompt)
    return response.text.strip()


# ----------------------------
# Streamlit App UI
# ----------------------------

st.title("🌍 Global News Topic Tracker")

# User input
query = st.text_input("Enter a topic (e.g., world, AI, India, war, climate):", value="world")

# Session state to track button clicks
if "show_news" not in st.session_state:
    st.session_state.show_news = False

col1, col2 = st.columns([3, 1])

# Button actions
with col1:
    if st.button("Track Trending News"):
        st.session_state.show_news = True

with col2:
    if st.button("Clear"):
        st.session_state.show_news = False
        st.rerun()


# Show news only if requested
if st.session_state.show_news:
    with st.spinner("Fetching and summarizing news..."):
        articles = fetch_news(query)
        clusters = cluster_articles(articles)
        for label, group in clusters.items():
            summary = summarize_cluster(group)
            st.subheader(f"📰 Topic #{label + 1}")
            st.write(summary)
            with st.expander("Show articles"):
                for article in group:
                    st.markdown(f"- [{article['title']}]({article['link']})")
