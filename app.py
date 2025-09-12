import streamlit as st
import feedparser
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import os

# Set page config
st.set_page_config(
    page_title="Global News Tracker",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), 'static', 'styles.css')
    with open(css_path) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()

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

def main():
    # Header
    st.markdown(
        """
        <div style='text-align: center; margin-bottom: 2rem;'>
            <h1 style='color: #1a73e8;'>🌍 Global News Tracker</h1>
            <p style='color: #5f6368;'>Stay updated with the latest news from around the world</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Search Section
    with st.container():
        st.markdown("<div class='search-section'>", unsafe_allow_html=True)
        st.markdown("<h2 style='margin-top: 0; color: #1a73e8;'>Search News</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Enter a topic (e.g., technology, politics, sports, business):",
                value="technology",
                label_visibility="collapsed",
                placeholder="Enter a topic..."
            )
        
        # Button actions
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            search_clicked = st.button("🔍 Search News", use_container_width=True, type="primary")
        with col2:
            clear_clicked = st.button("🔄 Clear Results", use_container_width=True)
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Session state to track button clicks
    if "show_news" not in st.session_state:
        st.session_state.show_news = False
    
    if search_clicked:
        st.session_state.show_news = True
        st.session_state.query = query
    
    if clear_clicked:
        st.session_state.show_news = False
        st.rerun()

    # Show news only if requested
    if st.session_state.show_news:
        query = st.session_state.get('query', query)
        with st.spinner("Fetching and analyzing news articles..."):
            try:
                articles = fetch_news(query)
                if not articles:
                    st.warning("No articles found. Please try a different search term.")
                    return
                    
                clusters = cluster_articles(articles)
                
                for label, group in clusters.items():
                    with st.container():
                        st.markdown("<div class='news-card'>", unsafe_allow_html=True)
                        st.markdown(f"<h2 style='color: #1a73e8;'>📌 Topic #{label + 1}</h2>", unsafe_allow_html=True)
                        
                        # Show summary
                        summary = summarize_cluster(group)
                        st.markdown(
                            f"<div style='background: #f8f9fa; padding: 1.5rem; border-radius: 8px; margin: 1rem 0;'>
                                <p style='margin: 0; line-height: 1.6;'>{summary}</p>
                            </div>",
                            unsafe_allow_html=True
                        )
                        
                        # Show articles in expander
                        with st.expander(f"View {len(group)} related articles", expanded=False):
                            for article in group:
                                st.markdown(
                                    f"""
                                    <div style='padding: 0.75rem 0; border-bottom: 1px solid #f0f0f0;'>
                                        <a href="{article['link']}" target="_blank" style='text-decoration: none; color: #1a73e8;'>
                                            {article['title']}
                                        </a>
                                        <p style='margin: 0.25rem 0 0; font-size: 0.9em; color: #5f6368;'>
                                            {article['summary'][:150]}...
                                        </p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )
                        
                        st.markdown("</div>", unsafe_allow_html=True)
                        st.write("")  # Add some space between cards
                
            except Exception as e:
                st.error("An error occurred while fetching news. Please try again later.")
                st.exception(e)

if __name__ == "__main__":
    main()
