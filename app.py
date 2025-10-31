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

# Main container
st.markdown("<div class='main-container'>", unsafe_allow_html=True)

# Gemini API Setup
genai.configure(api_key="AIzaSyCSd1Jn3DH1upHup6qrt05EqMlbi1vH2yY")
model = genai.GenerativeModel("gemini-2.5-flash")  # or "gemini-pro"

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
        <div class='header-section'>
            <h1>🌍 Global News Tracker</h1>
            <p>Stay updated with the latest news from around the world</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Search Section
    with st.container():
        st.markdown("<div class='search-section'>", unsafe_allow_html=True)
        st.markdown("<h2>Search News</h2>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input(
                "Enter a topic (e.g., technology, politics, sports, business):",
                value="technology",
                label_visibility="collapsed",
                placeholder="Enter a topic..."
            )
        
        # Button actions
        col1, col2 = st.columns([1, 1])
        with col1:
            search_clicked = st.button("🔍 Search News", use_container_width=True)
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
                    st.markdown("<div class='warning-container'>No articles found. Please try a different search term.</div>", unsafe_allow_html=True)
                    return
                    
                clusters = cluster_articles(articles)
                
                for label, group in clusters.items():
                    with st.container():
                        st.markdown("<div class='news-card'>", unsafe_allow_html=True)
                        st.markdown(f"<h2>📌 Topic #{label + 1}</h2>", unsafe_allow_html=True)
                        
                        # Show summary
                        summary = summarize_cluster(group)
                        st.markdown(
                            f"""<div class='summary-container'>
                                <p>{summary}</p>
                            </div>""",
                            unsafe_allow_html=True
                        )
                        
                        # Show articles in expander
                        with st.expander(f"View {len(group)} related articles", expanded=False):
                            for article in group:
                                st.markdown(
                                    f"""
                                    <div class='article-item'>
                                        <a class='article-link' href="{article['link']}" target="_blank">
                                            {article['title']}
                                        </a>
                                        <p class='article-summary'>
                                            {article['summary'][:150]}...
                                        </p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )
                        
                        st.markdown("</div>", unsafe_allow_html=True)
                        st.write("")  # Add some space between cards
                
            except Exception as e:
                st.markdown("<div class='error-container'>An error occurred while fetching news. Please try again later.</div>", unsafe_allow_html=True)
                st.exception(e)

if __name__ == "__main__":
    main()
    st.markdown("</div>", unsafe_allow_html=True)  # Close main container
