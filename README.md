Global News Topic Tracker 

Project Overview
------------------------

A Streamlit application that fetches, clusters, and summarizes global news articles using 
Google's Gemini AI and machine learning techniques.
Running the Application


To run the Streamlit app:

streamlit run app.py

Topics Learned
-------------------

Streamlit Framework
    • Creating interactive web applications with minimal code
    • Using session state to manage application state
    • Building responsive UIs with columns and buttons
Web Scraping & RSS Feeds
    • Fetching news articles using Google News RSS feeds
    • Parsing feed data with the feedparser library
    • Handling and processing web content
Natural Language Processing (NLP)
    • Text vectorization using TF-IDF
    • Document clustering with K-means algorithm
    • Feature extraction from text data
Google's Gemini AI
    • Setting up and authenticating with the Gemini API
    • Generating text completions and summaries
    • Integrating AI capabilities into the application



Challenges Faced & Solutions
-------------------------------------

Rate Limiting with Google News RSS
Issue: Hitting request limits when fetching news

Solution: Implemented caching and limited the number of articles fetched

Clustering Quality
Issue: Some clusters had overlapping or unclear topics

Solution: Adjusted the number of clusters and fine-tuned the TF-IDF parameters
API Key Security
Issue: Hardcoded API key in the source code

Solution: (Recommended) Move to environment variables or a secure configuration file
Performance Optimization
Issue: Slow response times when generating summaries

Solution: Implemented parallel processing for summary generation


Future Improvements
----------------------------------

    • Add user authentication
    • Add sentiment analysis for news articles
    • Create a more sophisticated UI with topic visualization
    • Add support for multiple news sources
    • Implement caching for better performance
Dependencies
    • Python 3.8+
    • streamlit
    • feedparser
    • google-generativeai
    • scikit-learn
    • numpy (dependency of scikit-learn)
Troubleshooting
    • If you encounter API key errors, ensure your Google Cloud project has the Generative Language API enabled
    • For slow performance, try reducing the number of articles fetched or clusters created
    • Make sure all dependencies are installed in the correct Python environment
