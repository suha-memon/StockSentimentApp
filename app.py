import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Stock Sentiment Analyzer",
    layout="wide"
)

# ============================================================================
# LOAD MODEL (cached so it only loads once)
# ============================================================================
@st.cache_resource
def load_model():
    """Load the fine-tuned FinBERT model from Hugging Face Hub"""
    model_name = "suha-memon/finbert-stock-sentiment"
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()  # Set to evaluation mode
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading model from Hugging Face Hub: {e}")
        st.info(f"Make sure the model exists at: https://huggingface.co/{model_name}")
        return None, None
tokenizer, model = load_model()

# ============================================================================
# ALPHA VANTAGE API FUNCTIONS
# ============================================================================
def get_news_for_ticker(ticker, api_key, limit=50):
    """
    Fetch news articles for a given stock ticker using Alpha Vantage API
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'TSLA')
        api_key: Your Alpha Vantage API key
        limit: Maximum number of articles to return
    
    Returns:
        List of dictionaries containing article information
    """
    url = f"https://www.alphavantage.co/query"
    params = {
        'function': 'NEWS_SENTIMENT',
        'tickers': ticker,
        'apikey': api_key,
        'limit': limit
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Check for API errors
        if 'Error Message' in data:
            st.error(f"API Error: {data['Error Message']}")
            return []
        
        if 'Note' in data:
            st.warning(f"API Limit: {data['Note']}")
            return []
        
        # Extract articles
        articles = []
        for article in data.get('feed', []):
            articles.append({
                'title': article.get('title', ''),
                'url': article.get('url', ''),
                'source': article.get('source', 'Unknown'),
                'time_published': article.get('time_published', ''),
                'summary': article.get('summary', '')
            })
        
        return articles
    
    except requests.exceptions.RequestException as e:
        st.error(f"Network error: {e}")
        return []
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return []

# ============================================================================
# SENTIMENT ANALYSIS FUNCTIONS
# ============================================================================
def analyze_headline(text, tokenizer, model):
    """
    Analyze sentiment of a single headline
    
    Returns:
        Dictionary with probabilities and scores
    """
    if not text or not tokenizer or not model:
        return None
    
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )
    
    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.nn.functional.softmax(logits, dim=-1)[0]
    
    # Convert to dict
    result = {
        'negative': probs[0].item(),
        'neutral': probs[1].item(),
        'positive': probs[2].item(),
    }
    
    # Calculate derived metrics
    result['sentiment_score'] = result['positive'] - result['negative']
    result['confidence'] = max(result['negative'], result['neutral'], result['positive'])
    result['predicted_label'] = ['Negative', 'Neutral', 'Positive'][probs.argmax().item()]
    
    return result

def calculate_overall_sentiment(all_results):
    """
    Calculate aggregate sentiment from multiple headlines
    Uses confidence-weighted averaging
    """
    if not all_results:
        return None
    
    total_score = 0
    total_weight = 0
    
    for result in all_results:
        confidence = result['confidence']
        score = result['sentiment_score']
        
        total_score += score * confidence
        total_weight += confidence
    
    weighted_avg = total_score / total_weight if total_weight > 0 else 0
    
    # Calculate average probabilities
    avg_negative = sum(r['negative'] for r in all_results) / len(all_results)
    avg_neutral = sum(r['neutral'] for r in all_results) / len(all_results)
    avg_positive = sum(r['positive'] for r in all_results) / len(all_results)
    
    return {
        'weighted_score': weighted_avg,
        'avg_negative': avg_negative,
        'avg_neutral': avg_neutral,
        'avg_positive': avg_positive,
        'num_headlines': len(all_results)
    }

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def create_sentiment_gauge(score):
    """Create a gauge chart for overall sentiment"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Overall Sentiment Score", 'font': {'size': 20}},
        delta = {'reference': 0, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [-1, 1], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [-1, -0.3], 'color': '#ffcccc'},
                {'range': [-0.3, 0.3], 'color': '#ffffcc'},
                {'range': [0.3, 1], 'color': '#ccffcc'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        font={'size': 14}
    )
    
    return fig

def create_probability_distribution(avg_negative, avg_neutral, avg_positive):
    """Create a bar chart of average probabilities"""
    fig = go.Figure(data=[
        go.Bar(
            x=['Negative', 'Neutral', 'Positive'],
            y=[avg_negative, avg_neutral, avg_positive],
            marker_color=['#ff6b6b', '#ffd93d', '#6bcf7f'],
            text=[f'{avg_negative:.1%}', f'{avg_neutral:.1%}', f'{avg_positive:.1%}'],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Average Sentiment Distribution",
        yaxis_title="Probability",
        yaxis=dict(range=[0, 1], tickformat='.0%'),
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig

# ============================================================================
# MAIN APP
# ============================================================================
def main():
    st.title("Stock Sentiment Analyzer")
    st.markdown("### Analyze news sentiment for any stock using our fine-tuned FinBERT model")
    st.markdown("---")
    
    # Check if model loaded
    if tokenizer is None or model is None:
        st.error("Model failed to load. Please check the instructions above.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        api_key = st.text_input(
            "Alpha Vantage API Key",
            type="password",
            help="Get your free API key at https://www.alphavantage.co/support/#api-key"
        )
        
        if not api_key:
            st.info("Enter your API key to get started")
            st.markdown("[Get a free API key](https://www.alphavantage.co/support/#api-key)")
        
        st.markdown("---")
        
        num_articles = st.slider(
            "Number of articles to analyze",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This tool uses a fine-tuned **FinBERT** model (81.88% accuracy) 
        to analyze financial news sentiment for stocks.
        
        **Model Performance:**
        - Positive F1: 91%
        - Neutral F1: 82%
        - Negative F1: 67%
        """)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        ticker = st.text_input(
            "Enter Stock Ticker",
            value="AAPL",
            placeholder="e.g., AAPL, TSLA, MSFT",
            help="Enter any valid stock ticker symbol"
        ).upper()
    
    with col2:
        st.write("")  # Spacing
        st.write("")  # Spacing
        analyze_button = st.button("Analyze Sentiment", type="primary", use_container_width=True)
    
    # Analysis
    if analyze_button:
        if not api_key:
            st.error("Please enter your Alpha Vantage API key in the sidebar")
            return
        
        if not ticker:
            st.error("Please enter a stock ticker")
            return
        
        # Fetch news
        with st.spinner(f"Fetching news for {ticker}..."):
            articles = get_news_for_ticker(ticker, api_key, limit=num_articles)
        
        if not articles:
            st.warning(f"No news articles found for {ticker}")
            return
        
        st.success(f"Found {len(articles)} articles for {ticker}")
        
        # Analyze sentiment
        with st.spinner("Analyzing sentiment..."):
            results = []
            for article in articles:
                sentiment = analyze_headline(article['title'], tokenizer, model)
                if sentiment:
                    results.append({
                        'title': article['title'],
                        'source': article['source'],
                        'url': article['url'],
                        'time': article['time_published'],
                        **sentiment
                    })
        
        if not results:
            st.error("Failed to analyze articles")
            return
        
        # Calculate overall sentiment
        overall = calculate_overall_sentiment(results)
        
        # Display results
        st.markdown("---")
        st.header(f"Results for {ticker}")
        
        # Overall metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Articles Analyzed",
                overall['num_headlines']
            )
        
        with col2:
            st.metric(
                "Sentiment Score",
                f"{overall['weighted_score']:.3f}",
                help="Range: -1 (very negative) to +1 (very positive)"
            )
        
        with col3:
            st.metric(
                "Positive",
                f"{overall['avg_positive']:.1%}"
            )
        
        with col4:
            st.metric(
                "Negative",
                f"{overall['avg_negative']:.1%}"
            )
        
        # Visualizations
        st.markdown("### Sentiment Analysis")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            gauge_fig = create_sentiment_gauge(overall['weighted_score'])
            st.plotly_chart(gauge_fig, use_container_width=True)
        
        with viz_col2:
            dist_fig = create_probability_distribution(
                overall['avg_negative'],
                overall['avg_neutral'],
                overall['avg_positive']
            )
            st.plotly_chart(dist_fig, use_container_width=True)
        
        # Overall verdict
        st.markdown("### Overall Assessment")
        
        if overall['weighted_score'] > 0.3:
            st.success(f"**Strong Positive Sentiment** for {ticker}")
            st.markdown(f"The news sentiment is strongly positive with a score of **{overall['weighted_score']:.3f}**. "
                       f"{overall['avg_positive']:.0%} of headlines show positive sentiment.")
        elif overall['weighted_score'] > 0.1:
            st.info(f"**Slightly Positive Sentiment** for {ticker}")
            st.markdown(f"The news sentiment leans positive with a score of **{overall['weighted_score']:.3f}**.")
        elif overall['weighted_score'] > -0.1:
            st.info(f"**Neutral Sentiment** for {ticker}")
            st.markdown(f"The news sentiment is relatively neutral with a score of **{overall['weighted_score']:.3f}**.")
        elif overall['weighted_score'] > -0.3:
            st.warning(f"**Slightly Negative Sentiment** for {ticker}")
            st.markdown(f"The news sentiment leans negative with a score of **{overall['weighted_score']:.3f}**.")
        else:
            st.error(f"**Strong Negative Sentiment** for {ticker}")
            st.markdown(f"The news sentiment is strongly negative with a score of **{overall['weighted_score']:.3f}**. "
                       f"{overall['avg_negative']:.0%} of headlines show negative sentiment.")
        
        # Individual headlines
        st.markdown("---")
        st.markdown("### Individual Headlines")
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Format for display
        display_df = df[['title', 'predicted_label', 'negative', 'neutral', 'positive', 'confidence', 'source']].copy()
        display_df.columns = ['Headline', 'Sentiment', 'Negative', 'Neutral', 'Positive', 'Confidence', 'Source']
        
        # Format percentages
        for col in ['Negative', 'Neutral', 'Positive', 'Confidence']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.1%}")
        
        # Color code sentiment
        def color_sentiment(val):
            if val == 'Positive':
                return 'background-color: #d4edda'
            elif val == 'Negative':
                return 'background-color: #f8d7da'
            else:
                return 'background-color: #fff3cd'
        
        styled_df = display_df.style.applymap(color_sentiment, subset=['Sentiment'])
        
        st.dataframe(styled_df, use_container_width=True, height=400)
        
        # Download option
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name=f"{ticker}_sentiment_analysis_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()