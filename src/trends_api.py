import requests
import datetime
from pytrends.request import TrendReq
import time

def get_wikipedia_pageviews(movie_title, release_date):
    # Fetches the sum of Wikipedia pageviews for a movie in the 30 days prior to its release.

    if not isinstance(release_date, datetime.date):
        if isinstance(release_date, str):
            # Attempt to parse string to date
            try:
                # TMDB dataset often uses YYYY-MM-DD
                release_date = datetime.datetime.strptime(release_date.split('T')[0], "%Y-%m-%d").date()
            except ValueError:
                return 0
        else:
            return 0
            
    # Calculate 30 days prior to release
    end_date = release_date - datetime.timedelta(days=1)
    start_date = end_date - datetime.timedelta(days=30)
    
    # Format for Wikimedia API (YYYYMMDD)
    start_str = start_date.strftime("%Y%m%d")
    end_str = end_date.strftime("%Y%m%d")
    
    # Format title for Wikipedia URL (replace spaces with underscores)
    article_title = movie_title.replace(" ", "_")
    
    headers = {
        # Wikimedia requires a descriptive User-Agent
        'User-Agent': 'box-office-predictor-Bot'
    }
    
    url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/all-agents/{article_title}/daily/{start_str}/{end_str}"
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            total_views = sum(item['views'] for item in data.get('items', []))
            return total_views
        else:
            # 404 typically means the article doesn't exist under that exact name
            return 0
    except Exception as e:
        print(f"Error fetching Wikipedia pageviews for {movie_title}: {e}")
        return 0


def get_google_trends(movie_title, release_date):
   # Fetches the peak Google Search interest (0-100) for a movie in the 3 months prior to its release.

    if not isinstance(release_date, datetime.date):
        if isinstance(release_date, str):
            try:
                release_date = datetime.datetime.strptime(release_date.split('T')[0], "%Y-%m-%d").date()
            except ValueError:
                return 0
        else:
            return 0
            
    # Calculate 3 months (90 days) prior to release
    end_date = release_date - datetime.timedelta(days=1)
    start_date = end_date - datetime.timedelta(days=90)
    
    timeframe = f"{start_date.strftime('%Y-%m-%d')} {end_date.strftime('%Y-%m-%d')}"
    
    try:
        # Added this because the Google Trends API heavily rate-limits, so if running on 10k rows, this will need a sleep timer.
        pytrends = TrendReq(hl='en-US', tz=360, retries=2, backoff_factor=1)
        
        query = movie_title[:100] # Prevent overly long query errors
        
        # Built payload with a benchmark. By comparing every movie against a moderate baseline term "movie trailer",
        # the 0-100 score becomes relative to a baseline, making it comparable across the entire dataset
        benchmark = "movie trailer"
        pytrends.build_payload([query, benchmark], cat=34, timeframe=timeframe, geo='')
        data = pytrends.interest_over_time()
        
        if not data.empty and query in data.columns:
            peak_interest = int(data[query].max())
            # Sleep to prevent rate limit
            time.sleep(1) 
            return peak_interest
            
        time.sleep(1)
        return 0
    except Exception as e:
        print(f"Error fetching Google Trends for {movie_title}: {e}")
        time.sleep(5) # Longer backoff if we hit an error
        return 0

def get_trends_data_for_movie(movie_title, release_date):
    # Master function returning both Wiki pageviews and Google Trends peak interest
    
    return {
        "wiki_pre_release_pageviews": get_wikipedia_pageviews(movie_title, release_date),
        "google_trends_peak": get_google_trends(movie_title, release_date)
    }

# Test code
if __name__ == "__main__":
    test_movie = "A Minecraft Movie"
    test_date = "2025-03-31"
    
    print(f"Testing Trends API for: {test_movie} ({test_date})")
    result = get_trends_data_for_movie(test_movie, test_date)
    print(result)
