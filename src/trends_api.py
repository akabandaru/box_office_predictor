import requests
import datetime
import time

def get_wikipedia_pageviews(movie_title, release_date):
    # Fetches the sum of Wikipedia pageviews for a movie in the 30 days prior to its release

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


def get_trends_data_for_movie(movie_title, release_date):
    # Master function returning Wiki pageviews
    
    return {
        "wiki_pre_release_pageviews": get_wikipedia_pageviews(movie_title, release_date)
    }

# Test code
if __name__ == "__main__":
    test_movie = "A Minecraft Movie"
    test_date = "2025-03-31"
    
    print(f"Testing Trends API for: {test_movie} ({test_date})")
    result = get_trends_data_for_movie(test_movie, test_date)
    print(result)
