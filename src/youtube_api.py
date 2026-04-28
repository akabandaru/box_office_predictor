import os
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_KEY = os.getenv("Youtube_API_KEY")

if not API_KEY:
    raise ValueError("Youtube_API_KEY is not set in the .env file. Please check your .env file.")

youtube = build('youtube', 'v3', developerKey=API_KEY)

from youtubesearchpython import VideosSearch

# Searches for a movie trailer and returns the video ID
def search_trailer(movie_title, release_year):
    # Build specific query to get the official trailer
    query = f"{movie_title} official trailer {release_year}"
    try:
        # Use scraper to get video ID tosave youtube API quota units
        videosSearch = VideosSearch(query, limit = 1)
        results = videosSearch.result()
        if results and results.get('result') and len(results['result']) > 0:
            return results['result'][0]['id']
        return None
    except Exception as e:
        print(f"Error during search: {e}")
        return None

def get_video_stats(video_id):
    # Fetches view count, like count, and comment count for a given video ID
    try:
        request = youtube.videos().list(
            part="statistics",
            id=video_id
        )
        response = request.execute()
        
        if response['items']:
            stats = response['items'][0]['statistics']
            return {
                "viewCount": int(stats.get("viewCount", 0)),
                "likeCount": int(stats.get("likeCount", 0)),
                "commentCount": int(stats.get("commentCount", 0))
            }
        return {"viewCount": 0, "likeCount": 0, "commentCount": 0}
    except HttpError as e:
        print(f"HTTP error {e.resp.status} fetching stats: {e.content}")
        return {"viewCount": 0, "likeCount": 0, "commentCount": 0}

def get_video_comments(video_id, max_results=100, movie_title=None):
    # Fetches the top 100 comments for a given video ID
    # Note: this method does not consider timestamp, and some comments are post-release
    #       youtube only allows one filter (time or relevance), but most comments are pre-release 
    comments = []
    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=max_results,
            order="relevance",
            textFormat="plainText"
        )
        response = request.execute()
        
        for item in response.get('items', []):
            top_comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(top_comment)
            
        return comments
    except HttpError as e:
        # Catch errors when comments are disabled
        if e.resp.status == 403:
            display_name = movie_title if movie_title else video_id
            print(f"Comments are disabled for: {display_name}")
        else:
            print(f"HTTP error {e.resp.status} fetching comments: {e.content}")
        return []

def get_youtube_data_for_movie(movie_title, release_year):
    # Calls above funcs and returns dict with views, likes, comment counts, and list of comments
    video_id = search_trailer(movie_title, release_year)
    if not video_id:
        return {
            "trailer_video_id": None,
            "trailer_views": 0,
            "trailer_likes": 0,
            "trailer_comment_count": 0,
            "trailer_comments": []
        }
        
    stats = get_video_stats(video_id)
    comments = get_video_comments(video_id, movie_title=movie_title)
    
    return {
        "trailer_video_id": video_id,
        "trailer_views": stats["viewCount"],
        "trailer_likes": stats["likeCount"],
        "trailer_comment_count": stats["commentCount"],
        "trailer_comments": comments
    }

# Quick test if run directly
if __name__ == "__main__":
    test_movie = "A Minecraft Movie"
    test_year = 2025
    print(f"Testing YouTube API for: {test_movie} ({test_year})")
    
    result = get_youtube_data_for_movie(test_movie, test_year)
    print(f"Video ID: {result['trailer_video_id']}")
    print(f"Views: {result['trailer_views']}")
    print(f"Likes: {result['trailer_likes']}")
    print(f"Comments Retrieved: {len(result['trailer_comments'])}")
