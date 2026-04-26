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

# Searches for a movie trailer and returns the video ID.
def search_trailer(movie_title, release_year):
    # Build a highly specific query to ensure we get the official trailer
    query = f"{movie_title} official trailer {release_year}"
    try:
        request = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=1
        )
        response = request.execute()
        
        if response['items']:
            return response['items'][0]['id']['videoId']
        return None
    except HttpError as e:
        print(f"HTTP error {e.resp.status} during search: {e.content}")
        return None

def get_video_stats(video_id):
    """Fetches view count, like count, and comment count for a given video ID."""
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

def get_video_comments(video_id, max_results=100):
    """Fetches the top comments for a given video ID."""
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
        # Comments are often disabled for official trailers, so we catch this gracefully
        if e.resp.status == 403:
            print(f"Comments are disabled for video {video_id}.")
        else:
            print(f"HTTP error {e.resp.status} fetching comments: {e.content}")
        return []

def get_youtube_data_for_movie(movie_title, release_year):
    """
    Master function to get all YouTube features for a movie.
    Returns a dictionary with views, likes, comment counts, and a list of comment text.
    """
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
    comments = get_video_comments(video_id)
    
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
