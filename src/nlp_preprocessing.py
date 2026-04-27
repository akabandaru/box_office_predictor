import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize the VADER sentiment analyzer (tuned for social media inputs like emojis and punctuation)
# Note: The model struggles with modern emoji usage and context-based slang, but XGBoost will likely handle this
analyzer = SentimentIntensityAnalyzer()

def clean_text(text):
    # Cleans raw YouTube comments by removing URLs and excessive whitespace,
    # while preserving emojis and punctuation for VADER

    if not isinstance(text, str):
        return ""
        
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    
    # Remove extra whitespace and newlines
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def get_vader_score(text):
    # Returns the VADER compound score (-1.0 to 1.0) for each comment
    if not text:
        return 0.0
        
    scores = analyzer.polarity_scores(text)
    return scores['compound']

def process_youtube_comments(comments_string):
    # Takes string of YouTube comments separated by ' ||| ', splits them
    # cleans them, calculates the VADER sentiment score for each 
    # returns the average hype score for the movie

    if not isinstance(comments_string, str) or not comments_string.strip():
        return 0.0
        
    # Split the string back into a list of individual comments
    comments_list = comments_string.split(" ||| ")
    
    if not comments_list:
        return 0.0
        
    total_score = 0.0
    valid_comments = 0
    
    for comment in comments_list:
        cleaned_comment = clean_text(comment)
        if cleaned_comment:  # If comment is not empty after cleaning
            score = get_vader_score(cleaned_comment)
            total_score += score
            valid_comments += 1
            
    if valid_comments == 0:
        return 0.0
        
    # Calculate average sentiment (Hype Score)
    average_score = total_score / valid_comments
    return average_score

if __name__ == "__main__":
    # Quick test
    test_comments = "This movie looks absolutely incredible!!! 🔥 ||| I can't wait to see this. ||| This looks terrible, ruined my childhood 😠"
    print("Testing NLP Processing...")
    hype_score = process_youtube_comments(test_comments)
    print(f"Calculated Hype Score: {hype_score}")
