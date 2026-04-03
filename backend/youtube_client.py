import os
from googleapiclient.discovery import build
from dotenv import load_dotenv

load_dotenv()

class YouTubeClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        if not self.api_key:
            print("YouTube API Key not found. Please provide it in .env or as an argument.")
            self.youtube = None
        else:
            self.youtube = build("youtube", "v3", developerKey=self.api_key)

    def get_comments(self, video_id, max_results=100):
        if not self.youtube:
            # Fallback mock/test data if API Key is missing
            return self._mock_comments()
        
        try:
            results = self.youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                textFormat="plainText",
                maxResults=max_results
            ).execute()

            comments = []
            for item in results.get("items", []):
                comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                author = item["snippet"]["topLevelComment"]["snippet"]["authorDisplayName"]
                comments.append({"author": author, "text": comment})
            
            return comments
        except Exception as e:
            print(f"Error fetching YouTube comments: {e}")
            return self._mock_comments()

    def _mock_comments(self):
        # Mocking data for demonstration if API Key is missing
        return [
            {"author": "User1", "text": "This is amazing! Very helpful tutorial."},
            {"author": "User2", "text": "I didn't quite understand the second part."},
            {"author": "User3", "text": "The quality is a bit low, but the content is great."},
            {"author": "User4", "text": "Worst video I've seen today. Waste of time."},
            {"author": "User5", "text": "Can you make a video on BERT next time?"}
        ]
    
    def extract_video_id(self, url):
        import re
        # Basic regex to handle various YouTube URL formats
        regex = r"(?:v=|\/|embed\/|youtu.be\/)([a-zA-Z0-9_-]{11})"
        match = re.search(regex, url)
        return match.group(1) if match else None
