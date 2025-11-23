import requests
import pandas as pd
import re
from bs4 import BeautifulSoup
import html
from transformers import pipeline
import torch
import math
import time
from dotenv import load_dotenv
import os

load_dotenv()
VIDEO_ID = 'eXdVDhOGqoE'
URL = "https://www.googleapis.com/youtube/v3/commentThreads"
BATCH_SIZE = 10
API_KEY = os.getenv("API_KEY")
PATH = os.getenv("PATH")
params = {
    "part": "snippet",
    "videoId": VIDEO_ID,
    "maxResults": 100,
    "key": API_KEY
}

emoji_pattern = re.compile(
    "["
    u"\U0001F600-\U0001F64F"
    u"\U0001F300-\U0001F5FF"
    u"\U0001F680-\U0001F6FF"
    u"\U0001F1E0-\U0001F1FF"
    u"\U00002700-\U000027BF"
    u"\U0001F900-\U0001F9FF"
    u"\U00002600-\U000026FF"
    "]+", flags=re.UNICODE
)


# --- 1. DATA FUNCTIONS ---
def get_data(yt_url, api_params):
    new_data = []
    print(f"Fetching comments for video ID: {api_params['videoId']}...")
    while True:
        response = requests.get(yt_url, params=api_params)
        if response.status_code != 200:
            print("Error fetching data:", response.text)
            break

        data = response.json()
        for item in data['items']:
            comment = item['snippet']['topLevelComment']['snippet']
            new_data.append({
                'author': comment['authorDisplayName'],
                'text': comment['textDisplay'],
                'likes_count': comment['likeCount']
            })

        next_page_token = data.get('nextPageToken')
        if not next_page_token:
            break
        api_params['pageToken'] = next_page_token
    return new_data


def create_dataframe():
    return pd.DataFrame(columns=['author', 'text', 'likes_count'])


def transformation_func(df, new_data, emoji_pattern):
    # Concatenate new data
    new_df = pd.DataFrame(new_data)
    df = pd.concat([df, new_df], ignore_index=True)

    # Ensure text column is string and lowercase
    df['text'] = df['text'].astype(str).str.lower()

    # Remove emojis
    df['text'] = df['text'].str.replace(emoji_pattern, '', regex=True)

    # Function to clean HTML and unwanted patterns
    def clean_text(text):
        # Remove HTML tags
        text = BeautifulSoup(text, "html.parser").get_text()
        # Decode HTML entities
        text = html.unescape(text)
        # Remove leftover timestamps like t=413">6:53
        text = re.sub(r't=\d+">[\d:]+', '', text)
        # Remove extra spaces and newlines
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    df['text'] = df['text'].apply(clean_text)

    return df


def classify_comments_batch(df, batch_size=32):

    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=device
    )

    candidate_labels = ["pro_IA", "anti_IA", "discussion"]
    classifications = []

    total = len(df)
    num_batches = math.ceil(total / batch_size)

    print(f"Classifying {total} comments in {num_batches} batches (batch_size={batch_size})...")

    for i in range(num_batches):
        batch_comments = df['text'][i * batch_size:(i + 1) * batch_size].tolist()
        try:
            results = classifier(batch_comments, candidate_labels=candidate_labels)


            for result in results:
                classifications.append(result['labels'][0])
        except Exception as e:
            print(f"Error in batch {i + 1}: {e}")
            # fallback to 'discussion' for all comments in this batch
            classifications.extend(["discussion"] * len(batch_comments))

        print(f"Batch {i + 1}/{num_batches} done...")

    df['classification'] = classifications
    return df

# --- 3. MAIN EXECUTION ---
if __name__ == "__main__":
    start = time.time()
    data = get_data(URL, params)
    youtube_df = create_dataframe()
    youtube_df = transformation_func(youtube_df, data, emoji_pattern)
    youtube_df = classify_comments_batch(youtube_df, batch_size=32)
    file_path = os.path.join(PATH, "youtube_comments.xlsx")
    youtube_df.to_excel(file_path, index=False, engine='openpyxl')
    print(youtube_df.head())
    time.sleep(1)
    end = time.time()
    print(f"Total runtime of the program is {end - start} seconds")