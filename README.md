# YouTube Comments Classification

This project collects YouTube comments from a video, cleans and preprocesses the text, and classifies the comments into **pro_IA**, **anti_IA**, or **discussion** using **zero-shot NLP classification** with HuggingFace Transformers.

---

## Features

- Fetch comments from any public YouTube video using the **YouTube Data API v3**.
- Clean and preprocess text:
  - Remove emojis
  - Remove HTML tags and entities
  - Lowercase text and strip whitespace
- Classify comments automatically using **zero-shot classification** (`facebook/bart-large-mnli`) on **GPU if available**.
- Export results to Excel for analysis.
