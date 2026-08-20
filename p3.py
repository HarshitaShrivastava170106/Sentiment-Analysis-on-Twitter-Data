import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download stopwords (only needed once)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Preprocessing function
def preprocess_tweet(tweet):
    # Remove URLs, mentions, hashtags
    tweet = re.sub(r"http\S+|@\S+|#\S+", "", tweet)
    # Remove non-alphabetic characters
    tweet = re.sub(r"[^a-zA-Z\s]", "", tweet)
    # Lowercase
    tweet = tweet.lower()
    # Remove stopwords
    words = [w for w in tweet.split() if w not in stop_words]
    return " ".join(words)

# Sample dataset
tweets = [
    "I love this movie!",
    "This is the worst day ever...",
    "It’s okay, nothing special."
]
labels = ["positive", "negative", "neutral"]

# Preprocess tweets
cleaned_tweets = [preprocess_tweet(t) for t in tweets]

# Convert to TF-IDF features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(cleaned_tweets)

# Train classifier
model = LogisticRegression()
model.fit(X, labels)

# Test predictions
test_tweets = [
    "I hate this product",
    "Wow, that was amazing!",
    "Not bad, just average"
]

for tw in test_tweets:
    sentiment = model.predict(vectorizer.transform([preprocess_tweet(tw)]))[0]
    print(f"Tweet: {tw} --> Sentiment: {sentiment}")
