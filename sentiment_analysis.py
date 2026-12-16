import pandas as pd
from transformers import pipeline
import os

def run_sentiment_analysis(input_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    print("Loading sentiment model...")
    sentiment_pipeline = pipeline(
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
        task="sentiment-analysis",
        max_length=128,
        truncation=True
    )

    print("Running sentiment analysis...")
    print("This will take several minutes on CPU, please wait...")

    # Run in batches to manage memory
    texts = df['clean_text'].tolist()
    batch_size = 64
    results = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_results = sentiment_pipeline(batch)
        results.extend(batch_results)

        if i % 1000 == 0:
            print(f"  Processed {i}/{len(texts)} records...")

    # Extract labels and scores
    df['sentiment'] = [r['label'].capitalize() for r in results]
    df['sentiment_score'] = [r['score'] for r in results]

    # Normalise label names
    df['sentiment'] = df['sentiment'].replace({
        'Positive': 'Positive',
        'Negative': 'Negative',
        'Neutral': 'Neutral'
    })

    print("\nSentiment Distribution:")
    print(df['sentiment'].value_counts())

    print("\nSentiment by Intent:")
    pivot = df.groupby(['intent_label', 'sentiment']).size().unstack(fill_value=0)
    print(pivot)

    # Save
    df.to_csv(input_path, index=False)
    os.makedirs('outputs', exist_ok=True)
    pivot.to_csv('outputs/sentiment_by_intent.csv')
    print("\nSentiment analysis complete. Data saved.")

if __name__ == '__main__':
    run_sentiment_analysis()