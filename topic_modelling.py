import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import os
import json

def run_topic_modelling(input_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    # Use a sample to keep it manageable on CPU
    print("Sampling 5000 records for topic modelling...")
    df_sample = df.sample(n=5000, random_state=42).reset_index(drop=True)
    texts = df_sample['clean_text'].tolist()

    # Load sentence transformer model
    print("Loading sentence transformer model...")
    print("This may take a few minutes on first run (downloading model)...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    # Generate embeddings
    print("Generating embeddings...")
    print("This will take 10-15 minutes on CPU — please wait...")
    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32
    )

    # Save embeddings for reuse in semantic search later
    os.makedirs('models', exist_ok=True)
    np.save('models/sample_embeddings.npy', embeddings)
    df_sample.to_csv('data/topic_sample.csv', index=False)
    print("Embeddings saved.")

    # Configure BERTopic
    print("Running BERTopic...")
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 2),
        stop_words='english',
        min_df=5
    )

    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer_model,
        nr_topics=15,
        verbose=True
    )

    topics, probs = topic_model.fit_transform(texts, embeddings)

    # Get topic info
    topic_info = topic_model.get_topic_info()
    print("\nTop Topics Discovered:")
    print(topic_info[['Topic', 'Count', 'Name']].head(15))

    # Get keywords per topic
    topic_keywords = {}
    for topic_id in topic_info['Topic'].tolist():
        if topic_id != -1:
            words = topic_model.get_topic(topic_id)
            if words:
                keywords = [w[0] for w in words[:8]]
                topic_keywords[f"Topic_{topic_id}"] = keywords

    # Assign topics back to sample
    df_sample['topic_id'] = topics
    df_sample['topic_prob'] = probs

    # Map topic labels
    topic_label_map = {}
    for topic_id in topic_info['Topic'].tolist():
        if topic_id != -1:
            words = topic_model.get_topic(topic_id)
            if words:
                top_words = [w[0] for w in words[:3]]
                topic_label_map[topic_id] = '_'.join(top_words)
        else:
            topic_label_map[-1] = 'miscellaneous'

    df_sample['topic_label'] = df_sample['topic_id'].map(topic_label_map)

    # Save outputs
    os.makedirs('outputs', exist_ok=True)
    df_sample.to_csv('data/topic_sample.csv', index=False)
    topic_info.to_csv('outputs/topic_info.csv', index=False)

    with open('outputs/topic_keywords.json', 'w') as f:
        json.dump(topic_keywords, f, indent=2)

    # Save topic model
    topic_model.save('models/bertopic_model')

    print("\nTopic modelling complete.")
    print(f"Topics saved to outputs/topic_info.csv")
    print(f"Keywords saved to outputs/topic_keywords.json")

    # Print contact drivers summary
    print("\nContact Drivers Summary:")
    driver_summary = df_sample.groupby('topic_label')['topic_id'].count().sort_values(ascending=False)
    print(driver_summary.head(10))

if __name__ == '__main__':
    run_topic_modelling()