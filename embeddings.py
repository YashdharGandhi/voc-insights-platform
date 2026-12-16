import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import json

def run_semantic_search(query, embeddings, texts, df, top_k=5):
    """Return top_k most semantically similar records to query."""
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode([query])

    # Cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = similarities.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            'text': texts[idx],
            'intent': df.iloc[idx]['intent_label'],
            'similarity_score': round(float(similarities[idx]), 4)
        })

    return results

def run_embeddings(input_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    # Use a sample for embeddings to keep it manageable on CPU
    print("Sampling 3000 records for semantic search index...")
    df_embed = df.sample(n=3000, random_state=42).reset_index(drop=True)
    texts = df_embed['clean_text'].tolist()

    # Load model
    print("Loading sentence transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Generate embeddings
    print("Generating embeddings...")
    print("This will take 5-10 minutes on CPU...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32
    )

    print(f"Embeddings shape: {embeddings.shape}")

    # Save embeddings and index
    os.makedirs('models', exist_ok=True)
    np.save('models/search_embeddings.npy', embeddings)
    df_embed.to_csv('data/search_index.csv', index=False)

    print("Embeddings saved to models/search_embeddings.npy")
    print("Search index saved to data/search_index.csv")

    # Test semantic search
    print("\nTesting semantic search...")
    test_queries = [
        "late prescription delivery",
        "cant log into my account",
        "want to cancel my order",
        "payment not going through"
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        results = run_semantic_search(
            query, embeddings, texts, df_embed, top_k=3
        )
        for i, r in enumerate(results, 1):
            print(f"  {i}. [{r['intent']}] (score: {r['similarity_score']}) {r['text'][:80]}...")

    # Save search metadata
    metadata = {
        'total_indexed': len(df_embed),
        'embedding_model': 'all-MiniLM-L6-v2',
        'embedding_dim': embeddings.shape[1],
        'sample_queries': test_queries
    }

    os.makedirs('outputs', exist_ok=True)
    with open('outputs/embeddings_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nEmbeddings and semantic search index complete.")

if __name__ == '__main__':
    run_embeddings()