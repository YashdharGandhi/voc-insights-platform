import pandas as pd
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import os

def train_intent_classifier(input_path='data/processed.csv',
                             model_dir='models'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    X = df['clean_text']
    y = df['intent_label']

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # TF-IDF Vectorizer
    print("\nFitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        strip_accents='unicode'
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Logistic Regression
    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=5.0
    )
    clf.fit(X_train_tfidf, y_train)

    # Evaluate
    print("\nEvaluating...")
    y_pred = clf.predict(X_test_tfidf)

    report = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    print("\nClassification Report:")
    print(report_text)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    cm_df = pd.DataFrame(cm, index=clf.classes_, columns=clf.classes_)

    # Save outputs
    os.makedirs(model_dir, exist_ok=True)

    with open(f'{model_dir}/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    with open(f'{model_dir}/classifier.pkl', 'wb') as f:
        pickle.dump(clf, f)

    with open(f'{model_dir}/classes.json', 'w') as f:
        json.dump(clf.classes_.tolist(), f)

    os.makedirs('outputs', exist_ok=True)
    cm_df.to_csv('outputs/confusion_matrix.csv')

    with open('outputs/classification_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print("\nModel and outputs saved.")
    print(f"Overall Accuracy: {report['accuracy']:.2%}")

    # Apply to full dataset
    print("\nApplying classifier to full dataset...")
    X_all_tfidf = vectorizer.transform(df['clean_text'])
    df['predicted_intent'] = clf.predict(X_all_tfidf)
    df['intent_confidence'] = clf.predict_proba(X_all_tfidf).max(axis=1)

    df.to_csv('data/processed.csv', index=False)
    print("Full dataset updated with predicted intents.")

if __name__ == '__main__':
    train_intent_classifier()