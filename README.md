# Voice of Customer Analytics Platform

An end-to-end NLP platform that turns 24,611 customer support contacts into clear contact drivers, root causes and self-service opportunities, shown in a Streamlit dashboard. Plain-English summaries come from a Llama 3.2 model running locally through Ollama, so the contact data never leaves the machine.

The contacts come from the public Bitext customer support dataset. Its original intents (such as `track_order` or `recover_password`) are remapped to 10 contact categories for an online pharmacy setting.

## Results

| | Result |
|---|---|
| Contacts analysed | 24,611 after removing duplicates, missing and very short records |
| Intent classifier | 0.995 weighted F1 (99.51% accuracy) across 10 contact categories, using TF-IDF and logistic regression |
| Topic modelling | 15 contact drivers with BERTopic, reduced from 167 raw topic clusters (5,000-contact sample) |
| Self-service opportunity | An estimated 52.5% of contacts (c. 12,900) could be handled fully or partly by a chatbot |

The deflection figure is an estimate. Each category is rated for how well it can be automated, and a set deflection rate is applied by confidence (75% high, 50% medium, 20% low).

The high F1 partly reflects the dataset: its customer messages follow regular patterns, so a simple model separates them well. Real contact data would be messier, which is one reason a light, explainable model was chosen over a large one.

## How it works

| Step | File | Method |
|---|---|---|
| 1. Clean | `preprocess.py` | Remove duplicates, missing and short records; clean text; remap intents to 10 categories |
| 2. Intent | `intent_classification.py` | TF-IDF features and logistic regression, stratified 80/20 split |
| 3. Sentiment | `sentiment_analysis.py` | Pretrained RoBERTa sentiment model (`cardiffnlp/twitter-roberta-base-sentiment-latest`), run in batches |
| 4. Topics | `topic_modelling.py` | BERTopic on `all-MiniLM-L6-v2` sentence embeddings, reduced to 15 topics |
| 5. Root cause | `root_cause.py` | Maps each intent and its topic keywords to a root cause and a recommendation |
| 6. Self-service | `chatbot_opportunities.py` | Rates each category for automation and estimates deflection |
| 7. Search | `embeddings.py` | Semantic search over all contacts using sentence embeddings and cosine similarity |
| 8. Dashboard | `app.py` | Streamlit pages for intents, sentiment, drivers and root causes, chatbot opportunities, custom analysis and search, with local Llama 3.2 summaries |

## Data

The dataset is included in `data/customer_support.csv`, so there is nothing extra to download. It is the [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), shared unchanged under the Community Data License Agreement – Sharing 1.0 (see `data/README.md`). The messages are synthetic, so no real customer data is involved.

## Run it on your computer

You need [Python](https://www.python.org/downloads/) 3.10 or newer (tested on 3.14) and [Git](https://git-scm.com/downloads). The first run downloads the language models (about 1 GB) and takes around 10 minutes on a laptop CPU; after that the dashboard opens straight away.

**1. Download the project and install what it needs**

```bash
git clone https://github.com/YashdharGandhi/voc-insights-platform.git
cd voc-insights-platform
python3 -m venv venv             # on Windows: python -m venv venv
source venv/bin/activate         # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Run the analysis, in this order**

```bash
python preprocess.py
python intent_classification.py
python sentiment_analysis.py
python topic_modelling.py
python root_cause.py
python chatbot_opportunities.py
python embeddings.py
```

Each step saves its results in `data/`, `models/` and `outputs/` for the next one.

**3. Open the dashboard**

```bash
streamlit run app.py
```

**4. Plain-English summaries (optional)**

Install [Ollama](https://ollama.com), then run `ollama pull llama3.2` and keep `ollama serve` running in another terminal. Without it, the dashboard still works and shows a notice where the summaries would be.

## Limitations

- The dataset is cleaner and more regular than real contact-centre data, so the classifier scores are optimistic.
- Topic modelling runs on a 5,000-contact sample to keep it practical on a laptop CPU.
- Root causes and deflection rates are rule-based estimates, not measured outcomes.

## Author

Yashdhar Gandhi · [datanarrative.co.uk](https://datanarrative.co.uk) · [GitHub](https://github.com/YashdharGandhi)
