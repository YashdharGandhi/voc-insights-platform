# VoC Insights Platform

Streamlit dashboard for voice-of-customer analytics. The app loads processed
contact data, sentiment outputs, root-cause summaries, chatbot opportunities,
and semantic-search embeddings when those artifacts are present.

## Features

- Executive summary with contact, intent, sentiment, and automation metrics.
- Intent, sentiment, root-cause, and chatbot opportunity analysis pages.
- Optional local LLM summary generation through Ollama.
- Semantic search over precomputed sentence-transformer embeddings.

## Project Files

```text
app.py
chatbot_opportunities.py
embeddings.py
intent_classification.py
preprocess.py
requirements.txt
root_cause.py
sentiment_analysis.py
topic_modelling.py
```

The dashboard expects generated artifacts such as `data/processed.csv`,
`outputs/chatbot_opportunities.csv`, `outputs/root_cause_summary.csv`,
`models/search_embeddings.npy`, and `data/search_index.csv`.

## Run Locally

```bash
git clone https://github.com/YashdharGandhi/voc-insights-platform.git
cd voc-insights-platform
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Start Ollama locally if you want the optional executive summary generation:

```bash
ollama serve
ollama pull llama3.2
```

GitHub does not currently report a license for this repository.
