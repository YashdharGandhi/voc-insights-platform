# Data

`customer_support.csv` is the Bitext Customer Support LLM Chatbot Training Dataset (27K responses, v11), published by Bitext on Hugging Face:
https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

It is included here unchanged, under the Community Data License Agreement – Sharing, Version 1.0 (full text in `LICENSE-CDLA-Sharing-1.0.txt`). The customer messages are synthetic, so no real customer data is involved.

Running `preprocess.py` on this file removes duplicates, missing and very short records, leaving the 24,611 contacts used in the analysis.
