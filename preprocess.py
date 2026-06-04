import sys
try:
    import pandas as pd
except Exception:
    sys.stderr.write("Error: pandas is required but not installed. Install with `pip install pandas`\n")
    sys.exit(1)
import re

# Intent remapping to pharmacy-relevant labels
INTENT_MAP = {
    'cancel_order': 'Cancellation Request',
    'track_order': 'Delivery Issue',
    'delivery_period': 'Delivery Issue',
    'change_order': 'Order Amendment',
    'place_order': 'New Order',
    'get_invoice': 'Account Query',
    'check_invoices': 'Account Query',
    'payment_issue': 'Payment Issue',
    'change_shipping_address': 'Order Amendment',
    'set_up_shipping_address': 'Order Amendment',
    'account_access': 'Account Access',
    'create_account': 'Account Access',
    'delete_account': 'Account Access',
    'edit_account': 'Account Access',
    'recover_password': 'Account Access',
    'registration_problems': 'Account Access',
    'switch_account': 'Account Access',
    'newsletter_subscription': 'General Enquiry',
    'contact_customer_service': 'General Enquiry',
    'customer_service': 'General Enquiry',
    'complaint': 'Complaint',
    'review': 'General Enquiry',
    'check_cancellation_fee': 'Cancellation Request',
    'check_refund_policy': 'Refund Query',
    'track_refund': 'Refund Query',
    'get_refund': 'Refund Query',
    'check_payment_methods': 'Payment Issue',
}

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove placeholders like {{Order Number}}
    text = re.sub(r'\{\{.*?\}\}', '', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # Remove punctuation except apostrophes
    text = re.sub(r"[^\w\s']", '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(input_path='data/customer_support.csv',
               output_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    # Keep only relevant columns
    df = df[['instruction', 'intent', 'category']].copy()
    df.rename(columns={'instruction': 'text'}, inplace=True)

    # Drop missing
    df.dropna(subset=['text', 'intent'], inplace=True)

    # Drop duplicates
    df.drop_duplicates(subset='text', inplace=True)

    # Clean text
    print("Cleaning text...")
    df['clean_text'] = df['text'].apply(clean_text)

    # Remove empty strings after cleaning
    df = df[df['clean_text'].str.len() > 10]

    # Remap intents
    print("Remapping intents...")
    df['intent_label'] = df['intent'].map(INTENT_MAP)
    df['intent_label'] = df['intent_label'].fillna('General Enquiry')

    print(f"Final dataset size: {len(df)} rows")
    print(f"\nIntent distribution:\n{df['intent_label'].value_counts()}")

    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

if __name__ == '__main__':
    preprocess()