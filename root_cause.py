import pandas as pd
import json
import os

# Manual mapping of intent + topic keywords → root cause
ROOT_CAUSE_MAP = [
    {
        'intent': 'Delivery Issue',
        'keywords': ['delivery', 'tracking', 'courier', 'late', 'arrive', 'shipped'],
        'root_cause': 'Courier / Delivery Delay',
        'recommendation': 'Proactive delivery notifications and courier SLA review'
    },
    {
        'intent': 'Delivery Issue',
        'keywords': ['missing', 'lost', 'not received', 'never arrived'],
        'root_cause': 'Lost or Missing Order',
        'recommendation': 'Improve order tracking visibility and loss claim process'
    },
    {
        'intent': 'Account Access',
        'keywords': ['password', 'reset', 'login', 'cant access', 'locked'],
        'root_cause': 'Login / Password Problems',
        'recommendation': 'Self-service password reset chatbot deflection opportunity'
    },
    {
        'intent': 'Account Access',
        'keywords': ['register', 'sign up', 'create account', 'verification'],
        'root_cause': 'Account Registration Issues',
        'recommendation': 'Simplify registration flow and add in-app guidance'
    },
    {
        'intent': 'Refund Query',
        'keywords': ['refund', 'money back', 'charged', 'overcharged', 'credit'],
        'root_cause': 'Refund / Billing Dispute',
        'recommendation': 'Automate refund status updates via self-service portal'
    },
    {
        'intent': 'Payment Issue',
        'keywords': ['payment', 'card', 'declined', 'failed', 'charge'],
        'root_cause': 'Payment Processing Failure',
        'recommendation': 'Improve payment error messaging and retry guidance'
    },
    {
        'intent': 'Cancellation Request',
        'keywords': ['cancel', 'cancellation', 'stop', 'end subscription'],
        'root_cause': 'Subscription Cancellation',
        'recommendation': 'Add self-service cancellation with retention offer'
    },
    {
        'intent': 'Order Amendment',
        'keywords': ['change', 'update', 'modify', 'address', 'wrong item'],
        'root_cause': 'Order Modification Request',
        'recommendation': 'Allow order amendments via self-service within time window'
    },
    {
        'intent': 'Complaint',
        'keywords': ['complaint', 'unhappy', 'disappointed', 'terrible', 'awful'],
        'root_cause': 'Service Dissatisfaction',
        'recommendation': 'Priority routing to senior agents with resolution authority'
    },
    {
        'intent': 'General Enquiry',
        'keywords': ['question', 'help', 'information', 'query', 'advice'],
        'root_cause': 'General Information Request',
        'recommendation': 'FAQ chatbot deflection for common information queries'
    },
]

def assign_root_cause(row):
    text = str(row['clean_text']).lower()
    intent = str(row['intent_label'])

    for mapping in ROOT_CAUSE_MAP:
        if mapping['intent'] == intent:
            if any(kw in text for kw in mapping['keywords']):
                return mapping['root_cause']

    # Fallback to intent-based root cause
    return f"{intent} - General"

def assign_recommendation(root_cause):
    for mapping in ROOT_CAUSE_MAP:
        if mapping['root_cause'] == root_cause:
            return mapping['recommendation']
    return 'Review contact patterns and consider self-service options'

def run_root_cause_analysis(input_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    print("Assigning root causes...")
    df['root_cause'] = df.apply(assign_root_cause, axis=1)
    df['recommendation'] = df['root_cause'].apply(assign_recommendation)

    # Root cause frequency
    root_cause_freq = df['root_cause'].value_counts()
    root_cause_pct = (root_cause_freq / len(df) * 100).round(1)

    root_cause_summary = pd.DataFrame({
        'count': root_cause_freq,
        'percentage': root_cause_pct
    })

    print("\nRoot Cause Analysis:")
    print(root_cause_summary.head(15))

    # Root cause by intent
    root_cause_by_intent = df.groupby(
        ['intent_label', 'root_cause']
    ).size().reset_index(name='count')

    root_cause_by_intent = root_cause_by_intent.sort_values(
        'count', ascending=False
    )

    # Save outputs
    os.makedirs('outputs', exist_ok=True)
    df.to_csv(input_path, index=False)
    root_cause_summary.to_csv('outputs/root_cause_summary.csv')
    root_cause_by_intent.to_csv('outputs/root_cause_by_intent.csv', index=False)

    print("\nRoot cause analysis complete.")
    print(f"Top root causes saved to outputs/root_cause_summary.csv")

    # Print top recommendations
    print("\nTop Recommendations:")
    top_causes = root_cause_summary.head(5).index.tolist()
    for cause in top_causes:
        rec = assign_recommendation(cause)
        pct = root_cause_pct[cause]
        print(f"  [{pct}%] {cause}: {rec}")

if __name__ == '__main__':
    run_root_cause_analysis()