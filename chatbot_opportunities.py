import pandas as pd
import json
import os

# Define which intents are strong automation candidates
AUTOMATION_CANDIDATES = {
    'Account Access': {
        'automatable': True,
        'confidence': 'High',
        'chatbot_response': 'Password reset and account access can be fully automated via self-service',
        'deflection_type': 'Full Automation'
    },
    'Delivery Issue': {
        'automatable': True,
        'confidence': 'High',
        'chatbot_response': 'Order tracking status can be retrieved automatically via order ID',
        'deflection_type': 'Full Automation'
    },
    'Refund Query': {
        'automatable': True,
        'confidence': 'Medium',
        'chatbot_response': 'Refund status and eligibility can be checked automatically',
        'deflection_type': 'Partial Automation'
    },
    'Order Amendment': {
        'automatable': True,
        'confidence': 'Medium',
        'chatbot_response': 'Simple order amendments can be handled via self-service portal',
        'deflection_type': 'Partial Automation'
    },
    'General Enquiry': {
        'automatable': True,
        'confidence': 'Medium',
        'chatbot_response': 'FAQ chatbot can handle common information requests',
        'deflection_type': 'Partial Automation'
    },
    'Cancellation Request': {
        'automatable': True,
        'confidence': 'Medium',
        'chatbot_response': 'Cancellation flow can be automated with retention offer step',
        'deflection_type': 'Partial Automation'
    },
    'Account Query': {
        'automatable': True,
        'confidence': 'Medium',
        'chatbot_response': 'Account information queries can be resolved via self-service',
        'deflection_type': 'Partial Automation'
    },
    'Payment Issue': {
        'automatable': False,
        'confidence': 'Low',
        'chatbot_response': 'Payment issues require agent review but chatbot can triage',
        'deflection_type': 'Triage Only'
    },
    'New Order': {
        'automatable': False,
        'confidence': 'Low',
        'chatbot_response': 'New orders should be directed to the ordering system',
        'deflection_type': 'Redirect'
    },
    'Complaint': {
        'automatable': False,
        'confidence': 'Low',
        'chatbot_response': 'Complaints require human empathy and resolution authority',
        'deflection_type': 'Human Required'
    },
}

# Deflection rate estimates by confidence level
DEFLECTION_RATES = {
    'High': 0.75,
    'Medium': 0.50,
    'Low': 0.20
}

def run_chatbot_analysis(input_path='data/processed.csv'):

    print("Loading data...")
    df = pd.read_csv(input_path)

    total_contacts = len(df)
    print(f"Total contacts: {total_contacts:,}")

    # Intent volume
    intent_volume = df['intent_label'].value_counts().reset_index()
    intent_volume.columns = ['intent_label', 'volume']

    # Build opportunity table
    rows = []
    for _, row in intent_volume.iterrows():
        intent = row['intent_label']
        volume = row['volume']
        pct_of_total = round(volume / total_contacts * 100, 1)

        config = AUTOMATION_CANDIDATES.get(intent, {
            'automatable': False,
            'confidence': 'Low',
            'chatbot_response': 'Requires manual review',
            'deflection_type': 'Human Required'
        })

        deflection_rate = DEFLECTION_RATES.get(config['confidence'], 0.0)
        estimated_deflections = int(volume * deflection_rate)
        deflection_pct = round(deflection_rate * 100, 0)

        rows.append({
            'Intent': intent,
            'Volume': volume,
            '% of Total': pct_of_total,
            'Automation Candidate': 'Yes' if config['automatable'] else 'No',
            'Confidence': config['confidence'],
            'Deflection Type': config['deflection_type'],
            'Est. Deflection Rate': f"{deflection_pct:.0f}%",
            'Est. Contacts Deflected': estimated_deflections,
            'Chatbot Response Strategy': config['chatbot_response']
        })

    opportunity_df = pd.DataFrame(rows)
    opportunity_df = opportunity_df.sort_values('Volume', ascending=False)

    print("\nChatbot Opportunity Analysis:")
    print(opportunity_df[['Intent', 'Volume', 'Automation Candidate',
                           'Confidence', 'Est. Deflection Rate',
                           'Est. Contacts Deflected']].to_string(index=False))

    # Overall deflection summary
    total_deflectable = opportunity_df['Est. Contacts Deflected'].sum()
    overall_deflection_pct = round(total_deflectable / total_contacts * 100, 1)

    print(f"\nTotal contacts: {total_contacts:,}")
    print(f"Estimated deflectable contacts: {total_deflectable:,}")
    print(f"Overall deflection opportunity: {overall_deflection_pct}%")

    # Save outputs
    os.makedirs('outputs', exist_ok=True)
    opportunity_df.to_csv('outputs/chatbot_opportunities.csv', index=False)

    summary = {
        'total_contacts': total_contacts,
        'total_deflectable': int(total_deflectable),
        'overall_deflection_pct': overall_deflection_pct,
        'high_confidence_intents': opportunity_df[
            opportunity_df['Confidence'] == 'High'
        ]['Intent'].tolist()
    }

    with open('outputs/chatbot_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\nChatbot opportunity analysis complete.")
    print("Saved to outputs/chatbot_opportunities.csv")

if __name__ == '__main__':
    run_chatbot_analysis()