import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as pxa
import plotly.graph_objects as go
import json
import plotly.express as px
import os
import requests
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VoC Insights Platform",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── STYLING ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.kpi-card {
    background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
    border-radius: 12px;
    padding: 20px 24px;
    color: white;
    margin-bottom: 10px;
}
.kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
}
.kpi-label {
    font-size: 0.85rem;
    color: #a8c8e8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
}
.kpi-delta {
    font-size: 0.8rem;
    color: #7ecba1;
    margin-top: 4px;
}
.insight-box {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    border-left: 4px solid #2d6a9f;
    border-radius: 8px;
    padding: 16px 20px;
    color: #e0e0e0;
    margin: 10px 0;
    font-size: 0.92rem;
    line-height: 1.6;
}
.section-header {
    color: #ffffff;
    font-size: 1.1rem;
    font-weight: 600;
    margin: 20px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 2px solid #2d6a9f;
}
.llm-summary {
    background: linear-gradient(135deg, #0d2137, #1a3a5c);
    border: 1px solid #2d6a9f;
    border-radius: 12px;
    padding: 20px 24px;
    color: #e8f4fd;
    font-size: 0.95rem;
    line-height: 1.8;
    margin: 16px 0;
}
.warning-box {
    background: #2d1b00;
    border-left: 4px solid #ff9800;
    border-radius: 8px;
    padding: 12px 16px;
    color: #ffcc80;
    margin: 10px 0;
    font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)

# ─── DATA LOADING ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('data/processed.csv')
    return df

@st.cache_data
def load_chatbot_data():
    path = 'outputs/chatbot_opportunities.csv'
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_root_cause_data():
    path = 'outputs/root_cause_summary.csv'
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_resource
def load_embeddings():
    if os.path.exists('models/search_embeddings.npy') and \
       os.path.exists('data/search_index.csv'):
        embeddings = np.load('models/search_embeddings.npy')
        index_df = pd.read_csv('data/search_index.csv')
        return embeddings, index_df
    return None, None

@st.cache_resource
def load_search_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

# ─── LLM SUMMARY ─────────────────────────────────────────────────────────────
def generate_llm_summary(stats: dict) -> str:
    prompt = f"""You are a senior customer insight analyst at a digital healthcare company.
Write a concise, professional executive summary (3-4 sentences) based on the following
filtered customer contact data. Focus on business impact, risks, and actionable recommendations.
Do not use bullet points. Write in flowing analytical prose.

Data:
- Total contacts in selection: {stats['total']}
- Intent breakdown: {stats['intents']}
- Sentiment breakdown: {stats['sentiment']}
- Top root cause: {stats['top_root_cause']} ({stats['top_root_cause_pct']}% of selection)
- Negative sentiment rate: {stats['neg_pct']}%
- Estimated automation opportunity: {stats['automation_pct']}% of contacts

Write the summary now:"""

    try:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={'model': 'llama3.2', 'prompt': prompt, 'stream': False},
            timeout=60
        )
        if response.status_code == 200:
            return response.json().get('response', '').strip()
        return None
    except Exception:
        return None

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def kpi_card(label, value, delta=None):
    delta_html = f'<div class="kpi-delta">▲ {delta}</div>' if delta else ''
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)

def insight_box(text):
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)

def make_chart(fig, height=400):
    fig.update_layout(
        height=height,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        margin=dict(l=10, r=10, t=30, b=10)
    )
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.1)')
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.1)')
    return fig

SENTIMENT_COLORS = {
    'Positive': '#2ecc71',
    'Neutral': '#95a5a6',
    'Negative': '#e74c3c'
}

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
df = load_data()
has_sentiment = 'sentiment' in df.columns
has_root_cause = 'root_cause' in df.columns
has_confidence = 'intent_confidence' in df.columns

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
st.sidebar.markdown("## VoC Analytics Platform")
st.sidebar.markdown("*Customer Insight Dashboard*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Summary",
        "Intent Analysis",
        "Sentiment Analysis",
        "Contact Drivers & Root Cause Analysis",
        "Chatbot & Self-Service Opportunities",
        "Custom Analysis",
        "Semantic Search"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Pipeline Status**")
st.sidebar.success(f"✅ {len(df):,} contacts loaded")

if has_confidence:
    st.sidebar.success("✅ Intent classification complete")
else:
    st.sidebar.warning("⏳ Intent classification pending")

if has_sentiment:
    st.sidebar.success("✅ Sentiment analysis complete")
else:
    st.sidebar.warning("⏳ Sentiment analysis pending")

if has_root_cause:
    st.sidebar.success("✅ Root cause analysis complete")
else:
    st.sidebar.warning("⏳ Root cause pending")

try:
    r = requests.get('http://localhost:11434/api/tags', timeout=2)
    ollama_available = r.status_code == 200
except Exception:
    ollama_available = False

if ollama_available:
    st.sidebar.success("✅ Local LLM (Ollama) connected")
else:
    st.sidebar.warning("⚠️ Ollama not running")

# ─── PAGE 1: EXECUTIVE SUMMARY ───────────────────────────────────────────────
if page == "Executive Summary":
    st.title("Voice of Customer Analytics Platform")
    st.markdown("### Executive Summary — Customer Insight Dashboard")
    insight_box(
        "This dashboard presents an end-to-end analysis of 24,611 customer support contacts, "
        "covering intent classification, sentiment analysis, root cause identification, and "
        "chatbot automation opportunity assessment. Use the navigation panel to explore each "
        "analytical dimension in detail."
    )
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    top_intent = df['intent_label'].value_counts().index[0]
    top_intent_pct = round(df['intent_label'].value_counts().iloc[0] / len(df) * 100, 1)

    with col1:
        kpi_card("Total Contacts Analysed", f"{len(df):,}")
    with col2:
        kpi_card("Top Contact Driver", top_intent, f"{top_intent_pct}% of all contacts")
    with col3:
        if has_sentiment:
            neg_pct = round((df['sentiment'] == 'Negative').sum() / len(df) * 100, 1)
            kpi_card("Negative Sentiment Rate", f"{neg_pct}%", "Complaints highest at 65%")
        else:
            kpi_card("Negative Sentiment Rate", "Pending")
    with col4:
        if os.path.exists('outputs/chatbot_summary.json'):
            with open('outputs/chatbot_summary.json') as f:
                cs = json.load(f)
            kpi_card("Automation Opportunity", f"{cs['overall_deflection_pct']}%",
                    f"{cs['total_deflectable']:,} contacts deflectable")
        else:
            kpi_card("Automation Opportunity", "Pending")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Contact Volume by Intent</div>', unsafe_allow_html=True)
        intent_counts = df['intent_label'].value_counts().reset_index()
        intent_counts.columns = ['Intent', 'Count']
        fig = px.bar(intent_counts, x='Count', y='Intent', orientation='h',
                    color='Count', color_continuous_scale='Blues')
        fig = make_chart(fig, 380)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="exec_intent_bar")
        insight_box(
            f"Account Access and General Enquiry together account for "
            f"{round((df['intent_label'].isin(['Account Access','General Enquiry']).sum()/len(df))*100,1)}% "
            f"of all contacts — the primary drivers of contact volume."
        )

    with col2:
        if has_sentiment:
            st.markdown('<div class="section-header">Overall Sentiment Distribution</div>', unsafe_allow_html=True)
            sentiment_counts = df['sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            fig = px.pie(sentiment_counts, values='Count', names='Sentiment',
                        color='Sentiment', color_discrete_map=SENTIMENT_COLORS, hole=0.4)
            fig = make_chart(fig, 380)
            st.plotly_chart(fig, use_container_width=True, key="exec_sentiment_pie")
            neg_count = (df['sentiment'] == 'Negative').sum()
            insight_box(
                f"{neg_count:,} contacts carry negative sentiment. Complaint contacts show "
                f"the highest negative rate at 65%, followed by Account Access at 28%. "
                f"These represent priority areas for service improvement."
            )

    st.markdown("---")
    st.markdown("### Key Business Insights")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### Top Contact Drivers")
        for intent, count in df['intent_label'].value_counts().head(3).items():
            pct = round(count / len(df) * 100, 1)
            st.markdown(f"**{intent}** — {count:,} contacts ({pct}%)")

    with col2:
        st.markdown("#### Highest Risk Areas")
        if has_sentiment:
            neg_by_intent = df[df['sentiment'] == 'Negative']['intent_label'].value_counts().head(3)
            for intent, count in neg_by_intent.items():
                st.markdown(f"**{intent}** — {count:,} negative contacts")

    with col3:
        st.markdown("#### Quick Automation Wins")
        for intent in ['Account Access', 'Delivery Issue', 'General Enquiry']:
            count = len(df[df['intent_label'] == intent])
            st.markdown(f"**{intent}** — {count:,} contacts")

# ─── PAGE 2: INTENT ANALYSIS ─────────────────────────────────────────────────
elif page == "Intent Analysis":
    st.title("Intent Analysis")
    insight_box(
        "Intent classification assigns each customer contact to one of 10 operational categories "
        "using a TF-IDF + Logistic Regression model trained on 19,688 labelled examples. "
        "The classifier achieved 99.51% accuracy on the held-out test set of 4,923 contacts."
    )
    st.markdown("---")

    intent_counts = df['intent_label'].value_counts().reset_index()
    intent_counts.columns = ['Intent', 'Count']
    intent_counts['Percentage'] = (intent_counts['Count'] / len(df) * 100).round(1)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("Total Intents", "10 Categories")
    with col2:
        kpi_card("Classifier Accuracy", "99.51%")
    with col3:
        kpi_card("Training Samples", "19,688")
    with col4:
        kpi_card("Test Samples", "4,923")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Intent Distribution — Volume</div>', unsafe_allow_html=True)
        fig = px.bar(intent_counts, x='Intent', y='Count',
                    color='Count', color_continuous_scale='Blues', text='Count')
        fig.update_traces(textposition='outside')
        fig = make_chart(fig, 420)
        fig.update_layout(showlegend=False, xaxis_tickangle=45,
                         margin=dict(l=10, r=10, t=30, b=80))
        st.plotly_chart(fig, use_container_width=True, key="intent_vol_bar")

    with col2:
        st.markdown('<div class="section-header">Intent Share of Total Contacts</div>', unsafe_allow_html=True)
        fig = px.pie(intent_counts, values='Count', names='Intent',
                    hole=0.35, color_discrete_sequence=px.colors.qualitative.Set3)
        fig = make_chart(fig, 420)
        st.plotly_chart(fig, use_container_width=True, key="intent_share_pie")

    insight_box(
        "General Enquiry (22.6%) and Account Access (22.1%) dominate contact volume, "
        "collectively representing 44.7% of all customer contacts. This concentration "
        "suggests significant self-service deflection potential in these two categories alone."
    )

    if has_confidence:
        st.markdown("---")
        st.markdown('<div class="section-header">Classifier Confidence Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(df, x='intent_confidence', nbins=50,
                          color_discrete_sequence=['#2d6a9f'],
                          labels={'intent_confidence': 'Confidence Score', 'count': 'Number of Contacts'})
        fig = make_chart(fig, 320)
        st.plotly_chart(fig, use_container_width=True, key="intent_confidence_hist")
        high_conf = (df['intent_confidence'] > 0.8).sum()
        insight_box(
            f"{high_conf:,} contacts ({round(high_conf/len(df)*100,1)}%) were classified "
            f"with confidence above 80%, indicating robust model performance across the majority "
            f"of the contact population."
        )

    st.markdown("---")
    st.markdown('<div class="section-header">Intent Volume — Full Table</div>', unsafe_allow_html=True)
    st.dataframe(intent_counts, use_container_width=True, hide_index=True)

# ─── PAGE 3: SENTIMENT ANALYSIS ──────────────────────────────────────────────
elif page == "Sentiment Analysis":
    st.title("Sentiment Analysis")
    insight_box(
        "Sentiment was classified using DistilBERT fine-tuned on SST-2 "
        "(distilbert-base-uncased-finetuned-sst-2-english). The model assigns Positive or Negative "
        "sentiment to each contact. The high Neutral-equivalent rate reflects the transactional "
        "nature of customer support language. A domain-specific fine-tuned model would improve "
        "sentiment granularity in a production deployment."
    )
    st.markdown("---")

    if not has_sentiment:
        st.warning("Run sentiment_analysis.py to populate this page.")
        st.stop()

    pos_pct = round((df['sentiment'] == 'Positive').sum() / len(df) * 100, 2)
    neu_pct = round((df['sentiment'] == 'Neutral').sum() / len(df) * 100, 1)
    neg_pct = round((df['sentiment'] == 'Negative').sum() / len(df) * 100, 1)
    neg_count = (df['sentiment'] == 'Negative').sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("Positive Sentiment", f"{pos_pct}%")
    with col2:
        kpi_card("Neutral Sentiment", f"{neu_pct}%")
    with col3:
        kpi_card("Negative Sentiment", f"{neg_pct}%")
    with col4:
        kpi_card("Total Negative Contacts", f"{neg_count:,}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Overall Sentiment Distribution</div>', unsafe_allow_html=True)
        sentiment_counts = df['sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        fig = px.pie(sentiment_counts, values='Count', names='Sentiment',
                    color='Sentiment', color_discrete_map=SENTIMENT_COLORS, hole=0.4)
        fig = make_chart(fig, 380)
        st.plotly_chart(fig, use_container_width=True, key="sent_overall_pie")

    with col2:
        st.markdown('<div class="section-header">Sentiment by Intent Category</div>', unsafe_allow_html=True)
        sentiment_by_intent = df.groupby(['intent_label', 'sentiment']).size().reset_index(name='count')
        fig = px.bar(sentiment_by_intent, x='intent_label', y='count',
                    color='sentiment', color_discrete_map=SENTIMENT_COLORS, barmode='stack',
                    labels={'intent_label': 'Intent', 'count': 'Number of Contacts', 'sentiment': 'Sentiment'})
        fig = make_chart(fig, 380)
        fig.update_layout(xaxis_tickangle=45, margin=dict(l=10, r=10, t=10, b=80))
        st.plotly_chart(fig, use_container_width=True, key="sent_by_intent_bar")

    insight_box(
        "Complaint contacts exhibit the highest negative sentiment concentration at 64.8%, "
        "followed by Account Access (28.5%) and Cancellation Requests (38.9%). "
        "Delivery Issue contacts are predominantly neutral (86.4%), reflecting transactional "
        "language typical of tracking enquiries rather than genuine dissatisfaction."
    )

    st.markdown("---")
    st.markdown('<div class="section-header">Sentiment by Intent — Detailed Breakdown</div>', unsafe_allow_html=True)
    pivot = df.groupby(['intent_label', 'sentiment']).size().unstack(fill_value=0)
    pivot['Total'] = pivot.sum(axis=1)
    if 'Negative' in pivot.columns:
        pivot['Negative %'] = (pivot['Negative'] / pivot['Total'] * 100).round(1)
    pivot = pivot.sort_values('Negative %', ascending=False)
    st.dataframe(pivot, use_container_width=True)

# ─── PAGE 4: CONTACT DRIVERS ─────────────────────────────────────────────────
elif page == "Contact Drivers & Root Cause Analysis":
    st.title("Contact Drivers & Root Cause Analysis")
    insight_box(
        "Contact drivers were identified through a two-stage process: BERTopic unsupervised "
        "topic modelling (reducing 167 raw clusters to 15 coherent themes using UMAP + HDBSCAN), "
        "followed by a rule-based root cause mapping that combines intent classification with "
        "keyword pattern matching to assign operational root causes to each contact."
    )
    st.markdown("---")

    root_cause_df = load_root_cause_data()

    if root_cause_df is not None:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            kpi_card("Root Causes Identified", "15")
        with col2:
            top_rc = root_cause_df.iloc[0]
            kpi_card("Largest Root Cause", f"{top_rc['percentage']}%",
                    str(root_cause_df.index[0])[:25])
        with col3:
            kpi_card("Topics Discovered", "167 → 15")
        with col4:
            kpi_card("Records Analysed", "5,000")

        st.markdown("---")

        rc_plot = root_cause_df.copy()
        rc_plot.columns = ['Root Cause', 'Count', 'Percentage']

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-header">Root Cause Frequency</div>', unsafe_allow_html=True)
            fig = px.bar(
                rc_plot.head(12),
                x='Percentage', y='Root Cause',
                orientation='h',
                color='Percentage',
                color_continuous_scale='Reds',
                text='Percentage',
                labels={'Percentage': '% of Contacts', 'Root Cause': ''}
            )
            fig.update_traces(texttemplate='%{text}%', textposition='outside')
            fig = make_chart(fig, 420)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="rc_freq_bar")

        with col2:
            st.markdown('<div class="section-header">Root Cause Distribution</div>', unsafe_allow_html=True)
            if len(rc_plot) > 0:
                fig = px.pie(
                    rc_plot.head(8),
                    values='Count',
                    names='Root Cause',
                    hole=0.35,
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig = make_chart(fig, 420)
                st.plotly_chart(fig, use_container_width=True, key="rc_dist_pie")
            else:
                st.warning("No root cause data available.")

        insight_box(
            "Account Access - General (20.2%) represents the largest single root cause, "
            "suggesting a systemic gap in self-service account management capability. "
            "Payment Processing Failure (7.9%) and Order Modification Requests (8.6%) "
            "collectively indicate operational friction in the post-purchase journey."
        )

    if has_root_cause:
        st.markdown("---")
        st.markdown('<div class="section-header">Root Cause Treemap by Intent</div>', unsafe_allow_html=True)
        rc_by_intent = df.groupby(['intent_label', 'root_cause']).size().reset_index(name='count')
        fig = px.treemap(
            rc_by_intent,
            path=['intent_label', 'root_cause'],
            values='count',
            color='count',
            color_continuous_scale='Blues'
        )
        fig = make_chart(fig, 520)
        st.plotly_chart(fig, use_container_width=True, key="rc_treemap")
        insight_box(
            "The treemap reveals that Account Access and General Enquiry dominate the contact "
            "landscape, with each exhibiting a single dominant root cause — indicating highly "
            "repeatable, automatable contact types. Complaint and Payment Issue contacts, "
            "by contrast, show more distributed root causes requiring nuanced human handling."
        )

# ─── PAGE 5: CHATBOT OPPORTUNITIES ───────────────────────────────────────────
elif page == "Chatbot & Self-Service Opportunities":
    st.title("Chatbot & Self-Service Opportunities")
    insight_box(
        "Contact deflection potential was estimated by mapping each intent to an automation "
        "confidence tier (High / Medium / Low) based on contact complexity, with corresponding "
        "deflection rates of 75%, 50%, and 20% respectively. These estimates are conservative "
        "and consistent with industry benchmarks for digital healthcare self-service deployments."
    )
    st.markdown("---")

    chatbot_df = load_chatbot_data()
    if chatbot_df is None:
        st.info("Run chatbot_opportunities.py to populate this page.")
        st.stop()

    if os.path.exists('outputs/chatbot_summary.json'):
        with open('outputs/chatbot_summary.json') as f:
            summary = json.load(f)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            kpi_card("Total Contacts", f"{summary['total_contacts']:,}")
        with col2:
            kpi_card("Deflectable Contacts", f"{summary['total_deflectable']:,}")
        with col3:
            kpi_card("Overall Deflection Rate", f"{summary['overall_deflection_pct']}%")
        with col4:
            annual = summary['total_deflectable'] * 12
            kpi_card("Projected Annual Deflection", f"~{annual:,}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Estimated Deflection by Intent</div>', unsafe_allow_html=True)
        fig = px.bar(
            chatbot_df, x='Intent', y='Est. Contacts Deflected',
            color='Confidence',
            color_discrete_map={'High': '#2ecc71', 'Medium': '#f39c12', 'Low': '#e74c3c'},
            text='Est. Contacts Deflected',
            labels={'Est. Contacts Deflected': 'Estimated Deflections', 'Intent': ''}
        )
        fig.update_traces(textposition='outside')
        fig = make_chart(fig, 400)
        fig.update_layout(xaxis_tickangle=45, margin=dict(l=10, r=10, t=30, b=80))
        st.plotly_chart(fig, use_container_width=True, key="chatbot_defl_bar")

    with col2:
        st.markdown('<div class="section-header">Automatable vs Human Required</div>', unsafe_allow_html=True)
        auto_yes = chatbot_df[chatbot_df['Automation Candidate'] == 'Yes']['Volume'].sum()
        auto_no = chatbot_df[chatbot_df['Automation Candidate'] == 'No']['Volume'].sum()
        fig = px.pie(
            values=[auto_yes, auto_no],
            names=['Automatable', 'Requires Human'],
            color_discrete_sequence=['#2ecc71', '#e74c3c'],
            hole=0.4
        )
        fig = make_chart(fig, 400)
        st.plotly_chart(fig, use_container_width=True, key="chatbot_auto_pie")

    insight_box(
        "Account Access represents the single largest automation opportunity with an estimated "
        "4,080 contacts deflectable at high confidence. Combined with Delivery Issue tracking "
        "automation, these two intents alone account for 5,433 deflectable contacts — "
        "representing 42% of the total automation opportunity."
    )

    st.markdown("---")
    st.markdown("### Recommended Chatbot Implementation Roadmap")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### Phase 1 — Quick Wins")
        st.markdown("*High confidence, high volume*")
        st.markdown("- **Password Reset / Account Access** — 4,080 deflections")
        st.markdown("- **Order Tracking** — 1,353 deflections")
        st.markdown("- **Estimated timeline**: 4–6 weeks")
    with col2:
        st.markdown("#### Phase 2 — Medium Term")
        st.markdown("*Medium confidence, high volume*")
        st.markdown("- **General FAQ Chatbot** — 2,786 deflections")
        st.markdown("- **Refund Status Checker** — 1,305 deflections")
        st.markdown("- **Estimated timeline**: 8–12 weeks")
    with col3:
        st.markdown("#### Phase 3 — Complex Cases")
        st.markdown("*Triage + human handoff*")
        st.markdown("- **Payment Issues** — triage only")
        st.markdown("- **Complaints** — sentiment routing")
        st.markdown("- **Estimated timeline**: 12–16 weeks")

    st.markdown("---")
    st.markdown('<div class="section-header">Full Opportunity Table</div>', unsafe_allow_html=True)
    st.dataframe(chatbot_df, use_container_width=True, hide_index=True)

# ─── PAGE 6: CUSTOM ANALYSIS ─────────────────────────────────────────────────
elif page == "Custom Analysis":
    st.title("Custom Analysis")
    insight_box(
        "Use the filters below to segment the contact population by any combination of intent, "
        "sentiment, root cause, and classifier confidence. All charts update dynamically. "
        "An AI-generated executive summary is produced automatically for each filter combination "
        "using a local large language model."
    )
    st.markdown("---")

    st.markdown("### Filter Panel")
    st.markdown("""
    <div class="insight-box">
    <strong>Filter Guide</strong><br><br>
    <strong>Intent Category</strong> — The classified purpose of the customer contact:<br>
    &nbsp;&nbsp;• <em>Account Access</em> — login, password reset, registration issues<br>
    &nbsp;&nbsp;• <em>Delivery Issue</em> — order tracking, late or missing deliveries<br>
    &nbsp;&nbsp;• <em>General Enquiry</em> — information requests, general questions<br>
    &nbsp;&nbsp;• <em>Refund Query</em> — refund status, eligibility, billing disputes<br>
    &nbsp;&nbsp;• <em>Payment Issue</em> — failed payments, card problems<br>
    &nbsp;&nbsp;• <em>Order Amendment</em> — address changes, order modifications<br>
    &nbsp;&nbsp;• <em>Cancellation Request</em> — subscription or order cancellations<br>
    &nbsp;&nbsp;• <em>Complaint</em> — service dissatisfaction, formal complaints<br>
    &nbsp;&nbsp;• <em>New Order</em> — placing new orders<br>
    &nbsp;&nbsp;• <em>Account Query</em> — invoice, billing account questions<br><br>
    <strong>Sentiment</strong> — Model-assigned emotional tone: Positive, Neutral, or Negative.<br><br>
    <strong>Root Cause</strong> — The operational driver behind the contact, mapped from intent and keywords.<br><br>
    <strong>Classifier Confidence</strong> — Minimum threshold for intent classification certainty (0.0–1.0).
    Higher values return only high-confidence classifications.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        selected_intents = st.multiselect(
            "Intent Category",
            options=df['intent_label'].unique().tolist(),
            default=df['intent_label'].unique().tolist(),
            help="Select one or more intent categories"
        )

    with col2:
        if has_sentiment:
            selected_sentiments = st.multiselect(
                "Sentiment",
                options=df['sentiment'].unique().tolist(),
                default=df['sentiment'].unique().tolist(),
                help="Filter by sentiment label"
            )
        else:
            selected_sentiments = []

    with col3:
        if has_root_cause:
            all_rc = sorted(df['root_cause'].unique().tolist())
            selected_rc = st.multiselect(
                "Root Cause",
                options=all_rc,
                default=all_rc,
                help="Filter by root cause"
            )
        else:
            selected_rc = []

    with col4:
        if has_confidence:
            min_conf = st.slider(
                "Min. Classifier Confidence",
                min_value=0.0, max_value=1.0,
                value=0.0, step=0.05,
                help="Filter contacts by minimum intent classification confidence"
            )
        else:
            min_conf = 0.0

    # Apply Filters
    filtered = df.copy()
    if selected_intents:
        filtered = filtered[filtered['intent_label'].isin(selected_intents)]
    if has_sentiment and selected_sentiments:
        filtered = filtered[filtered['sentiment'].isin(selected_sentiments)]
    if has_root_cause and selected_rc:
        filtered = filtered[filtered['root_cause'].isin(selected_rc)]
    if has_confidence and min_conf > 0:
        filtered = filtered[filtered['intent_confidence'] >= min_conf]

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    pct_of_total = round(len(filtered) / len(df) * 100, 1)

    with col1:
        kpi_card("Contacts in Selection", f"{len(filtered):,}", f"{pct_of_total}% of total")
    with col2:
        if len(filtered) > 0:
            top_i = filtered['intent_label'].value_counts().index[0]
            top_i_pct = round(filtered['intent_label'].value_counts().iloc[0] / len(filtered) * 100, 1)
            kpi_card("Dominant Intent", top_i, f"{top_i_pct}% of selection")
        else:
            kpi_card("Dominant Intent", "N/A")
    with col3:
        if has_sentiment and len(filtered) > 0:
            neg = round((filtered['sentiment'] == 'Negative').sum() / len(filtered) * 100, 1)
            kpi_card("Negative Sentiment", f"{neg}%")
        else:
            kpi_card("Negative Sentiment", "N/A")
    with col4:
        if has_root_cause and len(filtered) > 0:
            top_rc_val = filtered['root_cause'].value_counts().index[0]
            top_rc_pct = round(filtered['root_cause'].value_counts().iloc[0] / len(filtered) * 100, 1)
            kpi_card("Top Root Cause", f"{top_rc_pct}%", top_rc_val[:30])
        else:
            kpi_card("Top Root Cause", "N/A")

    if len(filtered) == 0:
        st.warning("No contacts match the current filter combination. Please adjust your filters.")
        st.stop()

    # AI Summary
    st.markdown("---")
    st.markdown("### AI-Generated Insight Summary")

    if ollama_available:
        intent_breakdown = filtered['intent_label'].value_counts().head(3).to_dict()
        sentiment_breakdown = filtered['sentiment'].value_counts().to_dict() if has_sentiment else {}
        top_rc = filtered['root_cause'].value_counts().index[0] if has_root_cause and len(filtered) > 0 else "Unknown"
        top_rc_pct = round(filtered['root_cause'].value_counts().iloc[0] / len(filtered) * 100, 1) if has_root_cause and len(filtered) > 0 else 0
        neg_pct = round((filtered['sentiment'] == 'Negative').sum() / len(filtered) * 100, 1) if has_sentiment and len(filtered) > 0 else 0
        auto_intents = ['Account Access', 'Delivery Issue', 'General Enquiry', 'Refund Query', 'Order Amendment']
        auto_count = filtered[filtered['intent_label'].isin(auto_intents)].shape[0]
        auto_pct = round(auto_count / len(filtered) * 100, 1) if len(filtered) > 0 else 0

        stats = {
            'total': len(filtered),
            'intents': intent_breakdown,
            'sentiment': sentiment_breakdown,
            'top_root_cause': top_rc,
            'top_root_cause_pct': top_rc_pct,
            'neg_pct': neg_pct,
            'automation_pct': auto_pct
        }

        with st.spinner("Generating AI insight summary..."):
            summary_text = generate_llm_summary(stats)

        if summary_text:
            st.markdown(f'<div class="llm-summary"><strong>AI Analyst Summary</strong><br><br>{summary_text}</div>',
                       unsafe_allow_html=True)
        else:
            st.markdown('<div class="warning-box">LLM summary unavailable. Check Ollama is running with: ollama serve</div>',
                       unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="warning-box">
        Ollama is not running. Start it by opening a terminal and running: <code>ollama serve</code><br>
        Then refresh this page to enable AI-generated summaries.
        </div>
        """, unsafe_allow_html=True)

    # Filtered Charts
    st.markdown("---")
    st.markdown("### Filtered Visualisations")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Intent Distribution — Filtered</div>', unsafe_allow_html=True)
        fi_counts = filtered['intent_label'].value_counts().reset_index()
        fi_counts.columns = ['Intent', 'Count']
        fig = px.bar(fi_counts, x='Count', y='Intent', orientation='h',
                    color='Count', color_continuous_scale='Blues', text='Count')
        fig.update_traces(textposition='outside')
        fig = make_chart(fig, 380)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="custom_intent_bar")

    with col2:
        if has_sentiment:
            st.markdown('<div class="section-header">Sentiment Distribution — Filtered</div>', unsafe_allow_html=True)
            fs_counts = filtered['sentiment'].value_counts().reset_index()
            fs_counts.columns = ['Sentiment', 'Count']
            fig = px.pie(fs_counts, values='Count', names='Sentiment',
                        color='Sentiment', color_discrete_map=SENTIMENT_COLORS, hole=0.4)
            fig = make_chart(fig, 380)
            st.plotly_chart(fig, use_container_width=True, key="custom_sent_pie")

    if has_root_cause:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Root Cause Breakdown — Filtered</div>', unsafe_allow_html=True)
            frc_counts = filtered['root_cause'].value_counts().reset_index()
            frc_counts.columns = ['Root Cause', 'Count']
            fig = px.bar(frc_counts.head(10), x='Count', y='Root Cause',
                        orientation='h', color='Count',
                        color_continuous_scale='Reds', text='Count')
            fig.update_traces(textposition='outside')
            fig = make_chart(fig, 380)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="custom_rc_bar")

        with col2:
            st.markdown('<div class="section-header">Sentiment x Intent Heatmap — Filtered</div>', unsafe_allow_html=True)
            if has_sentiment and len(filtered) > 0:
                heat_data = filtered.groupby(['intent_label', 'sentiment']).size().reset_index(name='count')
                heat_pivot = heat_data.pivot(index='intent_label', columns='sentiment', values='count').fillna(0)
                fig = px.imshow(heat_pivot, color_continuous_scale='Blues', aspect='auto',
                               labels=dict(x='Sentiment', y='Intent', color='Count'))
                fig = make_chart(fig, 380)
                st.plotly_chart(fig, use_container_width=True, key="custom_heatmap")

    st.markdown("---")
    st.markdown('<div class="section-header">Filtered Contact Sample (50 rows)</div>', unsafe_allow_html=True)
    display_cols = ['text', 'intent_label', 'sentiment', 'root_cause', 'intent_confidence']
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[display_cols].head(50), use_container_width=True, hide_index=True)

# ─── PAGE 7: SEMANTIC SEARCH ─────────────────────────────────────────────────
elif page == "Semantic Search":
    st.title("Semantic Search")
    insight_box(
        "Semantic search is powered by sentence-transformers/all-MiniLM-L6-v2, "
        "which encodes customer contact text into 384-dimensional dense vector representations. "
        "Similarity is computed via cosine distance against a pre-built index of 3,000 contacts. "
        "This approach enables retrieval of semantically related contacts regardless of exact "
        "keyword overlap — directly supporting chatbot training data curation and similar case "
        "identification workflows."
    )
    st.markdown("---")

    embeddings, index_df = load_embeddings()
    if embeddings is None:
        st.info("Run embeddings.py to enable semantic search.")
        st.stop()

    search_model = load_search_model()

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Enter a customer query to find similar historical contacts:",
            placeholder="e.g. my prescription hasn't arrived, can't reset my password, charged twice for my order"
        )
    with col2:
        top_k = st.slider("Results to return", 3, 10, 5)

    if query:
        with st.spinner("Searching contact index..."):
            query_embedding = search_model.encode([query])
            similarities = cosine_similarity(query_embedding, embeddings)[0]
            top_indices = similarities.argsort()[::-1][:top_k]

        st.markdown(f"### Top {top_k} Semantically Similar Contacts")

        scores = [float(similarities[i]) for i in top_indices]
        avg_score = round(sum(scores) / len(scores), 3)

        col1, col2, col3 = st.columns(3)
        with col1:
            kpi_card("Results Found", str(top_k))
        with col2:
            kpi_card("Top Similarity Score", f"{scores[0]:.3f}")
        with col3:
            kpi_card("Average Similarity", f"{avg_score:.3f}")

        st.markdown("---")

        for rank, idx in enumerate(top_indices, 1):
            row = index_df.iloc[idx]
            score = similarities[idx]
            sentiment_label = row.get('sentiment', '')
            sentiment_icon = {'Positive': '[POS]', 'Neutral': '[NEU]', 'Negative': '[NEG]'}.get(sentiment_label, '')

            with st.expander(
                f"#{rank} — {row['intent_label']} — Similarity: {score:.3f} {sentiment_icon}",
                expanded=(rank == 1)
            ):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original Contact:**")
                    st.markdown(f"> {row['text']}")
                with col2:
                    st.markdown(f"**Intent:** `{row['intent_label']}`")
                    if 'sentiment' in row:
                        st.markdown(f"**Sentiment:** `{row['sentiment']}`")
                    if 'root_cause' in row:
                        st.markdown(f"**Root Cause:** `{row['root_cause']}`")
                    st.markdown(f"**Similarity Score:** `{score:.4f}`")

        insight_box(
            f"Query '{query}' matched most strongly with "
            f"{index_df.iloc[top_indices[0]]['intent_label']} contacts "
            f"(top score: {scores[0]:.3f}). "
            f"High similarity scores (>0.8) indicate strong semantic alignment suitable "
            f"for chatbot training data curation."
        )
