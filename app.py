from pathlib import Path
import pickle
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title='Loan Approval & Lender Routing', page_icon='📊', layout='wide')
BASE = Path(__file__).resolve().parent
PAYOUTS = {'A': 250, 'B': 350, 'C': 150}

@st.cache_resource
def load_artifacts():
    with (BASE / 'my_model.pkl').open('rb') as f:
        model = pickle.load(f)
    with (BASE / 'preprocessing.pkl').open('rb') as f:
        prep = pickle.load(f)
    return model, prep

def encode(frame, prep):
    """Reproduce the notebook's fitted preprocessing for new applications."""
    x = frame.loc[:, prep['raw_columns']].copy()
    medians = pd.Series(prep['medians'])
    x[medians.index] = x[medians.index].fillna(medians)
    x['Employment_Sector'] = x['Employment_Sector'].fillna('Unknown')
    for col, levels in prep['categorical_levels'].items():
        x[col] = pd.Categorical(x[col], categories=levels)
    x = pd.get_dummies(x, drop_first=True, dtype=int)
    x = x.reindex(columns=prep['feature_columns'], fill_value=0)
    if prep['scaler'] is not None:
        cols = prep['numeric_cols']
        x[cols] = prep['scaler'].transform(x[cols])
    return x

try:
    model, prep = load_artifacts()
except Exception as exc:
    st.error(f'Could not load the saved model and preprocessing files: {exc}')
    st.stop()

st.title('Loan Approval & Lender Routing')
st.caption('BUS 458 • Final Case Study | Educational model demonstration')
st.write('Enter an applicant profile to estimate the probability of loan approval and the expected platform payout for each lending partner.')
levels = prep['categorical_levels']
med = prep['medians']

def label(value):
    return str(value).replace('_', ' ').title().replace('Conslidation', 'Consolidation')

with st.form('application'):
    st.subheader('Applicant information')
    a, b = st.columns(2)
    with a:
        reason = st.selectbox('Loan purpose', levels['Reason'], format_func=label)
        amount = st.number_input('Requested loan amount ($)', min_value=0.0, value=10000.0, step=500.0)
        fico_missing = st.checkbox('FICO score unavailable')
        fico = st.number_input('FICO score', min_value=300, max_value=850, value=int(med['FICO_score']), step=1)
        bankrupt = st.selectbox('Ever bankrupt or foreclosed?', [0, 1], format_func=lambda v: 'Yes' if v else 'No')
    with b:
        status = st.selectbox('Employment status', levels['Employment_Status'], format_func=label)
        sector = st.selectbox('Employment sector', levels['Employment_Sector'], format_func=label)
        income_missing = st.checkbox('Monthly gross income unavailable')
        income = st.number_input('Monthly gross income ($)', min_value=0.0, value=float(med['Monthly_Gross_Income']), step=100.0)
        housing = st.number_input('Monthly housing payment ($)', min_value=0.0, value=1000.0, step=50.0)
    submitted = st.form_submit_button('Compare lenders', type='primary')

if submitted:
    applicant = {
        'Reason': reason,
        'Requested_Loan_Amount': amount,
        'FICO_score': np.nan if fico_missing else fico,
        'Employment_Status': status,
        'Employment_Sector': sector,
        'Monthly_Gross_Income': np.nan if income_missing else income,
        'Monthly_Housing_Payment': housing,
        'Ever_Bankrupt_or_Foreclose': bankrupt,
    }
    profiles = pd.DataFrame([{**applicant, 'Lender': lender} for lender in PAYOUTS])
    probabilities = model.predict_proba(encode(profiles, prep))[:, list(model.classes_).index(1)]
    threshold = float(prep['threshold'])
    results = pd.DataFrame({'Lender': list(PAYOUTS), 'Approval probability': probabilities,
                            'Payout if approved': list(PAYOUTS.values())})
    results['Expected payout'] = results['Approval probability'] * results['Payout if approved']
    results['Predicted outcome'] = np.where(probabilities >= threshold, 'Approved', 'Denied')
    results = results.sort_values('Expected payout', ascending=False, kind='stable').reset_index(drop=True)
    best = results.iloc[0]
    st.subheader('Lender comparison')
    c1, c2, c3 = st.columns(3)
    c1.metric('Recommended lender', best['Lender'])
    c2.metric('Estimated approval probability', f"{best['Approval probability']:.1%}")
    c3.metric('Expected platform payout', f"${best['Expected payout']:,.2f}")
    formatted = results.copy()
    formatted['Approval probability'] = formatted['Approval probability'].map('{:.1%}'.format)
    for col in ['Payout if approved', 'Expected payout']:
        formatted[col] = formatted[col].map('${:,.2f}'.format)
    st.dataframe(formatted, hide_index=True, use_container_width=True)
    st.bar_chart(results.set_index('Lender')['Expected payout'])
    st.caption(f'Classification cutoff: {threshold:.2f}. Expected payout = estimated approval probability × lender payout. The recommendation maximizes expected payout independently of the classification cutoff.')
    st.info('These are model estimates for a classroom exercise, not actual credit decisions or guaranteed revenue. Extreme profiles may be outside the training distribution.')
