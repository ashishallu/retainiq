"""
RetainIQ · Executive Analytics (Phase 9)

Business dashboards:
  - Revenue at Risk
  - Customer Equity
  - Retention ROI
  - CLV by Segment
  - Cohort Retention Analysis
  - Monthly Retention Curves
  - Revenue Forecasting
  - Country Performance
  - Segment Profitability
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# REVENUE AT RISK
# ──────────────────────────────────────────────────────────────────────────────

def compute_revenue_at_risk(cust_df: pd.DataFrame) -> dict:
    """
    Revenue at risk = sum(predicted_clv_12m * pred_churn_prob)
    Segmented by tier and country.
    """
    df = cust_df.copy()
    df['revenue_at_risk'] = df['predicted_clv_12m'] * df['pred_churn_prob']

    total_clv  = df['predicted_clv_12m'].sum()
    total_risk = df['revenue_at_risk'].sum()

    by_tier = df.groupby('loyalty_tier', observed=True).agg(
        customers       = ('Customer ID',       'count'),
        clv_at_risk     = ('revenue_at_risk',   'sum'),
        total_clv       = ('predicted_clv_12m', 'sum'),
        avg_churn_prob  = ('pred_churn_prob',   'mean'),
    ).reset_index()
    by_tier['risk_share'] = by_tier['clv_at_risk'] / total_risk

    by_country = df.groupby('country').agg(
        customers       = ('Customer ID',       'count'),
        clv_at_risk     = ('revenue_at_risk',   'sum'),
        total_clv       = ('predicted_clv_12m', 'sum'),
        avg_churn_prob  = ('pred_churn_prob',   'mean'),
    ).reset_index().sort_values('clv_at_risk', ascending=False).head(10)

    return {
        'total_clv':      total_clv,
        'total_at_risk':  total_risk,
        'risk_rate':      total_risk / total_clv if total_clv > 0 else 0,
        'by_tier':        by_tier,
        'by_country':     by_country,
        'high_risk_customers': df[df['pred_churn_prob'] > 0.6][
            ['Customer ID','loyalty_tier','predicted_clv_12m','revenue_at_risk','pred_churn_prob']
        ].nlargest(20, 'revenue_at_risk'),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CUSTOMER EQUITY
# ──────────────────────────────────────────────────────────────────────────────

def compute_customer_equity(cust_df: pd.DataFrame) -> dict:
    """
    Customer Equity = sum of all customers' predicted CLV.
    Measures total forward-looking business value.
    """
    total_equity = cust_df['predicted_clv_12m'].sum()
    equity_by_tier = cust_df.groupby('loyalty_tier', observed=True)['predicted_clv_12m'].sum()
    equity_by_segment = cust_df.groupby('persona')['predicted_clv_12m'].sum().sort_values(ascending=False)

    # Pareto: what % of customers generate 80% of equity?
    sorted_clv = cust_df['predicted_clv_12m'].sort_values(ascending=False)
    cumsum      = sorted_clv.cumsum() / total_clv if (total_clv := total_equity) > 0 else sorted_clv.cumsum()
    pareto_80   = (cumsum <= 0.80).sum() / len(cust_df) if len(cust_df) > 0 else 0

    return {
        'total_equity':     total_equity,
        'equity_by_tier':   equity_by_tier,
        'equity_by_segment':equity_by_segment,
        'pareto_80_pct':    pareto_80,  # fraction of customers generating 80% of value
        'avg_equity_per_customer': total_equity / max(len(cust_df), 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# COHORT RETENTION ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def compute_cohort_retention(df_tx: pd.DataFrame, n_cohorts: int = 12) -> pd.DataFrame:
    """
    Classic cohort retention analysis.
    Cohort = month of first purchase.
    Returns matrix: cohort × months_since_acquisition → retention_rate.
    """
    df = df_tx.copy()
    df['YM'] = df['InvoiceDate'].dt.to_period('M')

    # Cohort month: first purchase month per customer
    cohort_map = df.groupby('Customer ID')['YM'].min().reset_index()
    cohort_map.columns = ['Customer ID', 'cohort_month']

    df = df.merge(cohort_map, on='Customer ID')
    df['period_number'] = (df['YM'] - df['cohort_month']).apply(lambda x: x.n)

    # Active customers per cohort-period
    cohort_data = (
        df.groupby(['cohort_month', 'period_number'])['Customer ID']
        .nunique()
        .reset_index()
    )
    cohort_data.columns = ['cohort_month', 'period_number', 'n_customers']

    # Cohort sizes (period 0)
    cohort_sizes = cohort_data[cohort_data['period_number'] == 0][['cohort_month', 'n_customers']]
    cohort_sizes.columns = ['cohort_month', 'cohort_size']

    cohort_data = cohort_data.merge(cohort_sizes, on='cohort_month')
    cohort_data['retention_rate'] = cohort_data['n_customers'] / cohort_data['cohort_size']

    # Pivot to matrix
    pivot = cohort_data.pivot_table(
        index='cohort_month', columns='period_number', values='retention_rate'
    )
    # Limit to recent cohorts and reasonable max period
    pivot = pivot.iloc[-n_cohorts:, :13]
    pivot.index = pivot.index.astype(str)

    return pivot


# ──────────────────────────────────────────────────────────────────────────────
# MONTHLY RETENTION CURVE
# ──────────────────────────────────────────────────────────────────────────────

def compute_retention_curve(df_tx: pd.DataFrame) -> pd.DataFrame:
    """
    Compute average monthly retention rate over time.
    """
    cohort_matrix = compute_cohort_retention(df_tx)
    avg_retention = cohort_matrix.mean(axis=0).dropna()
    result = avg_retention.reset_index()
    result.columns = ['months_since_acquisition', 'avg_retention_rate']
    return result


# ──────────────────────────────────────────────────────────────────────────────
# REVENUE FORECASTING (Naive + Trend-adjusted)
# ──────────────────────────────────────────────────────────────────────────────

def forecast_revenue(df_tx: pd.DataFrame, n_months: int = 6) -> pd.DataFrame:
    """
    Simple revenue forecast using linear regression on monthly revenue.
    In production: replace with Prophet or ARIMA.
    """
    df = df_tx.copy()
    df['YM'] = df['InvoiceDate'].dt.to_period('M').dt.to_timestamp()
    monthly = df.groupby('YM')['Revenue'].sum().reset_index()
    monthly.columns = ['month', 'revenue']
    monthly = monthly.sort_values('month').reset_index(drop=True)

    if len(monthly) < 3:
        return pd.DataFrame()

    # Fit linear trend
    x = np.arange(len(monthly), dtype=float)
    y = monthly['revenue'].values.astype(float)
    x_c = x - x.mean()
    slope = (x_c * y).sum() / (x_c ** 2).sum()
    intercept = y.mean() - slope * x.mean()

    # Forecast
    last_month = monthly['month'].max()
    future_months = [last_month + pd.DateOffset(months=i+1) for i in range(n_months)]
    future_x      = np.arange(len(monthly), len(monthly) + n_months, dtype=float)
    future_rev    = slope * future_x + intercept

    # Uncertainty band (±1.5 std of residuals)
    residuals = y - (slope * x + intercept)
    std_err   = residuals.std() * 1.5

    forecast_df = pd.DataFrame({
        'month':    future_months,
        'revenue':  future_rev.clip(min=0),
        'lower':    (future_rev - std_err).clip(min=0),
        'upper':    future_rev + std_err,
        'type':     'Forecast',
    })

    historical_df = monthly.copy()
    historical_df['lower']  = historical_df['revenue']
    historical_df['upper']  = historical_df['revenue']
    historical_df['type']   = 'Actual'

    return pd.concat([historical_df, forecast_df], ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# RETENTION ROI CALCULATOR
# ──────────────────────────────────────────────────────────────────────────────

def compute_retention_roi(
    n_targeted: int,
    uplift_rate: float,
    avg_clv: float,
    campaign_cost_per_customer: float,
    discount_pct: float,
    avg_order_value: float,
) -> dict:
    """
    Compute intervention ROI with full breakdown.

    Returns:
        revenue_saved:   Expected revenue retained
        campaign_cost:   Total campaign spend
        discount_cost:   Revenue given up in discounts
        net_benefit:     Revenue saved - costs
        roi_pct:         Net benefit as % of campaign spend
        payback_months:  Months to recover campaign cost
    """
    customers_saved  = int(n_targeted * uplift_rate)
    revenue_saved    = customers_saved * avg_clv * 0.35  # assume 35% of CLV is marginal value

    total_campaign   = n_targeted * campaign_cost_per_customer
    discount_cost    = customers_saved * avg_order_value * discount_pct
    total_cost       = total_campaign + discount_cost
    net_benefit      = revenue_saved - total_cost
    roi              = (net_benefit / total_cost * 100) if total_cost > 0 else 0

    avg_monthly_rev  = revenue_saved / 12 if revenue_saved > 0 else 1
    payback_months   = total_cost / avg_monthly_rev

    return {
        'customers_targeted':     n_targeted,
        'customers_saved':        customers_saved,
        'revenue_saved':          revenue_saved,
        'campaign_cost':          total_campaign,
        'discount_cost':          discount_cost,
        'total_cost':             total_cost,
        'net_benefit':            net_benefit,
        'roi_pct':                roi,
        'payback_months':         payback_months,
    }


# ──────────────────────────────────────────────────────────────────────────────
# SEGMENT PROFITABILITY
# ──────────────────────────────────────────────────────────────────────────────

def compute_segment_profitability(cust_df: pd.DataFrame,
                                   gross_margin: float = 0.45) -> pd.DataFrame:
    """
    Estimate profitability per segment using gross margin assumption.
    """
    seg = cust_df.groupby('persona').agg(
        n_customers    = ('Customer ID',       'count'),
        total_revenue  = ('monetary',          'sum'),
        avg_clv        = ('predicted_clv_12m', 'mean'),
        total_future   = ('predicted_clv_12m', 'sum'),
        churn_rate     = ('churn',             'mean'),
        avg_frequency  = ('frequency',         'mean'),
        avg_aov        = ('aov',               'mean'),
    ).reset_index()

    seg['gross_profit']          = seg['total_revenue'] * gross_margin
    seg['profit_per_customer']   = seg['gross_profit'] / seg['n_customers'].clip(1)
    seg['future_profit']         = seg['total_future'] * gross_margin
    seg['revenue_per_customer']  = seg['total_revenue'] / seg['n_customers'].clip(1)

    return seg.sort_values('gross_profit', ascending=False)
