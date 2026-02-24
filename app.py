# app.py
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st


REQUIRED_LOGICAL_FIELDS: List[str] = [
    "idx",
    "label",
    "customerid",
    "transactionid",
    "transactiondate",
    "productcategory",
    "purchaseamount",
    "customeragegroup",
    "customergender",
    "customerregion",
    "customersatisfaction",
    "retailchannel",
]


def normalize_colname(name: str) -> str:
    s = str(name).strip().lower().replace(" ", "_")
    s = re.sub(r"__+", "_", s)
    return s


def canonical_token(name: str) -> str:
    # Remove non-alphanumerics to improve matching across minor formatting differences
    return re.sub(r"[^a-z0-9]+", "", normalize_colname(name))


def resolve_required_fields(df_columns: List[str]) -> Tuple[Dict[str, str], List[str]]:
    """
    Returns:
      mapping: logical_field -> actual_column_name
      missing: list of missing logical fields
    """
    normalized_to_actual: Dict[str, str] = {}
    token_to_actual: Dict[str, str] = {}

    for c in df_columns:
        n = normalize_colname(c)
        normalized_to_actual[n] = c
        token_to_actual[canonical_token(c)] = c

    mapping: Dict[str, str] = {}
    missing: List[str] = []

    for logical in REQUIRED_LOGICAL_FIELDS:
        # 1) exact normalized match
        if logical in normalized_to_actual:
            mapping[logical] = normalized_to_actual[logical]
            continue

        # 2) token match (e.g., customer_id -> customerid)
        token = canonical_token(logical)
        if token in token_to_actual:
            mapping[logical] = token_to_actual[token]
            continue

        # 3) a small set of common, explainable variants (still dynamic; no hardcoded categories)
        variants = [
            logical.replace("_", ""),
            logical.replace("date", "_date"),
            logical.replace("date", "date"),
        ]
        found = None
        for v in variants:
            vt = canonical_token(v)
            if vt in token_to_actual:
                found = token_to_actual[vt]
                break

        if found is not None:
            mapping[logical] = found
        else:
            missing.append(logical)

    return mapping, missing


@st.cache_data(show_spinner=False)
def load_data() -> Optional[pd.DataFrame]:
    try:
        return pd.read_excel("NR_dataset.xlsx")
    except FileNotFoundError:
        st.error("Dataset file not found in repository.")
        return None
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return None


def apply_filters(
    df: pd.DataFrame,
    cols: Dict[str, str],
    date_range: Tuple[pd.Timestamp, pd.Timestamp],
    selections: Dict[str, List[str]],
) -> pd.DataFrame:
    f = df.copy()

    # Date
    dcol = cols["transactiondate"]
    start_date, end_date = date_range
    f = f[(f[dcol] >= start_date) & (f[dcol] <= end_date)]

    # Categoricals
    for logical, chosen in selections.items():
        if not chosen or "All" in chosen:
            continue
        acol = cols[logical]
        f = f[f[acol].isin(chosen)]

    return f


def safe_mode(series: pd.Series) -> Optional[str]:
    s = series.dropna()
    if s.empty:
        return None
    m = s.mode()
    if m.empty:
        return None
    return str(m.iloc[0])


def fmt_currency(x: float) -> str:
    try:
        return f"${x:,.2f}"
    except Exception:
        return str(x)


def main() -> None:
    st.set_page_config(layout="wide", page_title="NovaRetail Customer Intelligence Dashboard")

    st.title("NovaRetail Customer Intelligence Dashboard")
    st.subheader("Revenue, Risk Signals, and Growth Opportunities by Segment, Channel, Category, and Region")

    raw = load_data()
    if raw is None:
        st.stop()

    # Normalize columns for internal handling but preserve actual names via mapping
    df = raw.copy()
    df.columns = [normalize_colname(c) for c in df.columns]

    # Rebuild "actual" list aligned to normalized columns for dynamic field resolution
    # (We keep a bridge so resolution can work even if original had unusual formatting.)
    normalized_columns = list(df.columns)
    mapping, missing = resolve_required_fields(normalized_columns)

    if missing:
        st.error(
            "Missing required logical fields: "
            + ", ".join(missing)
            + ". Please verify the dataset column names."
        )
        st.write(df.columns)
        st.stop()

    # All required columns are present; build a logical->normalized mapping
    cols = {k: normalize_colname(mapping[k]) for k in mapping}

    # Type conversions
    df[cols["purchaseamount"]] = pd.to_numeric(df[cols["purchaseamount"]], errors="coerce")
    df[cols["customersatisfaction"]] = pd.to_numeric(df[cols["customersatisfaction"]], errors="coerce")
    df[cols["transactiondate"]] = pd.to_datetime(df[cols["transactiondate"]], errors="coerce")

    # Cleaning rules
    before_rows = len(df)
    df = df[df[cols["transactiondate"]].notna()]
    df = df[df[cols["purchaseamount"]].notna() & (df[cols["purchaseamount"]] > 0)]
    after_rows = len(df)

    st.caption(
        "Data cleaning applied: rows with missing transaction dates were removed; rows with missing or non-positive purchase amounts were removed."
        + (f" Rows before: {before_rows:,} | after: {after_rows:,}." if before_rows != after_rows else "")
    )

    # Ensure KPI critical columns exist (they should, but guard anyway)
    kpi_needed = [
        "purchaseamount",
        "transactionid",
        "customerid",
        "customersatisfaction",
        "label",
    ]
    missing_kpi = [k for k in kpi_needed if k not in cols or cols[k] not in df.columns]
    if missing_kpi:
        st.error("Cannot compute KPIs due to missing columns: " + ", ".join(missing_kpi))
        st.stop()

    # Sidebar filters
    st.sidebar.subheader("Filters")

    dcol = cols["transactiondate"]
    min_date = df[dcol].min()
    max_date = df[dcol].max()

    if pd.isna(min_date) or pd.isna(max_date):
        st.error("Transaction date column could not be parsed into valid dates.")
        st.stop()

    date_start, date_end = st.sidebar.date_input(
        "Transaction date range",
        value=(min_date.date(), max_date.date()),
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    if isinstance(date_start, list) or isinstance(date_end, list):
        # Defensive: Streamlit sometimes returns list in older patterns
        st.error("Invalid date range input.")
        st.stop()

    date_range = (pd.Timestamp(date_start), pd.Timestamp(date_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))

    def make_multiselect(logical: str, label: str) -> List[str]:
        col = cols[logical]
        options = sorted([x for x in df[col].dropna().unique().tolist()], key=lambda x: str(x))
        options = ["All"] + options
        return st.sidebar.multiselect(label, options=options, default=["All"])

    selections = {
        "label": make_multiselect("label", "Segment (label)"),
        "customerregion": make_multiselect("customerregion", "Region"),
        "productcategory": make_multiselect("productcategory", "Product category"),
        "retailchannel": make_multiselect("retailchannel", "Retail channel"),
        "customergender": make_multiselect("customergender", "Gender"),
        "customeragegroup": make_multiselect("customeragegroup", "Age group"),
    }

    filtered = apply_filters(df, cols, date_range, selections)

    if filtered.empty:
        st.warning("No data matches the current filters.")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.stop()

    # KPI row
    total_revenue = float(filtered[cols["purchaseamount"]].sum())
    total_tx = int(filtered[cols["transactionid"]].nunique())
    unique_customers = int(filtered[cols["customerid"]].nunique())
    avg_sat = float(filtered[cols["customersatisfaction"]].mean()) if filtered[cols["customersatisfaction"]].notna().any() else float("nan")

    growth_revenue = float(filtered.loc[filtered[cols["label"]] == "Growth", cols["purchaseamount"]].sum())
    growth_share = (growth_revenue / total_revenue) if total_revenue > 0 else 0.0
    decline_revenue = float(filtered.loc[filtered[cols["label"]] == "Decline", cols["purchaseamount"]].sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Revenue", fmt_currency(total_revenue))
    k2.metric("Total Transactions", f"{total_tx:,}")
    k3.metric("Unique Customers", f"{unique_customers:,}")
    k4.metric("Avg Satisfaction", f"{avg_sat:.2f}" if avg_sat == avg_sat else "N/A")
    k5.metric("Growth Segment Revenue Share", f"{growth_share:.1%}")
    k6.metric("Decline Segment Revenue", fmt_currency(decline_revenue))

    st.write("")

    # Core Visualizations
    c_left, c_right = st.columns(2)

    # A. Revenue by Segment
    with c_left:
        seg_rev = (
            filtered.groupby(cols["label"], dropna=False)[cols["purchaseamount"]]
            .sum()
            .reset_index()
            .sort_values(cols["purchaseamount"], ascending=False)
        )
        fig = px.bar(
            seg_rev,
            x=cols["label"],
            y=cols["purchaseamount"],
            title="Revenue by Segment",
        )
        fig.update_layout(xaxis_title="Segment", yaxis_title="Revenue", height=420)
        st.plotly_chart(fig, use_container_width=True)

    # B. Revenue Trend Over Time
    with c_right:
        color_choice = st.selectbox(
            "Revenue trend colored by",
            options=["label", "retailchannel"],
            index=0,
        )
        temp = filtered.copy()
        temp["month"] = temp[cols["transactiondate"]].dt.to_period("M").dt.to_timestamp()
        trend = (
            temp.groupby(["month", cols[color_choice]], dropna=False)[cols["purchaseamount"]]
            .sum()
            .reset_index()
            .sort_values("month")
        )
        fig = px.line(
            trend,
            x="month",
            y=cols["purchaseamount"],
            color=cols[color_choice],
            title="Revenue Trend Over Time (Monthly)",
        )
        fig.update_layout(xaxis_title="Month", yaxis_title="Revenue", height=420)
        st.plotly_chart(fig, use_container_width=True)

    c2_left, c2_right = st.columns(2)

    # C. Channel and Category Mix
    with c2_left:
        mix = (
            filtered.groupby([cols["productcategory"], cols["retailchannel"]], dropna=False)[cols["purchaseamount"]]
            .sum()
            .reset_index()
        )
        cat_order = (
            mix.groupby(cols["productcategory"], dropna=False)[cols["purchaseamount"]]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        fig = px.bar(
            mix,
            x=cols["productcategory"],
            y=cols["purchaseamount"],
            color=cols["retailchannel"],
            barmode="stack",
            category_orders={cols["productcategory"]: cat_order},
            title="Revenue by Product Category and Retail Channel",
        )
        fig.update_layout(xaxis_title="Product Category", yaxis_title="Revenue", height=420)
        st.plotly_chart(fig, use_container_width=True)

    # D. Regional Performance
    with c2_right:
        color_by_segment = st.selectbox(
            "Regional performance breakdown",
            options=["None", "Color by segment"],
            index=0,
        )
        reg = (
            filtered.groupby([cols["customerregion"]] + ([cols["label"]] if color_by_segment != "None" else []), dropna=False)[
                cols["purchaseamount"]
            ]
            .sum()
            .reset_index()
        )
        reg_order = (
            filtered.groupby(cols["customerregion"], dropna=False)[cols["purchaseamount"]]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
        fig = px.bar(
            reg,
            x=cols["customerregion"],
            y=cols["purchaseamount"],
            color=(cols["label"] if color_by_segment != "None" else None),
            category_orders={cols["customerregion"]: reg_order},
            title="Regional Revenue Performance",
        )
        fig.update_layout(xaxis_title="Region", yaxis_title="Revenue", height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # At-Risk Detection Panel
    st.subheader("Early Warning Signals (Heuristic, Explainable)")

    # Tunable thresholds (easy to adjust)
    LOW_SAT_THRESHOLD = 3.0
    ENGAGEMENT_RATIO_THRESHOLD = 0.85  # segment tx/customer < overall * this triggers
    CONCENTRATION_TOPN = 10
    CONCENTRATION_SHARE_THRESHOLD = 0.40  # top N customers share of revenue

    overall_tpc = (filtered[cols["transactionid"]].nunique() / filtered[cols["customerid"]].nunique()) if filtered[cols["customerid"]].nunique() else 0.0

    seg_stats = filtered.groupby(cols["label"], dropna=False).agg(
        avg_satisfaction=(cols["customersatisfaction"], "mean"),
        revenue=(cols["purchaseamount"], "sum"),
        transactions=(cols["transactionid"], "nunique"),
        unique_customers=(cols["customerid"], "nunique"),
    ).reset_index()

    seg_stats["tx_per_customer"] = seg_stats.apply(
        lambda r: (r["transactions"] / r["unique_customers"]) if r["unique_customers"] else 0.0, axis=1
    )

    # Concentration metric per segment
    conc_values = []
    for seg_val, g in filtered.groupby(cols["label"], dropna=False):
        seg_rev = float(g[cols["purchaseamount"]].sum())
        top_share = 0.0
        if seg_rev > 0:
            top_cust = (
                g.groupby(cols["customerid"], dropna=False)[cols["purchaseamount"]]
                .sum()
                .sort_values(ascending=False)
                .head(CONCENTRATION_TOPN)
                .sum()
            )
            top_share = float(top_cust) / seg_rev
        conc_values.append((seg_val, top_share))

    conc_df = pd.DataFrame(conc_values, columns=[cols["label"], "top10_revenue_share"])
    seg_stats = seg_stats.merge(conc_df, on=cols["label"], how="left")

    display_table = seg_stats.copy()
    display_table["revenue"] = display_table["revenue"].map(lambda x: float(x))
    display_table["avg_satisfaction"] = display_table["avg_satisfaction"].map(lambda x: float(x) if x == x else float("nan"))
    display_table["top10_revenue_share"] = display_table["top10_revenue_share"].fillna(0.0)

    st.dataframe(
        display_table.rename(
            columns={
                cols["label"]: "segment",
                "avg_satisfaction": "avg_satisfaction",
                "revenue": "revenue",
                "transactions": "transactions",
                "unique_customers": "unique_customers",
                "tx_per_customer": "tx_per_customer",
                "top10_revenue_share": "top10_revenue_share",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    triggered_actions: List[str] = []
    any_warning = False

    for _, r in seg_stats.iterrows():
        seg = r[cols["label"]]
        seg_avg_sat = r["avg_satisfaction"]
        seg_tpc = r["tx_per_customer"]
        seg_conc = float(r.get("top10_revenue_share", 0.0) or 0.0)

        seg_warnings = []

        if seg_avg_sat == seg_avg_sat and float(seg_avg_sat) < LOW_SAT_THRESHOLD:
            seg_warnings.append(f"Low satisfaction (avg {float(seg_avg_sat):.2f} < {LOW_SAT_THRESHOLD:.1f})")
            triggered_actions.append("Improve service recovery and post-purchase support for low-satisfaction segments.")
        if overall_tpc > 0 and float(seg_tpc) < overall_tpc * ENGAGEMENT_RATIO_THRESHOLD:
            seg_warnings.append(
                f"Lower engagement proxy (tx/customer {float(seg_tpc):.2f} vs overall {overall_tpc:.2f})"
            )
            triggered_actions.append("Run targeted retention offers to increase repeat purchases (bundles, loyalty, win-back).")
        if seg_conc > CONCENTRATION_SHARE_THRESHOLD:
            seg_warnings.append(
                f"High concentration risk (top {CONCENTRATION_TOPN} customers = {seg_conc:.1%} of segment revenue)"
            )
            triggered_actions.append("Reduce revenue concentration risk by broadening reach (lookalike audiences, cross-sell).")

        if seg_warnings:
            any_warning = True
            st.warning(f"Segment '{seg}' signals: " + "; ".join(seg_warnings))

    if not any_warning:
        st.write("No early warning rules were triggered for the current filters.")

    if triggered_actions:
        # Deduplicate while preserving order
        deduped = list(dict.fromkeys(triggered_actions).keys())
        st.write("Recommended Actions")
        st.write([f"- {a}" for a in deduped])

    st.write("")

    # Top Customers Panel
    st.subheader("Top Customers")

    top_n = st.selectbox("Select Top N customers", options=[5, 10, 20], index=1)

    cust = (
        filtered.groupby(cols["customerid"], dropna=False)
        .agg(
            total_revenue=(cols["purchaseamount"], "sum"),
            transactions=(cols["transactionid"], "nunique"),
            avg_satisfaction=(cols["customersatisfaction"], "mean"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
        .head(int(top_n))
    )

    # Enrich with most frequent category/channel
    detail = filtered[[cols["customerid"], cols["productcategory"], cols["retailchannel"]]].copy()

    most_cat = detail.groupby(cols["customerid"])[cols["productcategory"]].apply(safe_mode).reset_index(name="most_frequent_productcategory")
    most_ch = detail.groupby(cols["customerid"])[cols["retailchannel"]].apply(safe_mode).reset_index(name="most_frequent_retailchannel")

    cust = cust.merge(most_cat, on=cols["customerid"], how="left").merge(most_ch, on=cols["customerid"], how="left")

    tc_left, tc_right = st.columns(2)

    with tc_left:
        display_cust = cust.rename(
            columns={
                cols["customerid"]: "customerid",
                "total_revenue": "total_revenue",
                "transactions": "transactions",
                "avg_satisfaction": "avg_satisfaction",
                "most_frequent_productcategory": "most_frequent_productcategory",
                "most_frequent_retailchannel": "most_frequent_retailchannel",
            }
        )
        st.dataframe(display_cust, use_container_width=True, hide_index=True)

    with tc_right:
        fig = px.bar(
            cust.sort_values("total_revenue", ascending=True),
            x="total_revenue",
            y=cols["customerid"],
            orientation="h",
            title=f"Top {top_n} Customers by Revenue",
        )
        fig.update_layout(xaxis_title="Revenue", yaxis_title="Customer", height=420)
        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    # Data Table
    st.subheader("Filtered Transactions")

    preferred_order = [
        cols["transactiondate"],
        cols["transactionid"],
        cols["customerid"],
        cols["label"],
        cols["purchaseamount"],
        cols["productcategory"],
        cols["retailchannel"],
        cols["customerregion"],
        cols["customergender"],
        cols["customeragegroup"],
        cols["customersatisfaction"],
        cols["idx"],
    ]
    final_cols = [c for c in preferred_order if c in filtered.columns]
    st.dataframe(filtered[final_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
