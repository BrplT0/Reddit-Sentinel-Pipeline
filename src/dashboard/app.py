from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.config import get_option

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dashboard.data_loader import (  # noqa: E402
    load_country_daily,
    load_country_snapshot,
    load_dataset_summary,
    load_subreddit_daily,
    resolve_gold_dir,
)

st.set_page_config(
    page_title="Reddit Happiness Index",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
        max-width: 1400px;
    }

    [data-testid="stMetricValue"] {
        font-size: 32px;
        font-weight: 700;
        color: #1f77b4;
    }

    [data-testid="stMetricDelta"] {
        font-size: 16px;
        font-weight: 600;
    }

    h1 {
        font-weight: 800;
        font-size: 2.8rem !important;
        padding-bottom: 0.5rem;
    }

    .title-gradient {
        background: linear-gradient(120deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    h2 {
        font-weight: 700;
        font-size: 1.8rem !important;
        padding-top: 1.5rem;
        padding-bottom: 0.5rem;
    }

    h3 {
        font-weight: 600;
        padding-top: 1rem;
    }

    div[data-testid="stHorizontalBlock"] {
        gap: 1.2rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg, rgba(240, 242, 246, 0.8) 0%, rgba(240, 242, 246, 0.4) 100%
        );
        padding-top: 2rem;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }

    .stSelectbox label {
        font-weight: 600;
        font-size: 1rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 1rem;
        padding: 0.5rem 1.5rem;
    }

    hr {
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
        border: none;
        border-top: 1px solid rgba(0, 0, 0, 0.1);
    }

    @media (prefers-color-scheme: dark) {
        [data-testid="stSidebar"] {
            background: linear-gradient(
                180deg, rgba(20, 25, 35, 0.9) 0%, rgba(20, 25, 35, 0.4) 100%
            );
        }

        [data-testid="stMetricValue"] {
            color: #58a6ff;
        }

        hr {
            border-top: 1px solid rgba(255, 255, 255, 0.1);
        }
    }

    .stAlert {
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

gold_dir_str = resolve_gold_dir().as_posix()

with st.sidebar:
    st.header("⚙️ Filters & Settings")

    st.subheader("Sample Size")
    min_comments = int(
        st.number_input(
            "Minimum comments",
            min_value=1,
            max_value=100000,
            value=1,
            step=5,
        )
    )

    st.subheader("Happiness Score Range")
    score_filter = st.slider(
        "Filter by score",
        min_value=-1.0,
        max_value=1.0,
        value=(-1.0, 1.0),
        step=0.05,
        label_visibility="collapsed",
    )

    st.subheader("Quick Stats")
    show_top = int(st.number_input("Show top N countries", min_value=5, max_value=20, value=10))

df_snapshot_all = load_country_snapshot(gold_dir_str, min_comments=1)
df_snapshot = load_country_snapshot(gold_dir_str, min_comments=min_comments)
df_daily = load_country_daily(gold_dir_str, min_comments=min_comments)
df_subreddit_daily = load_subreddit_daily(gold_dir_str, min_comments=min_comments)
dataset_summary = load_dataset_summary(gold_dir_str)

if (
    not df_snapshot_all.empty
    and (df_snapshot_all["country"].astype(str).str.strip().str.lower() != "world").any()
):
    df_snapshot_all = df_snapshot_all[
        df_snapshot_all["country"].astype(str).str.strip().str.lower() != "world"
    ].copy()
if (
    not df_snapshot.empty
    and (df_snapshot["country"].astype(str).str.strip().str.lower() != "world").any()
):
    df_snapshot = df_snapshot[
        df_snapshot["country"].astype(str).str.strip().str.lower() != "world"
    ].copy()
if (
    not df_daily.empty
    and (df_daily["country"].astype(str).str.strip().str.lower() != "world").any()
):
    df_daily = df_daily[
        df_daily["country"].astype(str).str.strip().str.lower() != "world"
    ].copy()

latest_comment_date = "N/A"
last_updated_str = "Unknown"
if not df_snapshot_all.empty:
    latest_date_val = pd.to_datetime(df_snapshot_all["comment_date"]).max()
    if pd.notna(latest_date_val):
        latest_comment_date = latest_date_val.strftime("%Y-%m-%d")
    if "updated_at_utc" in df_snapshot_all.columns:
        updated_val = pd.to_datetime(df_snapshot_all["updated_at_utc"], utc=True).max()
        if pd.notna(updated_val):
            last_updated_str = updated_val.strftime("%Y-%m-%d %H:%M UTC")

total_scored_all_time = int(dataset_summary.get("total_scored_comments", 0))
latest_day_all_comments = int(dataset_summary.get("latest_day_comments", 0))
latest_pull_date = dataset_summary.get("latest_pull_date")
latest_pull_raw = dataset_summary.get("latest_pull_raw_comments")
latest_pull_clean = dataset_summary.get("latest_pull_clean_comments")
total_scraped_all_time = dataset_summary.get("total_scraped_comments")

with st.sidebar:
    st.divider()
    st.subheader("📦 Dataset Overview")
    st.caption(f"🕒 Last refresh: {last_updated_str}")
    st.caption(f"📅 Latest data date: {latest_comment_date}")
    st.caption(f"💬 Latest day comments: {latest_day_all_comments:,}")
    st.caption(f"📊 Total scored (all-time): {total_scored_all_time:,}")
    if latest_pull_raw is not None:
        pull_label = f" ({latest_pull_date})" if latest_pull_date else ""
        st.caption(f"📥 Last pull scraped{pull_label}: {int(latest_pull_raw):,}")
    if latest_pull_clean is not None:
        st.caption(f"🧹 Last pull clean: {int(latest_pull_clean):,}")
    if (
        total_scraped_all_time is not None
        and latest_pull_raw is not None
        and int(total_scraped_all_time) > int(latest_pull_raw)
    ):
        st.caption(f"🗄️ All-time scraped: {int(total_scraped_all_time):,}")
    st.caption(f"🌍 Tracked countries: {len(df_snapshot_all)}")
    st.caption(f"📈 Daily data points: {len(df_daily):,}")

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown(
        '<h1>🌍 <span class="title-gradient">Reddit Happiness Index</span></h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtitle">'
        "Multilingual sentiment analysis across countries backed by Gold Parquet & DuckDB"
        "</p>",
        unsafe_allow_html=True,
    )

with col2:
    if not df_snapshot_all.empty:
        st.metric(
            label="Countries Tracked",
            value=len(df_snapshot_all),
            delta=f"Latest {latest_comment_date}",
        )

if df_snapshot_all.empty:
    st.error("Gold sentiment data not found. Please run `python main.py` first.")
    st.stop()

df_filtered = df_snapshot[
    (df_snapshot["happiness_value"] >= score_filter[0])
    & (df_snapshot["happiness_value"] <= score_filter[1])
].copy()

if df_filtered.empty:
    st.warning(
        "No countries match the active filters. "
        "Try lowering Minimum comments or widening the score range."
    )
    st.stop()

col1, col2, col3, col4 = st.columns(4)

with col1:
    avg_happiness = float(df_filtered["happiness_value"].mean())
    st.metric(
        label="🌟 Global Average",
        value=f"{avg_happiness:.3f}",
        delta=f"{avg_happiness:+.3f}" if avg_happiness != 0 else "0.000",
    )

with col2:
    happiest = df_filtered.loc[df_filtered["happiness_value"].idxmax()]
    st.metric(
        label="😊 Happiest Country",
        value=str(happiest["country"]),
        delta=f"{float(happiest['happiness_value']):.3f}",
    )

with col3:
    saddest = df_filtered.loc[df_filtered["happiness_value"].idxmin()]
    st.metric(
        label="😔 Lowest Score",
        value=str(saddest["country"]),
        delta=f"{float(saddest['happiness_value']):.3f}",
        delta_color="inverse",
    )

with col4:
    total_comments = int(df_filtered["comment_count"].sum())
    if total_scored_all_time > 0:
        comments_delta = (
            f"All-time: {total_scored_all_time:,} scored"
            if min_comments == 1
            else f"All-time: {total_scored_all_time:,} • min ≥ {min_comments}"
        )
    else:
        comments_delta = f"min_comments ≥ {min_comments}"
    st.metric(
        label="💬 Latest Day Comments",
        value=f"{total_comments:,}",
        delta=comments_delta,
    )

st.divider()

current_theme = get_option("theme.base")
is_dark = current_theme == "dark"
plotly_template = "plotly_dark" if is_dark else "plotly_white"
bg_color = "rgba(14, 17, 23, 0)" if is_dark else "rgba(255, 255, 255, 0)"
grid_color = "rgba(255, 255, 255, 0.1)" if is_dark else "rgba(0, 0, 0, 0.1)"

tab1, tab2, tab3 = st.tabs(["🗺️ Global Map", "📊 Rankings", "📈 Trends"])

with tab1:
    st.subheader("Interactive World Happiness Map")

    try:
        fig_map = px.choropleth(
            df_filtered,
            locations="country",
            locationmode="country names",
            color="happiness_value",
            hover_name="country",
            hover_data={
                "happiness_value": ":.3f",
                "comment_count": ":,",
                "positive_ratio": ":.1%",
                "neutral_ratio": ":.1%",
                "negative_ratio": ":.1%",
                "comment_date": True,
                "country": False,
            },
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            range_color=[-1, 1],
            labels={
                "happiness_value": "Happiness Score",
                "comment_count": "Comments",
                "positive_ratio": "Positive",
                "neutral_ratio": "Neutral",
                "negative_ratio": "Negative",
                "comment_date": "Comment Date",
            },
            template=plotly_template,
        )

        fig_map.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            geo=dict(
                bgcolor=bg_color,
                showframe=False,
                showcountries=True,
                countrycolor=grid_color,
                projection_type="natural earth",
                showlakes=False,
                coastlinecolor=grid_color,
            ),
            coloraxis_colorbar=dict(
                title="Score",
                thickness=20,
                len=0.7,
                bgcolor=bg_color,
                tickfont=dict(size=12),
                x=1.02,
            ),
            height=600,
            hoverlabel=dict(
                bgcolor="white" if not is_dark else "#1e1e1e",
                font_size=13,
                font_family="Arial",
            ),
        )

        st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": False})
    except Exception as exc:
        st.error(f"Error rendering map: {exc}")

with tab2:
    st.subheader("Country Rankings")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"#### 🏆 Top {show_top} Happiest Countries")
        top_countries = df_filtered.nlargest(show_top, "happiness_value")

        top_min = min(0.0, float(top_countries["happiness_value"].min()))
        top_max = max(0.0, float(top_countries["happiness_value"].max()))
        top_span = max(top_max - top_min, 0.1)
        top_x_range = [
            top_min - (0.24 * top_span if top_min < 0 else 0.04 * top_span),
            top_max + (0.24 * top_span if top_max >= 0 else 0.04 * top_span),
        ]

        fig_top = go.Figure()
        fig_top.add_trace(
            go.Bar(
                x=top_countries["happiness_value"],
                y=top_countries["country"],
                orientation="h",
                customdata=top_countries["comment_count"],
                marker=dict(
                    color=top_countries["happiness_value"],
                    colorscale="Greens",
                    showscale=False,
                ),
                text=top_countries["happiness_value"].round(3),
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>Score: %{x:.3f}<br>Comments: %{customdata:,}<extra></extra>"
                ),
            )
        )

        fig_top.update_layout(
            template=plotly_template,
            height=400,
            margin=dict(l=15, r=25, t=20, b=0),
            xaxis=dict(
                title="Happiness Score",
                range=top_x_range,
                zeroline=True,
                zerolinecolor=grid_color,
            ),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            showlegend=False,
        )

        st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})

    with col2:
        st.markdown(f"#### 📉 Bottom {show_top} Countries")
        bottom_countries = df_filtered.nsmallest(show_top, "happiness_value")

        bot_min = min(0.0, float(bottom_countries["happiness_value"].min()))
        bot_max = max(0.0, float(bottom_countries["happiness_value"].max()))
        bot_span = max(bot_max - bot_min, 0.1)
        bot_x_range = [
            bot_min - (0.24 * bot_span if bot_min <= 0 else 0.04 * bot_span),
            bot_max + (0.24 * bot_span if bot_max > 0 else 0.04 * bot_span),
        ]

        fig_bottom = go.Figure()
        fig_bottom.add_trace(
            go.Bar(
                x=bottom_countries["happiness_value"],
                y=bottom_countries["country"],
                orientation="h",
                customdata=bottom_countries["comment_count"],
                marker=dict(
                    color=bottom_countries["happiness_value"],
                    colorscale="Reds_r",
                    showscale=False,
                ),
                text=bottom_countries["happiness_value"].round(3),
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>Score: %{x:.3f}<br>Comments: %{customdata:,}<extra></extra>"
                ),
            )
        )

        fig_bottom.update_layout(
            template=plotly_template,
            height=400,
            margin=dict(l=15, r=25, t=20, b=0),
            xaxis=dict(
                title="Happiness Score",
                range=bot_x_range,
                zeroline=True,
                zerolinecolor=grid_color,
            ),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            showlegend=False,
        )

        st.plotly_chart(fig_bottom, width="stretch", config={"displayModeBar": False})

    st.markdown("#### 📊 Score Distribution")
    fig_hist = px.histogram(
        df_filtered,
        x="happiness_value",
        nbins=30,
        labels={"happiness_value": "Happiness Score", "count": "Number of Countries"},
        template=plotly_template,
        color_discrete_sequence=["#1f77b4"],
    )

    fig_hist.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        showlegend=False,
        bargap=0.1,
    )

    st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

    if not df_subreddit_daily.empty:
        st.markdown("#### 🧩 Subreddit Breakdown")
        display_cols = [
            col
            for col in (
                "comment_date",
                "country",
                "subreddit",
                "comment_count",
                "happiness_value",
                "positive_ratio",
                "neutral_ratio",
                "negative_ratio",
            )
            if col in df_subreddit_daily.columns
        ]
        df_sub_display = df_subreddit_daily[display_cols].head(50).copy()
        if "comment_date" in df_sub_display.columns:
            df_sub_display["comment_date"] = pd.to_datetime(
                df_sub_display["comment_date"]
            ).dt.strftime("%Y-%m-%d")
        for float_col in ("happiness_value", "positive_ratio", "neutral_ratio", "negative_ratio"):
            if float_col in df_sub_display.columns:
                df_sub_display[float_col] = df_sub_display[float_col].astype(float).round(4)
        st.dataframe(
            df_sub_display,
            width="stretch",
            hide_index=True,
        )

with tab3:
    if not df_daily.empty:
        st.subheader("Historical Trends Analysis")

        col1, col2 = st.columns([2, 1])

        with col1:
            country_list = sorted(df_daily["country"].unique())
            selected_country = st.selectbox(
                "🔍 Select a country to analyze trends",
                country_list,
                index=0,
            )

        with col2:
            if selected_country:
                df_country = df_daily[df_daily["country"] == selected_country].sort_values(
                    by="comment_date"
                )
                if len(df_country) > 1:
                    first_val = float(df_country["happiness_value"].iloc[0])
                    last_val = float(df_country["happiness_value"].iloc[-1])
                    trend_change = last_val - first_val
                    st.metric(
                        "Overall Change",
                        f"{trend_change:+.3f}",
                        delta=(
                            f"{(trend_change / abs(first_val) * 100):+.1f}%"
                            if first_val != 0
                            else "N/A"
                        ),
                    )

        if selected_country:
            df_trend = df_daily[df_daily["country"] == selected_country].sort_values(
                by="comment_date"
            )
            hover_custom = df_trend[
                ["comment_count", "positive_ratio", "neutral_ratio", "negative_ratio"]
            ].to_numpy()

            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=df_trend["comment_date"],
                    y=df_trend["happiness_value"],
                    mode="lines+markers",
                    name=selected_country,
                    customdata=hover_custom,
                    line=dict(color="#1f77b4", width=3),
                    marker=dict(size=8, color="#1f77b4", line=dict(width=2, color="white")),
                    hovertemplate=(
                        "<b>%{x|%Y-%m-%d}</b><br>"
                        "Score: %{y:.3f}<br>"
                        "Comments: %{customdata[0]:,}<br>"
                        "Pos/Neu/Neg: %{customdata[1]:.1%} / %{customdata[2]:.1%} / "
                        "%{customdata[3]:.1%}"
                        "<extra></extra>"
                    ),
                )
            )

            avg_line = float(df_trend["happiness_value"].mean())
            fig_trend.add_hline(
                y=avg_line,
                line_dash="dash",
                line_color="gray",
                opacity=0.5,
                annotation_text=f"Average: {avg_line:.3f}",
                annotation_position="right",
            )

            fig_trend.update_layout(
                title=f"Happiness Trend for {selected_country}",
                template=plotly_template,
                height=500,
                margin=dict(l=0, r=0, t=40, b=0),
                xaxis_title="Comment Date (UTC)",
                yaxis_title="Happiness Score",
                yaxis=dict(range=[-1, 1]),
                paper_bgcolor=bg_color,
                plot_bgcolor=bg_color,
                hovermode="x unified",
                showlegend=False,
            )

            st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False})

            std_val = df_trend["happiness_value"].std()
            std_display = f"{float(std_val):.3f}" if pd.notna(std_val) else "0.000"

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Average Score", f"{avg_line:.3f}")
            with col2:
                st.metric("Highest", f"{float(df_trend['happiness_value'].max()):.3f}")
            with col3:
                st.metric("Lowest", f"{float(df_trend['happiness_value'].min()):.3f}")
            with col4:
                st.metric("Std Dev", std_display)
    else:
        st.info(
            "Historical time series data is not yet available. "
            "Run more data collection cycles to see trends."
        )

st.divider()
st.caption(
    "Dashboard cached for 5 minutes • Powered by Gold Parquet & DuckDB • "
    "Built with Streamlit & Plotly"
)
