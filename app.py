"""Smart City Public Feedback Command Center — Streamlit Application.

Four municipal analytics workflows:
1. Command center   — KPIs, ward hotspots, daily trends, department load & duplicates
2. Analyze complaint — instant single-complaint NLP triage, SLA routing & explainability
3. Bulk CSV scan     — upload any grievance CSV, filter by SLA/duplicates & export
4. Executive report  — offline smart briefing, LLM prompt & optional live Gemini/OpenAI call
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analyze import (
    analyze_feedback,
    analyze_single_feedback,
    summarize_dataframe,
)
from src.llm_layer import (
    build_llm_prompt,
    generate_live_llm_briefing,
    generate_markdown_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "public_feedback_sample.csv"

SAMPLE_COMPLAINTS: dict[str, tuple[str, str, str]] = {
    "Critical sewage (EN)": (
        "Ward 4",
        "Mobile App",
        "Sewage overflow behind our apartments near the school is an emergency and needs immediate action.",
    ),
    "Negation check (EN)": (
        "Ward 4",
        "Social Media",
        "The public park is dirty and benches are broken. Children cannot play safely.",
    ),
    "Hinglish water issue": (
        "Ward 2",
        "WhatsApp Bot",
        "Subah se paani nahi aa raha hai aur pipeline leakage se bahut pareshani hai.",
    ),
    "Hindi sanitation": (
        "Ward 1",
        "Helpline",
        "बाजार के पास तीन दिन से कचरा नहीं उठाया गया है और बहुत बदबू आ रही है।",
    ),
    "Positive praise": (
        "Ward 5",
        "Web Portal",
        "Street sweeping has improved a lot this month. Good job by the sanitation team!",
    ),
}

PRIORITY_BADGE: dict[str, tuple[str, str]] = {
    "P1 · Critical": ("red", ":material/emergency:"),
    "P2 · High": ("orange", ":material/priority_high:"),
    "P3 · Medium": ("blue", ":material/schedule:"),
    "P4 · Routine": ("green", ":material/check_circle:"),
    "P4 · Low": ("green", ":material/check_circle:"),
}

SENTIMENT_BADGE: dict[str, tuple[str, str]] = {
    "Negative": ("red", ":material/sentiment_dissatisfied:"),
    "Neutral": ("gray", ":material/sentiment_neutral:"),
    "Positive": ("green", ":material/sentiment_satisfied:"),
}


@st.cache_data
def load_and_analyze_sample(path_str: str, n_topics: int = 5) -> pd.DataFrame:
    df = pd.read_csv(path_str, encoding="utf-8-sig")
    return analyze_feedback(df, n_topics=n_topics)


def init_state() -> None:
    default_ward, default_src, default_text = SAMPLE_COMPLAINTS["Critical sewage (EN)"]
    st.session_state.setdefault("single_text", default_text)
    st.session_state.setdefault("single_ward", default_ward)
    st.session_state.setdefault("single_source", default_src)
    st.session_state.setdefault("city_name_input", "Indore Smart City")
    st.session_state.setdefault("live_llm_output", "")
    st.session_state.setdefault("live_llm_error", "")
    st.session_state.setdefault("llm_api_key_input", "")


def apply_sample_complaint(name: str) -> None:
    ward, src, text = SAMPLE_COMPLAINTS[name]
    st.session_state["single_ward"] = ward
    st.session_state["single_source"] = src
    st.session_state["single_text"] = text


def get_active_dataset(uploaded_file) -> tuple[pd.DataFrame, str]:
    """Return analyzed dataframe and label from uploaded CSV or built-in sample."""
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        if "feedback_text" not in raw.columns:
            st.error(
                "Uploaded CSV is missing the required `feedback_text` column.",
                title="CSV schema mismatch",
            )
            st.stop()
        return analyze_feedback(raw), f"Uploaded: {uploaded_file.name}"
    return load_and_analyze_sample(str(SAMPLE_CSV)), "Sample dataset (160 civic entries)"


def render_command_center(df: pd.DataFrame) -> None:
    """Executive overview: KPIs, filters, ward hotspots, trends & department load."""
    st.subheader("Smart city command center")
    st.caption(
        "Filter citizen grievances across wards, departments, sentiment, and languages "
        "to spot urgent hotspots and recurring infrastructure failures."
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        ward_opts = sorted(df["ward"].astype(str).unique())
        cat_opts = sorted(df["category"].astype(str).unique())
        sent_opts = ["Negative", "Neutral", "Positive"]
        lang_opts = sorted(df["language"].astype(str).unique()) if "language" in df.columns else []

        sel_wards = f1.multiselect("Ward", ward_opts, placeholder="All wards", key="cc_wards")
        sel_cats = f2.multiselect("Category", cat_opts, placeholder="All categories", key="cc_cats")
        sel_sents = f3.multiselect("Sentiment", sent_opts, placeholder="All sentiments", key="cc_sents")
        sel_langs = f4.multiselect("Language", lang_opts, placeholder="All languages", key="cc_langs")

    filtered = df.copy()
    if sel_wards:
        filtered = filtered[filtered["ward"].isin(sel_wards)]
    if sel_cats:
        filtered = filtered[filtered["category"].isin(sel_cats)]
    if sel_sents:
        filtered = filtered[filtered["sentiment"].isin(sel_sents)]
    if sel_langs and "language" in filtered.columns:
        filtered = filtered[filtered["language"].isin(sel_langs)]

    if filtered.empty:
        st.info("No feedback matches the selected filters.", title="Empty slice")
        return

    summary = summarize_dataframe(filtered)
    neg_pct = (summary["negative_feedback_count"] / max(summary["total_feedback"], 1)) * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total feedback", f"{summary['total_feedback']:,}")
    k2.metric("P1 Critical (4–12h)", f"{summary['critical_count']:,}", delta=f"{summary['high_priority_count']} P1+P2", delta_color="off")
    k3.metric("Negative share", f"{neg_pct:.1f}%", delta=f"{summary['negative_feedback_count']} entries", delta_color="off")
    k4.metric("Avg urgency", f"{summary['average_urgency']:.2f} / 5")
    k5.metric("Recurring duplicates", f"{summary['duplicate_issue_count']:,}", delta="Clustered issues", delta_color="off")

    c_left, c_right = st.columns([1.25, 1.0])
    with c_left:
        with st.container(border=True):
            st.markdown("#### Complaints by service category")
            cat_df = (
                filtered["category"]
                .value_counts()
                .reset_index()
            )
            cat_df.columns = ["category", "count"]
            cat_df = cat_df.iloc[::-1].reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 145, "right": 26, "top": 12, "bottom": 30},
                    "dataset": {"source": cat_df},
                    "xAxis": {"type": "value", "minInterval": 1},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Entries",
                            "encode": {"x": "count", "y": "category"},
                            "label": {"show": True, "position": "right"},
                        }
                    ],
                },
                height=300,
                alt="Horizontal bar chart of citizen complaints grouped by municipal service category",
            )

    with c_right:
        with st.container(border=True):
            st.markdown("#### Sentiment distribution")
            sent_df = (
                filtered["sentiment"]
                .value_counts()
                .reindex(["Negative", "Neutral", "Positive"], fill_value=0)
                .reset_index()
            )
            sent_df.columns = ["sentiment", "count"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                    "legend": {"bottom": 0},
                    "color": ["#DC2626", "#94A3B8", "#15803D"],
                    "series": [
                        {
                            "type": "pie",
                            "radius": ["44%", "70%"],
                            "center": ["50%", "44%"],
                            "label": {"formatter": "{b}\n{d}%", "fontSize": 11},
                            "data": [
                                {"name": r.sentiment, "value": int(r.count)}
                                for r in sent_df.itertuples()
                            ],
                        }
                    ],
                },
                height=300,
                alt="Donut chart showing proportion of Negative, Neutral, and Positive feedback",
            )

    # Daily trend (if dates exist) + ward hotspot ranking
    c_trend, c_ward = st.columns([1.2, 1.0])
    with c_trend:
        with st.container(border=True):
            st.markdown("#### 30-day feedback trend")
            if "date" in filtered.columns and filtered["date"].notna().any():
                trend_df = filtered.dropna(subset=["date"]).copy()
                trend_df["day"] = trend_df["date"].dt.strftime("%Y-%m-%d")
                daily = (
                    trend_df.pivot_table(
                        index="day",
                        columns="sentiment",
                        values="feedback_id",
                        aggfunc="count",
                        fill_value=0,
                    )
                    .reindex(columns=["Negative", "Neutral", "Positive"], fill_value=0)
                    .reset_index()
                )
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 40, "right": 18, "top": 34, "bottom": 34},
                        "color": ["#DC2626", "#94A3B8", "#15803D"],
                        "dataset": {"source": daily},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "minInterval": 1},
                        "series": [
                            {"type": "bar", "stack": "total", "name": "Negative", "encode": {"x": "day", "y": "Negative"}},
                            {"type": "bar", "stack": "total", "name": "Neutral", "encode": {"x": "day", "y": "Neutral"}},
                            {"type": "bar", "stack": "total", "name": "Positive", "encode": {"x": "day", "y": "Positive"}},
                        ],
                    },
                    height=265,
                    alt="Stacked daily bar chart of citizen feedback volume split by sentiment",
                )
            else:
                st.caption("Include a `date` column in uploaded CSVs to view daily feedback trends.")

    with c_ward:
        with st.container(border=True):
            st.markdown("#### Ward hotspot ranking")
            hot_df = summary["ward_hotspots"].copy()
            st.dataframe(
                hot_df.rename(
                    columns={
                        "ward": "Ward",
                        "complaints": "Entries",
                        "avg_urgency": "Avg urgency",
                        "negative_pct": "Neg %",
                        "critical_p1": "P1",
                        "top_category": "Top issue",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Neg %": st.column_config.ProgressColumn("Neg %", format="%.1f%%", min_value=0, max_value=100),
                },
                alt="Ward hotspot ranking table ordered by critical complaints and average urgency",
            )

    c_dept, c_dup = st.columns([1.2, 1.0])
    with c_dept:
        with st.container(border=True):
            st.markdown("#### Department workload & SLA queue")
            dept_df = summary["department_workload"].rename(
                columns={
                    "department": "Department",
                    "total": "Total",
                    "p1_critical": "P1 Critical",
                    "p2_high": "P2 High",
                    "avg_urgency": "Avg urgency",
                }
            )
            st.dataframe(
                dept_df,
                hide_index=True,
                width="stretch",
                alt="Municipal department workload showing total, P1 critical, and P2 high priority items",
            )

    with c_dup:
        with st.container(border=True):
            st.markdown("#### Recurring complaint clusters")
            dups = filtered[filtered["duplicate_cluster"].fillna("") != ""]
            if dups.empty:
                st.caption("No near-duplicate complaint clusters detected in this filter.")
            else:
                dup_summary = (
                    dups.groupby("duplicate_cluster")
                    .agg(
                        count=("feedback_id", "count"),
                        category=("category", "first"),
                        sample=("feedback_text", "first"),
                    )
                    .reset_index()
                    .sort_values("count", ascending=False)
                )
                st.dataframe(
                    dup_summary.rename(
                        columns={
                            "duplicate_cluster": "Cluster",
                            "count": "Repeats",
                            "category": "Category",
                            "sample": "Representative message",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    alt="Detected near-duplicate complaint clusters to consolidate municipal field tickets",
                )

    with st.expander("Top discovered NMF topics & language mix"):
        t1, t2 = st.columns(2)
        with t1:
            topic_counts = filtered["topic"].value_counts().head(8).reset_index()
            topic_counts.columns = ["Topic keywords", "Entries"]
            st.dataframe(topic_counts, hide_index=True, width="stretch", alt="Top recurring NMF topics extracted from citizen complaints")
        with t2:
            if "language" in filtered.columns:
                lang_counts = filtered["language"].value_counts().reset_index()
                lang_counts.columns = ["Language", "Entries"]
                st.dataframe(lang_counts, hide_index=True, width="stretch", alt="Detected language breakdown across English, Hinglish, and Hindi")


def render_single_analyzer() -> None:
    """Interactive single-complaint triage ticket with explainable NLP signals."""
    st.subheader("Analyze a single citizen complaint")
    st.caption(
        "Supports **English, Hinglish, and Hindi (Devanagari)** with negation-aware sentiment "
        "(e.g. *'cannot play safely'* is properly detected as Negative)."
    )

    with st.container(horizontal=True):
        st.caption("Try a preset:")
        for preset_name in SAMPLE_COMPLAINTS:
            st.button(
                preset_name,
                key=f"sample_fb_{preset_name}",
                on_click=apply_sample_complaint,
                args=(preset_name,),
            )

    with st.form("single_feedback_form", border=True):
        text_val = st.text_area(
            "Citizen complaint or suggestion",
            key="single_text",
            height=100,
            placeholder="Paste a complaint in English, Hinglish, or Hindi...",
        )
        c1, c2 = st.columns(2)
        ward_val = c1.text_input("Ward / locality", key="single_ward")
        src_val = c2.selectbox(
            "Channel",
            options=["Mobile App", "Web Portal", "Helpline", "Social Media", "WhatsApp Bot"],
            key="single_source",
        )
        st.form_submit_button(
            "Run NLP triage",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

    if not text_val.strip():
        st.info("Enter a feedback message above to run live NLP triage.")
        return

    res = analyze_single_feedback(text_val)
    p_color, p_icon = PRIORITY_BADGE.get(res["priority"], ("gray", ":material/info:"))
    s_color, s_icon = SENTIMENT_BADGE.get(res["sentiment"], ("gray", ":material/info:"))

    with st.container(border=True):
        badges = st.container(horizontal=True)
        with badges:
            st.badge(res["priority"], icon=p_icon, color=p_color)
            st.badge(f"Sentiment: {res['sentiment']}", icon=s_icon, color=s_color)
            st.badge(f"Language: {res['language']}", icon=":material/translate:", color="violet")

        st.markdown(f"### Routed to: **{res['department']}**")
        st.caption(f"Ward: **{ward_val or 'Unspecified'}** · Channel: **{src_val}** · Target SLA: **{res['sla_target']}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Category", res["category"], delta=f"{res['category_confidence'] * 100:.0f}% match", delta_color="off")
        m2.metric("Urgency score", f"{res['urgency']} / 5")
        m3.metric("Sentiment score", f"{res['sentiment_score']:+.2f}", help="Ranges from -1.0 (strongly negative) to +1.0 (strongly positive).")
        m4.metric("SLA target", res["sla_target"])

    e1, e2, e3 = st.columns(3)
    with e1:
        with st.container(border=True):
            st.markdown("#### Category signals")
            if res["category_signals"]:
                st.markdown(", ".join(f"`{s}`" for s in res["category_signals"]))
            else:
                st.caption("No strong domain keyword matched — routed to General Municipal Helpdesk.")
    with e2:
        with st.container(border=True):
            st.markdown("#### Sentiment signals")
            if res["sentiment_signals"]:
                st.markdown(", ".join(f"`{s}`" for s in res["sentiment_signals"]))
            else:
                st.caption("No strong polarity terms detected — classified as Neutral.")
    with e3:
        with st.container(border=True):
            st.markdown("#### Urgency triggers")
            if res["urgency_signals"]:
                st.markdown(", ".join(f"`{s}`" for s in res["urgency_signals"]))
            else:
                st.caption("No acute hazard or emergency trigger detected.")


def render_bulk_scanner(df: pd.DataFrame, source_label: str) -> None:
    """Filterable table of all analyzed feedback entries with CSV export."""
    st.subheader("Bulk complaint analysis & export")
    st.caption(f"Active dataset: **{source_label}** (`{len(df):,}` rows).")

    quick_filter = st.segmented_control(
        "Quick filter",
        options=["All", "P1 · Critical", "P1 + P2 High", "Negative only", "Duplicates only"],
        default="All",
        key="bulk_quick_filter",
    )

    view_df = df.copy()
    if quick_filter == "P1 · Critical":
        view_df = view_df[view_df["urgency"] >= 5]
    elif quick_filter == "P1 + P2 High":
        view_df = view_df[view_df["urgency"] >= 4]
    elif quick_filter == "Negative only":
        view_df = view_df[view_df["sentiment"] == "Negative"]
    elif quick_filter == "Duplicates only":
        view_df = view_df[view_df["duplicate_cluster"].fillna("") != ""]

    view_df = view_df.sort_values(["urgency", "sentiment_score"], ascending=[False, True]).reset_index(drop=True)

    cols = [
        c for c in [
            "feedback_id", "date", "ward", "source", "language", "category",
            "department", "priority", "urgency", "sla_target", "sentiment",
            "sentiment_score", "duplicate_cluster", "topic", "feedback_text",
        ]
        if c in view_df.columns
    ]

    st.dataframe(
        view_df[cols],
        hide_index=True,
        width="stretch",
        column_config={
            "urgency": st.column_config.ProgressColumn("Urgency (1–5)", format="%d", min_value=1, max_value=5),
            "sentiment_score": st.column_config.NumberColumn("Sent. score", format="%+.2f"),
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
        },
        alt="Analyzed citizen feedback table sorted by urgency and negative sentiment",
    )

    st.download_button(
        f"Download analyzed CSV ({len(view_df):,} rows)",
        data=view_df.to_csv(index=False).encode("utf-8"),
        file_name="analyzed_feedback.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )


def render_executive_report(df: pd.DataFrame) -> None:
    """Offline smart briefing, LLM-ready prompt, and optional live Gemini/OpenAI call."""
    st.subheader("Executive briefing & LLM layer")
    st.caption(
        "Generates an instant offline municipal briefing with zero API keys. "
        "Optionally supply a **Google Gemini** or **OpenAI** key to produce a live executive memo."
    )

    city_name = st.text_input("City / municipality name", key="city_name_input")
    summary = summarize_dataframe(df)
    report_md = generate_markdown_report(df, summary, city_name=city_name or "Smart City")
    prompt_txt = build_llm_prompt(df, summary, city_name=city_name or "Smart City")

    mode = st.segmented_control(
        "Report view",
        options=["Offline smart report", "LLM-ready prompt", "Live LLM briefing (BYOK)"],
        default="Offline smart report",
        key="report_tab",
    )

    if mode == "LLM-ready prompt":
        st.code(prompt_txt, language="markdown")
        st.download_button(
            "Download llm_prompt.txt",
            data=prompt_txt.encode("utf-8"),
            file_name="llm_prompt.txt",
            mime="text/plain",
            icon=":material/download:",
        )
    elif mode == "Live LLM briefing (BYOK)":
        with st.container(border=True):
            c1, c2 = st.columns([1.0, 2.0])
            provider = c1.selectbox("Provider", ["Google Gemini", "OpenAI"], key="llm_provider")
            api_key = c2.text_input(
                f"{provider} API key",
                type="password",
                key="llm_api_key_input",
                help="Used strictly in memory for this request — never saved or logged.",
            )
            secret_fallback = ""
            try:
                secret_name = "GEMINI_API_KEY" if provider == "Google Gemini" else "OPENAI_API_KEY"
                secret_fallback = str(st.secrets.get(secret_name, "")).strip()
            except Exception:
                pass

            if st.button("Generate live executive briefing", type="primary", icon=":material/auto_awesome:"):
                with st.spinner(f"Calling {provider}..."):
                    ok, output = generate_live_llm_briefing(
                        prompt_txt,
                        provider=provider,
                        api_key=api_key or secret_fallback,
                    )
                if ok:
                    st.session_state["live_llm_output"] = output
                    st.session_state["live_llm_error"] = ""
                else:
                    st.session_state["live_llm_error"] = output
                    st.session_state["live_llm_output"] = ""

        if st.session_state["live_llm_error"]:
            st.error(st.session_state["live_llm_error"], title="Live LLM request failed")
        if st.session_state["live_llm_output"]:
            with st.container(border=True):
                st.markdown(st.session_state["live_llm_output"])
                st.download_button(
                    "Download AI briefing (.md)",
                    data=st.session_state["live_llm_output"].encode("utf-8"),
                    file_name="ai_executive_briefing.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )
    else:
        with st.container(border=True):
            st.markdown(report_md)
        st.download_button(
            "Download city_report.md",
            data=report_md.encode("utf-8"),
            file_name="city_report.md",
            mime="text/markdown",
            type="primary",
            icon=":material/download:",
        )


# ---- Main App ----
st.set_page_config(
    page_title="Smart City Feedback Analyzer",
    page_icon=":material/location_city:",
    layout="wide",
)

init_state()

with st.sidebar:
    st.markdown("### :material/location_city: Smart City Feedback")
    st.caption("Multilingual civic NLP triage, ward hotspot analytics, SLA routing & LLM executive reporting.")
    st.divider()
    uploaded_csv = st.file_uploader(
        "Upload grievance CSV",
        type=["csv"],
        key="sidebar_csv_upload",
        help="Required column: feedback_text. Optional: feedback_id, date, ward, source.",
    )
    sample_template = pd.read_csv(SAMPLE_CSV).head(15).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download sample CSV template",
        data=sample_template,
        file_name="sample_civic_feedback.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    st.divider()
    st.markdown("**Engine capabilities**")
    st.caption(
        "- Negation-aware sentiment\n"
        "- English, Hinglish & Hindi support\n"
        "- Automatic department & SLA routing\n"
        "- NMF topic discovery & duplicate clusters\n"
        "- Offline briefing + optional Gemini / OpenAI"
    )

st.title("Smart city public feedback analyzer")
st.caption(
    "Turn unstructured citizen complaints in English, Hinglish, and Hindi into department-routed "
    "SLA priorities, ward hotspots, and executive briefings."
)

active_df, active_label = get_active_dataset(uploaded_csv)

view = st.segmented_control(
    "Workspace view",
    options=["Command center", "Analyze complaint", "Bulk CSV scan", "Executive report"],
    default="Command center",
    key="active_view",
    bind="query-params",
    label_visibility="collapsed",
)

if view == "Analyze complaint":
    render_single_analyzer()
elif view == "Bulk CSV scan":
    render_bulk_scanner(active_df, active_label)
elif view == "Executive report":
    render_executive_report(active_df)
else:
    render_command_center(active_df)
