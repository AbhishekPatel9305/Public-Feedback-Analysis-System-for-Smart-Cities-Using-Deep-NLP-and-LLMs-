"""LLM prompt builder, rich offline executive briefing, and optional BYOK live LLM calls.

Supports Google Gemini and OpenAI REST endpoints directly via ``requests``
(zero extra SDK dependencies). Always falls back cleanly to the offline report.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

REQUEST_TIMEOUT_SECONDS = 25


def build_llm_prompt(
    df: pd.DataFrame,
    summary: dict[str, Any] | None = None,
    city_name: str = "Smart City",
) -> str:
    """Create a structured executive briefing prompt for any LLM."""
    negative = df[df["sentiment"] == "Negative"]
    urgent = df.sort_values(["urgency", "sentiment_score"], ascending=[False, True]).head(8)
    category_counts = df["category"].value_counts().to_dict()
    lang_counts = df["language"].value_counts().to_dict() if "language" in df.columns else {}
    hotspot_text = (
        summary["ward_hotspots"].head(5).to_string(index=False)
        if summary and not summary["ward_hotspots"].empty
        else df["ward"].value_counts().head(5).to_string()
    )
    dup_count = int((df["duplicate_cluster"].fillna("") != "").sum()) if "duplicate_cluster" in df.columns else 0

    return f"""You are a senior urban governance analyst advising the Municipal Commissioner of {city_name}.

Using the verified citizen feedback analytics below, write a crisp, action-oriented briefing containing:
1. Executive summary (3–4 sentences)
2. Top 5 civic issues ranked by severity & volume
3. Priority ward hotspots and likely root causes
4. Immediate 24–48 hour department action plan (with SLA ownership)
5. 30-day systemic governance improvements

Dataset snapshot:
- Total entries analyzed: {len(df)}
- Negative sentiment entries: {len(negative)} ({(len(negative) / max(len(df), 1)) * 100:.1f}%)
- P1 Critical (urgency 5): {int((df['urgency'] >= 5).sum())}
- P2 High (urgency 4): {int((df['urgency'] == 4).sum())}
- Recurring / near-duplicate cluster entries: {dup_count}
- Language mix: {lang_counts}
- Category distribution: {category_counts}

Top ward hotspots:
{hotspot_text}

Highest urgency complaints:
{urgent[['feedback_id', 'ward', 'category', 'department', 'urgency', 'feedback_text']].to_string(index=False)}

Keep recommendations concrete, realistic, and tailored to municipal operations.
"""


def generate_markdown_report(
    df: pd.DataFrame,
    summary: dict[str, Any],
    city_name: str = "Smart City",
) -> str:
    """Create a polished offline executive report without requiring an external LLM."""
    top_categories = df["category"].value_counts().head(6)
    cat_lines = "\n".join(
        f"| {cat} | {count} | {(count / max(len(df), 1)) * 100:.1f}% |"
        for cat, count in top_categories.items()
    )

    hotspot_df = summary.get("ward_hotspots", pd.DataFrame())
    hotspot_lines = "\n".join(
        f"| {r.ward} | {r.complaints} | {r.avg_urgency:.2f} | {r.negative_pct:.1f}% | {r.critical_p1} | {r.top_category} |"
        for r in hotspot_df.head(6).itertuples()
    ) if not hotspot_df.empty else "| N/A | 0 | 0 | 0% | 0 | N/A |"

    dept_df = summary.get("department_workload", pd.DataFrame())
    dept_lines = "\n".join(
        f"| {r.department} | {r.total} | {r.p1_critical} | {r.p2_high} | {r.avg_urgency:.2f} |"
        for r in dept_df.head(6).itertuples()
    ) if not dept_df.empty else "| N/A | 0 | 0 | 0 | 0 |"

    urgent_df = summary["top_urgent_issues"].head(6)
    urgent_lines = "\n".join(
        f"- **[{r.priority}] #{r.feedback_id} · {r.ward} · {r.category}** ({r.department}, SLA `{r.sla_target}`): {r.feedback_text}"
        for r in urgent_df.itertuples()
    )

    top_ward = hotspot_df.iloc[0]["ward"] if not hotspot_df.empty else "N/A"
    neg_pct = (summary["negative_feedback_count"] / max(summary["total_feedback"], 1)) * 100
    pos_pct = (summary["positive_feedback_count"] / max(summary["total_feedback"], 1)) * 100

    return f"""# {city_name} — Public Feedback Executive Report

## Executive overview

- **Total citizen feedback processed:** {summary['total_feedback']:,}
- **Top issue category:** {summary['most_common_category']}
- **Highest-risk ward hotspot:** {top_ward}
- **Sentiment mix:** {neg_pct:.1f}% Negative · {pos_pct:.1f}% Positive · {summary['neutral_feedback_count']} Neutral
- **SLA escalations:** **{summary['critical_count']}** P1 Critical (4–12 hrs) · **{summary['high_priority_count']}** P1+P2 High-priority
- **Recurring / duplicate-cluster entries:** {summary['duplicate_issue_count']}
- **Average urgency:** {summary['average_urgency']} / 5.0

## Category breakdown

| Category | Count | Share |
| --- | ---: | ---: |
{cat_lines}

## Ward hotspot ranking

| Ward | Entries | Avg Urgency | Negative % | P1 Critical | Primary Issue |
| --- | ---: | ---: | ---: | ---: | --- |
{hotspot_lines}

## Department workload

| Department | Total | P1 Critical | P2 High | Avg Urgency |
| --- | ---: | ---: | ---: | ---: |
{dept_lines}

## Highest-priority escalations

{urgent_lines}

## Recommended 7-day action plan

1. **Immediate (4–12 hrs):** Dispatch field teams to all **{summary['critical_count']}** P1 Critical complaints (especially in **{top_ward}**).
2. **Short term (24–72 hrs):** Audit recurring duplicate clusters ({summary['duplicate_issue_count']} entries) to consolidate field work orders instead of dispatching repeat tickets.
3. **Department coordination:** Prioritize **{summary['most_common_category']}** backlog while tracking SLA compliance across all wards.
4. **Citizen trust:** Publish automated status updates for pending grievances to reduce repeat escalations and improve satisfaction.
"""


def generate_live_llm_briefing(
    prompt: str,
    *,
    provider: str,
    api_key: str,
    model: str | None = None,
) -> tuple[bool, str]:
    """Call Google Gemini or OpenAI REST API using a user-supplied BYOK key.

    Returns ``(success, text_or_error_message)``. Keys are used only in memory
    for this request and are never stored or logged.
    """
    clean_key = (api_key or "").strip()
    if not clean_key:
        return False, "Please provide an API key to generate a live LLM briefing."

    try:
        if provider == "Google Gemini":
            model_name = model or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            resp = requests.post(
                url,
                params={"key": clean_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                return False, f"Gemini API returned HTTP {resp.status_code}: {resp.text[:250]}"
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                return False, "Gemini returned no candidates."
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            return (True, text) if text else (False, "Gemini returned an empty response.")

        if provider == "OpenAI":
            model_name = model or "gpt-4o-mini"
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {clean_key}"},
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "You are a concise, data-driven urban governance analyst."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            if resp.status_code != 200:
                return False, f"OpenAI API returned HTTP {resp.status_code}: {resp.text[:250]}"
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            return True, text

        return False, f"Unsupported LLM provider: {provider}"
    except requests.Timeout:
        return False, f"{provider} request timed out after {REQUEST_TIMEOUT_SECONDS}s."
    except requests.RequestException as exc:
        return False, f"Network error calling {provider}: {exc}"
    except (KeyError, IndexError, ValueError) as exc:
        return False, f"Could not parse {provider} response: {exc}"
