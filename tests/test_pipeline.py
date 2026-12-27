"""Automated tests for multilingual civic NLP, routing, LLM layer, CLI, and Streamlit UI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.analyze import (
    analyze_feedback,
    analyze_single_feedback,
    detect_duplicate_clusters,
    infer_category,
    route_department,
    sla_priority,
    summarize_dataframe,
)
from src.llm_layer import build_llm_prompt, generate_live_llm_briefing, generate_markdown_report
from src.preprocess import detect_language, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = PROJECT_ROOT / "data" / "public_feedback_sample.csv"


def test_negation_fixes_cannot_play_safely_bug() -> None:
    res = analyze_single_feedback(
        "The public park is dirty and benches are broken. Children cannot play safely."
    )
    assert res["sentiment"] == "Negative"
    assert res["sentiment_score"] < -0.2
    assert res["category"] == "Parks & Public Spaces"


def test_drainage_overflow_onto_street_not_misrouted_to_electricity() -> None:
    cat = infer_category("Drainage is blocked and dirty water is overflowing onto the street after rain.")
    assert cat == "Sanitation"
    assert route_department(cat) == "Solid Waste & Sanitation Dept"


def test_street_light_routes_to_electricity() -> None:
    cat = infer_category("Street lights are not working on MG Road and the area feels unsafe at night.")
    assert cat == "Electricity"
    assert route_department(cat) == "Power & Street Lighting Dept"


def test_hinglish_and_hindi_devanagari_support() -> None:
    hinglish = analyze_single_feedback("Subah se paani nahi aa raha hai aur pipeline leakage se bahut pareshani hai.")
    assert hinglish["language"] == "Hinglish"
    assert hinglish["category"] == "Water Supply"
    assert hinglish["sentiment"] == "Negative"
    assert hinglish["urgency"] >= 3

    hindi = analyze_single_feedback("बाजार के पास तीन दिन से कचरा नहीं उठाया गया है और बहुत बदबू आ रही है।")
    assert hindi["language"] == "Hindi"
    assert hindi["category"] == "Sanitation"
    assert hindi["sentiment"] == "Negative"
    assert "कचरा" in preprocess_text("बाजार के पास कचरा है")


def test_detect_language_english() -> None:
    assert detect_language("Huge pothole on the main road causing traffic jams.") == "English"


def test_positive_praise_scores_positive_low_urgency() -> None:
    res = analyze_single_feedback("Street sweeping has improved a lot this month. Good job by the sanitation team!")
    assert res["sentiment"] == "Positive"
    assert res["sentiment_score"] > 0.2
    assert res["urgency"] == 1
    assert res["priority"].startswith("P4")


def test_sla_priority_tiers() -> None:
    assert sla_priority(5)[0] == "P1 · Critical"
    assert sla_priority(4)[0] == "P2 · High"
    assert sla_priority(3)[0] == "P3 · Medium"
    assert sla_priority(1)[0].startswith("P4")


def test_duplicate_cluster_detection() -> None:
    df = pd.DataFrame(
        {
            "feedback_id": [1, 2, 3],
            "category": ["Sanitation", "Sanitation", "Roads"],
            "feedback_text": [
                "Garbage has not been collected near market area and smell is unbearable.",
                "Garbage has not been collected near the market area, smell is unbearable!",
                "Smooth resurfacing completed on Ring Road last week.",
            ],
        }
    )
    clusters = detect_duplicate_clusters(df)
    assert clusters.iloc[0] == clusters.iloc[1] != ""
    assert clusters.iloc[2] == ""


def test_full_pipeline_on_sample_dataset() -> None:
    raw = pd.read_csv(SAMPLE_CSV, encoding="utf-8-sig")
    assert len(raw) >= 100
    analyzed = analyze_feedback(raw)
    summary = summarize_dataframe(analyzed)

    assert len(analyzed) == len(raw)
    assert set(["English", "Hinglish", "Hindi"]).issubset(set(analyzed["language"].unique()))
    assert summary["critical_count"] >= 1
    assert summary["duplicate_issue_count"] >= 1
    assert not summary["ward_hotspots"].empty
    assert not summary["department_workload"].empty

    md = generate_markdown_report(analyzed, summary, city_name="Indore Smart City")
    prompt = build_llm_prompt(analyzed, summary, city_name="Indore Smart City")
    assert "Indore Smart City" in md
    assert "Ward hotspot ranking" in md
    assert "Municipal Commissioner of Indore Smart City" in prompt


def test_missing_feedback_text_column_raises() -> None:
    with pytest.raises(ValueError, match="feedback_text"):
        analyze_feedback(pd.DataFrame({"ward": ["Ward 1"]}))


def test_live_llm_briefing_mocked_gemini_and_openai() -> None:
    mock_gemini = MagicMock(status_code=200)
    mock_gemini.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Executive summary from Gemini."}]}}]
    }
    with patch("src.llm_layer.requests.post", return_value=mock_gemini):
        ok, text = generate_live_llm_briefing("prompt", provider="Google Gemini", api_key="test-key")
    assert ok and "Gemini" in text

    mock_openai = MagicMock(status_code=200)
    mock_openai.json.return_value = {
        "choices": [{"message": {"content": "Executive summary from OpenAI."}}]
    }
    with patch("src.llm_layer.requests.post", return_value=mock_openai):
        ok, text = generate_live_llm_briefing("prompt", provider="OpenAI", api_key="test-key")
    assert ok and "OpenAI" in text

    ok, err = generate_live_llm_briefing("prompt", provider="OpenAI", api_key="")
    assert not ok and "API key" in err


def test_streamlit_app_renders_all_views_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Smart city public feedback analyzer" in t.value for t in at.title)

    # Analyze complaint view
    at.segmented_control(key="active_view").set_value("Analyze complaint").run()
    assert not at.exception
    assert any("Analyze a single citizen complaint" in s.value for s in at.subheader)
    # Test negation preset directly
    at.button(key="sample_fb_Negation check (EN)").click().run()
    assert not at.exception
    assert any(m.value == "Parks & Public Spaces" for m in at.metric)
    assert any(float(m.value) < 0 for m in at.metric if m.label == "Sentiment score")

    # Bulk CSV scan view
    at.segmented_control(key="active_view").set_value("Bulk CSV scan").run()
    assert not at.exception
    assert any("Bulk complaint analysis" in s.value for s in at.subheader)

    # Executive report view
    at.segmented_control(key="active_view").set_value("Executive report").run()
    assert not at.exception
    assert any("Executive briefing" in s.value for s in at.subheader)
