# Smart City Public Feedback Analysis System

[![CI](https://github.com/AbhishekPatel9305/Public-Feedback-Analysis-System-for-Smart-Cities-Using-Deep-NLP-and-LLMs-/actions/workflows/ci.yml/badge.svg)](https://github.com/AbhishekPatel9305/Public-Feedback-Analysis-System-for-Smart-Cities-Using-Deep-NLP-and-LLMs-/actions/workflows/ci.yml)
[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://public-feedback-analysis-system-for-smart-co74qyjmthl4hehefmzc.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-16A34A)](LICENSE)

A practical civic-tech NLP & LLM platform that turns unstructured citizen complaints and suggestions in **English, Hinglish, and Hindi (Devanagari)** into **department-routed SLA priorities**, **ward hotspot analytics**, **recurring duplicate clusters**, and **executive municipal briefings**.

**[Launch Live Command Center →](https://public-feedback-analysis-system-for-smart-co74qyjmthl4hehefmzc.streamlit.app/)**

---

## Key capabilities

- **Smart City Command Center (`app.py`):** Interactive KPI strip, ward/category/sentiment/language filters, category & sentiment ECharts, 30-day daily trend chart, ward hotspot ranking, department workload table, and near-duplicate complaint cluster alerts.
- **Single-complaint live triage:** Paste any complaint (English, Hinglish, or Hindi) to get instant category + confidence, routed municipal department, SLA priority (`P1 · Critical` 4–12h to `P4 · Routine` 7d), negation-aware sentiment score, urgency (1–5), and exact matched explanation signals.
- **Bulk CSV moderation & export:** Upload any grievance CSV (`feedback_text` required; `feedback_id`, `date`, `ward`, `source` optional), filter by SLA tier or duplicates, and download `analyzed_feedback.csv`.
- **Executive Report & LLM Layer:**
  - Instant **offline Markdown executive report** (`city_report.md`) with zero API keys.
  - Copyable **LLM-ready prompt** (`llm_prompt.txt`).
  - Optional **Live LLM Briefing (BYOK)** supporting **Google Gemini** (`gemini-2.5-flash`) or **OpenAI** (`gpt-4o-mini`) via direct REST APIs (keys stay strictly in memory).
- **CLI Pipeline (`main.py`):** Scriptable batch processing for automated municipal workflows.

## Key NLP engineering fixes

1. **Negation-aware sentiment scoring:** Fixes naive bag-of-words errors (e.g., *"Children cannot play safely"* is now accurately scored **Negative** instead of counting `"safely"` as positive).
2. **Multilingual civic support:** Preserves Devanagari Unicode (`\u0900-\u097F`) and adds weighted English, Hinglish (`paani`, `kachra`, `bijli`, `sadak`, `shikayat`), and Hindi (`पानी`, `कचरा`, `बिजली`, `सड़क`, `शिकायत`) lexicons.
3. **Eliminated false-positive category collisions:** Removed standalone `"street"` from `Electricity` so drainage complaints (*"overflowing onto the street"*) route cleanly to `Sanitation` while `"street light"` routes to `Electricity`.
4. **Duplicate complaint clustering:** Uses TF-IDF cosine similarity (`>= 0.48`) within categories to flag recurring incidents so teams can consolidate field dispatches.

## Quick start

```bash
pip install -r requirements.txt

# 1. Launch the interactive Command Center
streamlit run app.py

# 2. Run the CLI batch pipeline
python main.py --input data/public_feedback_sample.csv --output-dir outputs --city-name "Indore Smart City"

# 3. Run the automated test suite
pytest -v
```

## Sample dataset

`data/public_feedback_sample.csv` contains **160 synthetic civic feedback entries** across **8 wards**, **5 intake channels** (`Mobile App`, `Web Portal`, `Helpline`, `Social Media`, `WhatsApp Bot`), **30 days**, and **3 languages** (`English`, `Hinglish`, `Hindi`) — including intentional ward hotspots and near-duplicate clusters for demonstration.

## Repository structure

```text
.
├── app.py                           # Streamlit Command Center (4 views)
├── .streamlit/config.toml           # Dual light/dark civic-tech theme
├── data/
│   └── public_feedback_sample.csv   # 160-row multilingual synthetic dataset
├── src/
│   ├── __init__.py
│   ├── preprocess.py                # EN + Hinglish + Devanagari cleaner & language detector
│   ├── analyze.py                   # Sentiment, category, SLA routing, NMF & duplicate clusters
│   └── llm_layer.py                 # Offline report, LLM prompt & optional Gemini/OpenAI calls
├── tests/
│   └── test_pipeline.py             # Automated pytest suite + Streamlit AppTest
├── main.py                          # CLI batch pipeline
├── .gitignore
├── LICENSE                          # MIT License
└── requirements.txt
```

## Department & SLA routing rules

| Priority | Urgency Score | Target SLA | Example Triggers |
| --- | :---: | --- | --- |
| `P1 · Critical` | `5 / 5` | `4–12 hours` | Sewage overflow emergency, live wire, open manhole, fire/gas leak |
| `P2 · High` | `4 / 5` | `24 hours` | Contaminated water, faulty signal at hospital, harassment |
| `P3 · Medium` | `3 / 5` | `72 hours` | Street lights out, recurring garbage/potholes |
| `P4 · Routine` | `1–2 / 5` | `7 days` | General suggestions, park upkeep, positive feedback |

## License

MIT License — see [LICENSE](LICENSE).
