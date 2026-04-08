from pathlib import Path

import pandas as pd

from src.analyze import analyze_feedback, summarize_dataframe
from src.llm_layer import build_llm_prompt, generate_markdown_report


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "public_feedback_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    analyzed_df = analyze_feedback(df)
    summary = summarize_dataframe(analyzed_df)

    analyzed_df.to_csv(OUTPUT_DIR / "analyzed_feedback.csv", index=False)
    (OUTPUT_DIR / "city_report.md").write_text(
        generate_markdown_report(analyzed_df, summary),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "llm_prompt.txt").write_text(
        build_llm_prompt(analyzed_df, city_name="Demo Smart City"),
        encoding="utf-8",
    )

    print("Analysis complete.")
    print(f"Saved analyzed dataset to: {OUTPUT_DIR / 'analyzed_feedback.csv'}")
    print(f"Saved city report to: {OUTPUT_DIR / 'city_report.md'}")
    print(f"Saved LLM prompt to: {OUTPUT_DIR / 'llm_prompt.txt'}")


if __name__ == "__main__":
    main()
