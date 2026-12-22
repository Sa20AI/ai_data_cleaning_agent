from __future__ import annotations
import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

from src.connectors import load_source, save_outputs
from src.agent import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Multi-agent AI data cleaning pipeline")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    load_dotenv()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    df = load_source(config["source"])
    result = run_pipeline(df, config)

    cleaned = result.get("cleaned_df", df)
    outputs = save_outputs(
        cleaned,
        result.get("report", {}),
        config.get("output_dir", "data/cleaned"),
        config.get("table_name", "cleaned_data")
    )
    print(json.dumps({
        "status": result.get("status"),
        "outputs": outputs,
        "validation": result.get("validation")
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
