"""Export the PedCP90 U2-OS training collections with fixed datasplit and of Hugging Face standard parquet format."""

import argparse
from pathlib import Path

from utils.pedcp_data_integration.artifacts import selected_artifacts
from utils.project_config import load_project_config

from .export import export_density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Project YAML")
    parser.add_argument("--output", type=Path, help="Parent directory for the five density folders")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = args.output or config.large_output_root / "pedcp90-train"
    for source in selected_artifacts(config, cohort="training").values():
        export_density(source, output)


if __name__ == "__main__":
    main()
