import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from build_index import build_metadata

# Source shape: CRLF, blank-line paragraph gaps, bulleted lines, stray spacing.
RAW_DESCRIPTION = (
    "*About us*\r\n\r\n\r\n"
    "We build   products for clients worldwide, and we have done so for a decade.\r\n"
    "Про компанію\r\n"
    " \r\n"
    "Requirements:\r\n"
    "- Three years of Python.\t\r\n"
    "- Experience running services in production, ideally on a public cloud.\r\n"
    "We offer remote work, flexible hours and a budget for conferences."
)


def _raw_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["job-b", "job-a"],
            "Position": ["Python Developer", "QA Engineer"],
            "Company Name": ["Acme", "Globex"],
            "Exp Years": ["2y", "1y"],
            "Primary Keyword": ["Python", "QA"],
            "Long Description": [RAW_DESCRIPTION, RAW_DESCRIPTION],
        }
    )


def test_build_metadata_keeps_description_paragraphs_and_lines():
    description = build_metadata(_raw_rows())["description"].iloc[0]

    assert description == (
        "About us\n\n"
        "We build products for clients worldwide, and we have done so for a decade."
        "\n\n"
        "Requirements:\n"
        "Three years of Python.\n"
        "Experience running services in production, ideally on a public cloud.\n"
        "We offer remote work, flexible hours and a budget for conferences."
    )


def test_build_metadata_leaves_job_text_single_line_and_row_order_unchanged():
    metadata = build_metadata(_raw_rows())

    assert metadata["id"].tolist() == ["job-b", "job-a"]
    assert metadata["job_text"].iloc[0] == (
        "Python Developer About us We build products for clients worldwide, and we "
        "have done so for a decade. Requirements: Three years of Python. Experience "
        "running services in production, ideally on a public cloud. We offer remote "
        "work, flexible hours and a budget for conferences."
    )
