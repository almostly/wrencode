"""Small, pure record-processing tools for the optional Strands adapter.

Install wrencode[strands]. Keep this trusted file outside agent workspaces.
These functions process supplied JSON records and perform no file or network I/O.
"""

from strands import tool


@tool
def select_records(records: list[dict], field: str, value: str) -> list[dict]:
    """Select records whose named field exactly equals the supplied string.

    Args:
        records: JSON records to inspect.
        field: Top-level field name to compare.
        value: Exact string value to match; no coercion or nested lookup.
    """
    return [record for record in records if record.get(field) == value]


@tool
def count_records(records: list[dict]) -> int:
    """Count the supplied records without interpreting their meaning.

    Args:
        records: JSON records to count.
    """
    return len(records)
