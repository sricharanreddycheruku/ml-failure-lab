"""Shared input validation for delimited CSV readers."""


def validate_delimiter(delimiter: str) -> str:
    """Require one character distinct from quoting and line endings."""
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in ('"', "\r", "\n"):
        raise ValueError("delimiter must be a single character, not a double quote or newline.")
    return delimiter
