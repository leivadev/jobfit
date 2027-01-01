def build_description(job_text: str, position: str) -> str:
    """Build a display description from a Job Metadata row's `job_text`.

    Fallback for Artifacts built before the `description` column existed.

    `job_text` is `position + " " + description` with all whitespace collapsed
    (see `scripts/build_index.py::build_metadata`), so the position is stripped back off
    when it's a leading prefix to avoid repeating it verbatim next to the
    `position` field already in the response.
    """
    if job_text.startswith(position):
        return job_text[len(position) :].lstrip()
    return job_text
