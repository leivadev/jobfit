from backend.api.descriptions import build_description


def test_build_description_strips_leading_position():
    job_text = "Backend Developer We are looking for a strong engineer."

    description = build_description(job_text, "Backend Developer")

    assert description == "We are looking for a strong engineer."


def test_build_description_keeps_full_text_when_position_not_a_prefix():
    job_text = "Some job text that does not start with the position."

    description = build_description(job_text, "Backend Developer")

    assert description == job_text


def test_build_description_does_not_truncate_long_text():
    long_text = " ".join(["word"] * 1000)

    description = build_description(
        f"Backend Developer {long_text}", "Backend Developer"
    )

    assert description == long_text
