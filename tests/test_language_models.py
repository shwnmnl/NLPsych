import pytest

from nlpsych_web.language_models import parse_model_reference


@pytest.mark.parametrize(
    "reference",
    [
        "https://huggingface.co/BAAI/bge-small-en-v1.5",
        "https://huggingface.co/BAAI/bge-small-en-v1.5/",
        "https://huggingface.co/BAAI/bge-small-en-v1.5/tree/main",
        "huggingface.co/BAAI/bge-small-en-v1.5".join(["https://", ""]),
        "BAAI/bge-small-en-v1.5",
        "  BAAI/bge-small-en-v1.5?library=sentence-transformers  ",
    ],
)
def test_model_links_and_names_resolve_to_one_repository(reference):
    assert parse_model_reference(reference) == "BAAI/bge-small-en-v1.5"


def test_names_without_an_organisation_are_accepted_and_junk_is_refused():
    assert parse_model_reference("gpt2") == "gpt2"
    with pytest.raises(ValueError):
        parse_model_reference("not a model name!")
