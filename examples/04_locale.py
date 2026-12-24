"""Example: a locale code selects the model of its base language, and a text with no term.

Run::

    python examples/04_locale.py
"""
from crf_query_xtract import SearchtermExtractorCRF


def main() -> None:
    # The region is dropped: "pt-BR" loads the "pt" model.
    kx = SearchtermExtractorCRF.from_pretrained("pt-BR")
    print("resolved lang:", kx.lang)
    print("pt-BR ->", repr(kx.extract_keyword("quem inventou o telefone")))

    # When the model labels no token, the result is "". There is no fallback.
    en = SearchtermExtractorCRF.from_pretrained("en")
    print(repr(en.extract_keyword("set the volume to fifty")))


if __name__ == "__main__":
    main()
