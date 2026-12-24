"""Example: the OVOS plugin, which returns {term: probability}.

Run::

    uv pip install ovos-plugin-manager
    python examples/06_opm_plugin.py
"""
from crf_query_xtract.opm import CRFKeywordExtractor


def main() -> None:
    plugin = CRFKeywordExtractor()
    print("supported langs:", sorted(plugin.supported_langs))
    for q in ["who invented the telephone", "set the volume to fifty"]:
        print(f"{q!r:38} -> {plugin.extract(q, 'en-US')}")


if __name__ == "__main__":
    main()
