# OVOS plugin

<!-- agent-hint
covers: how to use the extractor as a keyword extractor plugin in OpenVoiceOS
source: crf_query_xtract/opm.py, pyproject.toml
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/opm.md
see: training.md
-->

The package registers a keyword extractor for [OVOS Plugin Manager](https://github.com/OpenVoiceOS/ovos-plugin-manager).
Its entry point is `ovos-crf-brill-keyword-extractor` in the `opm.keywords` group.
The class is `CRFKeywordExtractor`. `CRFBrillKeywordExtractor` is another name of the same class.
The word `brill` in the names is historical: the model has no Brill tagger.

## Example

The plugin needs `ovos-plugin-manager`, which the package does not install.
The first extraction in a language [downloads the model](quickstart.md#where-the-models-come-from), so it needs network access.

```bash
uv pip install --prerelease=allow crf_query_xtract ovos-plugin-manager
```

```python
from crf_query_xtract.opm import CRFBrillKeywordExtractor

plugin = CRFBrillKeywordExtractor()
print(sorted(plugin.supported_langs))
print({term: round(p, 2) for term, p in plugin.extract("who invented the telephone", "en-US").items()})
print(plugin.extract("set the volume to fifty", "en-US"))
```

```text
['ca', 'da', 'de', 'en', 'es', 'eu', 'fr', 'gl', 'it', 'nl', 'pt']
{'telephone': 0.88}
{}
```

## Methods

| Method | Result |
| :--- | :--- |
| `extract(text, lang=None)` | `{term: probability}`, or `{}` when there is no term. The probability is that of the label path, see [API](api.md). |
| `get_extractor(lang=None)` | The extractor for the language. The plugin keeps one for each language, so `en-US` and `en-GB` share it. |
| `supported_langs` | The set of base language codes. |

With no `lang`, the plugin uses the `lang` key of its own configuration, `CRFBrillKeywordExtractor({"lang": "pt-PT"})`.
Without that key, it uses the language of the active OVOS session. A language outside the set raises `ValueError`.

---
[← API](api.md) · [Home](index.md) · [Training →](training.md)
