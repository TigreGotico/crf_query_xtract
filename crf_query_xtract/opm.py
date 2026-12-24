from typing import Dict, Optional, Set

from ovos_plugin_manager.templates.keywords import KeywordExtractor

from crf_query_xtract import SearchtermExtractorCRF


class CRFKeywordExtractor(KeywordExtractor):

    def __init__(self, config=None):
        super().__init__(config)
        self._xtractors: Dict[str, SearchtermExtractorCRF] = {}

    @property
    def supported_langs(self) -> Set[str]:
        return {"ca", "da", "de", "en", "es", "eu", "fr", "gl", "it", "nl", "pt"}

    def get_extractor(self, lang: Optional[str] = None) -> SearchtermExtractorCRF:
        lang = lang or self.lang
        base = lang.split("-")[0].lower()
        if base not in self.supported_langs:
            raise ValueError(f"Unsupported language: {lang}")
        if base not in self._xtractors:
            self._xtractors[base] = SearchtermExtractorCRF.from_pretrained(base)
        return self._xtractors[base]

    def extract(self, text: str, lang: Optional[str] = None) -> Dict[str, float]:
        term, probability = self.get_extractor(lang).extract_with_probability(text)
        if term:
            return {term: probability}
        return {}


#: The name that the entry point and existing imports use. The model has no Brill tagger.
CRFBrillKeywordExtractor = CRFKeywordExtractor
