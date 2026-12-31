"""Every language both models know: the name Hy-MT3 is asked for, and OmniVoice's id. Codes are Cortex Desktop's."""
LANGS = {
    "af": ("Afrikaans", "af"), "sq": ("Albanian", "sq"), "am": ("Amharic", "am"), "ar": ("Arabic", "arb"),
    "hy": ("Armenian", "hy"), "az": ("Azerbaijani", "az"), "eu": ("Basque", "eu"), "be": ("Belarusian", "be"),
    "bn": ("Bengali", "bn"), "bg": ("Bulgarian", "bg"), "my": ("Burmese", "my"), "ca": ("Catalan", "ca"),
    "zh-Hans": ("Chinese", "zh"), "zh-Hant": ("Traditional Chinese", "zh"), "hr": ("Croatian", "hr"),
    "cs": ("Czech", "cs"), "da": ("Danish", "da"), "nl": ("Dutch", "nl"), "en": ("English", "en"),
    "et": ("Estonian", "et"), "fil": ("Filipino", "fil"), "fi": ("Finnish", "fi"), "fr": ("French", "fr"),
    "gl": ("Galician", "gl"), "ka": ("Georgian", "ka"), "de": ("German", "de"), "el": ("Greek", "el"),
    "gu": ("Gujarati", "gu"), "he": ("Hebrew", "he"), "hi": ("Hindi", "hi"), "hu": ("Hungarian", "hu"),
    "is": ("Icelandic", "is"), "id": ("Indonesian", "id"), "it": ("Italian", "it"), "ja": ("Japanese", "ja"),
    "jv": ("Javanese", "jv"), "kn": ("Kannada", "kn"), "kk": ("Cyrillic Kazakh", "kk"), "km": ("Khmer", "km"),
    "ko": ("Korean", "ko"), "lo": ("Lao", "lo"), "lv": ("Latvian", "lv"), "lt": ("Lithuanian", "lt"),
    "mk": ("Macedonian", "mk"), "ms": ("Malay", "ms"), "ml": ("Malayalam", "ml"), "mr": ("Marathi", "mr"),
    "mn": ("Cyrillic Mongolian", "mn"), "ne": ("Nepali", "npi"), "nb": ("Norwegian", "nb"), "fa": ("Persian", "fa"),
    "pl": ("Polish", "pl"), "pt-BR": ("Brazilian Portuguese", "pt"), "pt-PT": ("European Portuguese", "pt"),
    "pa": ("Punjabi", "pa"), "ro": ("Romanian", "ro"), "ru": ("Russian", "ru"), "sr": ("Serbian", "sr"),
    "sd": ("Sindhi", "sd"), "si": ("Sinhala", "si"), "sk": ("Slovak", "sk"), "sl": ("Slovenian", "sl"),
    "es": ("Spanish", "es"), "sw": ("Swahili", "sw"), "sv": ("Swedish", "sv"), "ta": ("Tamil", "ta"),
    "te": ("Telugu", "te"), "th": ("Thai", "th"), "tr": ("Turkish", "tr"), "uk": ("Ukrainian", "uk"),
    "ur": ("Urdu", "ur"), "uz": ("Uzbek", "uz"), "vi": ("Vietnamese", "vi"),
}

# OmniVoice built-in voice-design accents (_INSTRUCT_VALID_EN). "" = clone his own voice; "native" = native accent for the
# target language without English reference bleed; named accents = OmniVoice voice design ("male, <accent> accent").
ACCENTS = {
    "": None,
    "native": "male",
    "british": "male, british accent",
    "australian": "male, australian accent",
    "russian": "male, russian accent",
    "indian": "male, indian accent",
    "japanese": "male, japanese accent",
    "korean": "male, korean accent",
    "chinese": "male, chinese accent",
    "portuguese": "male, portuguese accent",
    "canadian": "male, canadian accent",
    "american": "male, american accent",
}
