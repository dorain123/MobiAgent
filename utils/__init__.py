"""
Utilities package.

Keep package-level exports lazy so lightweight imports such as
``utils.local_experience`` do not initialize OCR/Paddle/Torch stacks.
"""

from importlib import import_module


_LAZY_EXPORTS = {
    "OCREngine": ("utils.ocr_engine", "OCREngine"),
    "OCRResult": ("utils.ocr_engine", "OCRResult"),
    "OCRWord": ("utils.ocr_engine", "OCRWord"),
    "ocr_image": ("utils.ocr_engine", "ocr_image"),
    "IconDetector": ("utils.icon_detection", "IconDetector"),
    "IconPathResolver": ("utils.icon_detection", "IconPathResolver"),
    "IconDetectionService": ("utils.icon_detection", "IconDetectionService"),
    "OCRConfig": ("utils.config", "OCRConfig"),
    "IconDetectionConfig": ("utils.config", "IconDetectionConfig"),
    "ToolsConfig": ("utils.config", "ToolsConfig"),
    "ConfigManager": ("utils.config", "ConfigManager"),
    "WeightsManager": ("utils.weights_manager", "WeightsManager"),
    "ProcessedText": ("utils.advanced_ocr", "ProcessedText"),
    "AdvancedOCRProcessor": ("utils.advanced_ocr", "AdvancedOCRProcessor"),
    "get_advanced_ocr_processor": ("utils.advanced_ocr", "get_advanced_ocr_processor"),
    "extract_text_from_xml": ("utils.advanced_ocr", "extract_text_from_xml"),
    "create_frame_ocr_function": ("utils.advanced_ocr", "create_frame_ocr_function"),
    "create_frame_texts_function": ("utils.advanced_ocr", "create_frame_texts_function"),
    "create_standard_ocr_functions": ("utils.advanced_ocr", "create_standard_ocr_functions"),
    "extract_text_from_image": ("utils.advanced_ocr", "extract_text_from_image"),
    "match_text_in_frame": ("utils.advanced_ocr", "match_text_in_frame"),
    "process_frame_text": ("utils.advanced_ocr", "process_frame_text"),
    "smart_text_search": ("utils.advanced_ocr", "smart_text_search"),
    "Tools": ("utils.tools_unified", "Tools"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
