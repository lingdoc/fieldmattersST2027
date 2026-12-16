from . import sah, sgh

LANG_MODULES = {
    "sah": sah,
    "sgh": sgh,
}

SURPRISE_CONFIGS = [mod.CONFIG for mod in LANG_MODULES.values()]
