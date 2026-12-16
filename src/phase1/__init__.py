from . import ain, git, lez, ntu, nyb

LANG_MODULES = {
    "ain": ain,
    "git": git,
    "lez": lez,
    "ntu": ntu,
    "nyb": nyb,
}

PHASE1_CONFIGS = [mod.CONFIG for mod in LANG_MODULES.values()]
