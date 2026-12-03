"""Radar antenna models and tools for evaluating their radiation patterns."""

import importlib.util
import types as _t
from typing import NoReturn

from .version import __version__

# Modules
if importlib.util.find_spec("matplotlib") is not None:
    from . import plotting
else:

    class _MissingModule(_t.ModuleType):
        def __getattr__(self, name: str) -> NoReturn:
            raise ImportError(
                "The optional dependency `matplotlib` for 'plotting' module is missing.\n"
                "Install it with `pip install pyant[plotting]` or `pip install matplotlib`."
            )

    plotting = _MissingModule("plotting")

from . import beams, models, statistics, types

# from . import clib
from .beam import Beam
