"""Realistic double dummy: the trained correction of DD towards expert play, for use on single deals.

    from rdd import predict, per_lead, simulate
"""
from .api import predict, per_lead, simulate, engine   # noqa: F401
from .options import play_options                      # noqa: F401
from .deal import InputError                           # noqa: F401
