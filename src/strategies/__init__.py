"""Strategies package"""
from .ma_crossover import MACrossover
from .ema_pullback import EMAPullback
from .breakout import Breakout
from .donchian import DonchianBreakout

__all__ = ['MACrossover', 'EMAPullback', 'Breakout', 'DonchianBreakout']
