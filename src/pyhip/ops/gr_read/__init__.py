"""Qwen3.8/Qwen4 BF16 GR read with shared packing and exact-row decode."""

from .flydsl import gr_read, prepare_weights

__all__ = ['gr_read', 'prepare_weights']
