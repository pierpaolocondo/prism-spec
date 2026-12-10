"""Experimental solver: bounded LM needs further validation.

These implementations are retained for development and explicit experiments;
SciPy and Sherpa remain the supported numerical fitting paths.
"""
from .lmfit import LMFitter

__all__ = ['LMFitter']
