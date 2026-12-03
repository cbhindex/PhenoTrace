"""Datasets and the Lightning data module for PhenoTrace. License: GPL-3.0."""

from phenotrace.datasets.data_interface import DataInterface
from phenotrace.datasets.slide_data import SlideData

__all__ = ["DataInterface", "SlideData"]
