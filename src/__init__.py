"""Bionic-Brain-Hermes: 仿生知识大脑插件"""
from .knowledge_brain import search, auto_search, add_knowledge
from .bionic_brain import BionicBrain
from .dream_predictive import DreamConsolidation, PredictiveMemory

__version__ = "1.0.0"
__all__ = ["search", "auto_search", "add_knowledge", "BionicBrain"]
