"""Saccade Myriad: networks described by equations, compiled to C and run."""
from .connectome import Connectome
from .equations import ModelError
from .network import Network

__all__ = ["Network", "Connectome", "ModelError"]
__version__ = "0.1.0"
