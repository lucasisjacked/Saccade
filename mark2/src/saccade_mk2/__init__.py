"""Saccade Mark II: a fast simulator for networks of leaky integrate-and-fire neurons."""
from .network import Network, Population, Projection, SpikeMonitor, StateMonitor, binomial_samples, random_pairs

__all__ = ["Network", "Population", "Projection", "SpikeMonitor", "StateMonitor", "random_pairs"]
__version__ = "0.1.0"
