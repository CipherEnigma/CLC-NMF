from abc import ABC, abstractmethod


class BaseMethod(ABC):
    """Abstract base interface for all link prediction methods."""

    @abstractmethod
    def fit_predict(self, graph_data):
        """Fits model and returns predicted edge score matrix or matrices."""
        pass
