from abc import ABC, abstractmethod

from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.wrapper import EnvWrapper


class Sampler[TSample](ABC):
    """Abstract base class for samplers."""

    @abstractmethod
    def sample(self) -> TSample:
        """Return a random sample."""
        pass


class SampleBatcher[TSample, TJaxSample](ABC):
    """Abstract base class for sample batching functions."""

    @staticmethod
    @abstractmethod
    def batch(samples: list[TSample], env: Environment | EnvWrapper) -> TJaxSample:
        """Batch a list of samples into a JAX-compatible format."""
        pass
