from typing import Dict, Type, Any, Callable
import logging

logger = logging.getLogger(__name__)

class Registry:
    """A simple registry for managing plugins (loaders, providers, metrics)."""
    
    def __init__(self, name: str):
        self.name = name
        self._registry: Dict[str, Type] = {}

    def register(self, key: str):
        def decorator(cls: Type):
            self._registry[key] = cls
            return cls
        return decorator

    def get(self, key: str) -> Type:
        if key not in self._registry:
            raise ValueError(f"'{key}' not found in {self.name} registry. Available: {list(self._registry.keys())}")
        return self._registry[key]

    def list(self) -> list:
        """List all registered keys."""
        return list(self._registry.keys())

    def create(self, key: str, **kwargs) -> Any:
        cls = self.get(key)
        try:
            return cls(**kwargs)
        except Exception as e:
            logger.error(f"Error creating '{key}' from {self.name} registry: {e}")
            raise

# Global registries
LOADERS = Registry("Loaders")
PROVIDERS = Registry("Providers")
METRICS = Registry("Metrics")
REPORTERS = Registry("Reporters")
