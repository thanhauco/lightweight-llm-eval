from abc import ABC, abstractmethod
from typing import Iterator, Optional
from ..core.types import EvalSample

class DataLoader(ABC):
    """Abstract base class for data loaders."""
    
    @abstractmethod
    def load(self) -> Iterator[EvalSample]:
        """Load and yield evaluation samples."""
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of samples."""
        pass
