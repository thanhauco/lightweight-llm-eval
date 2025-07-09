from typing import Iterator, List, Optional, Any
from .base import DataLoader
from ..core.types import EvalSample
from ..core.registry import LOADERS

@LOADERS.register("hf")
@LOADERS.register("huggingface")
class HuggingFaceLoader(DataLoader):
    """Loader for HuggingFace datasets."""
    
    def __init__(
        self, 
        path: str, 
        name: Optional[str] = None,
        split: str = "test",
        input_field: str = "prompt", 
        output_field: str = "completion",
        limit: Optional[int] = None,
        **kwargs
    ):
        from datasets import load_dataset
        self.dataset = load_dataset(path, name, split=split, **kwargs)
        self.input_field = input_field
        self.output_field = output_field
        self.limit = limit
        self._samples: List[EvalSample] = []
        self._loaded = False

    def _load_all(self):
        if self._loaded:
            return
            
        samples = []
        data_subset = self.dataset
        if self.limit:
            data_subset = self.dataset.select(range(min(len(self.dataset), self.limit)))
            
        for item in data_subset:
            samples.append(self._parse_item(item))
            
        self._samples = samples
        self._loaded = True

    def _parse_item(self, item: dict) -> EvalSample:
        return EvalSample(
            input=item.get(self.input_field, ""),
            reference=item.get(self.output_field),
            metadata={k: v for k, v in item.items() if k not in [self.input_field, self.output_field]}
        )

    def load(self) -> Iterator[EvalSample]:
        self._load_all()
        yield from self._samples

    def __len__(self) -> int:
        return len(self.dataset) if not self.limit else min(len(self.dataset), self.limit)
