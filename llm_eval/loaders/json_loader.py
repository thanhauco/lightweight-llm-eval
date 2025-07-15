import json
from typing import Iterator, List, Optional
from .base import DataLoader
from ..core.types import EvalSample
from ..core.registry import LOADERS

@LOADERS.register("json")
@LOADERS.register("jsonl")
class JsonLoader(DataLoader):
    """Loader for JSON and JSONL files."""
    
    def __init__(
        self, 
        path: str, 
        input_field: str = "input", 
        output_field: str = "output",
        limit: Optional[int] = None
    ):
        self.path = path
        self.input_field = input_field
        self.output_field = output_field
        self.limit = limit
        self._samples: List[EvalSample] = []
        self._loaded = False

    def _load_all(self):
        if self._loaded:
            return
            
        samples = []
        with open(self.path, "r") as f:
            if self.path.endswith(".jsonl"):
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    samples.append(self._parse_item(data))
            else:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        samples.append(self._parse_item(item))
                else:
                    samples.append(self._parse_item(data))
        
        if self.limit:
            samples = samples[:self.limit]
            
        self._samples = samples
        self._loaded = True

    def _parse_item(self, item: dict) -> EvalSample:
        messages = None
        if "messages" in item:
            from ..core.types import Message
            messages = [Message(**m) for m in item["messages"]]
            
        return EvalSample(
            input=item.get(self.input_field, ""),
            messages=messages,
            reference=item.get(self.output_field),
            metadata={k: v for k, v in item.items() if k not in [self.input_field, self.output_field, "messages"]}
        )

    def load(self) -> Iterator[EvalSample]:
        self._load_all()
        yield from self._samples

    def __len__(self) -> int:
        self._load_all()
        return len(self._samples)
