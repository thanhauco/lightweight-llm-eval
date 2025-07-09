import csv
from typing import Iterator, List, Optional
from .base import DataLoader
from ..core.types import EvalSample
from ..core.registry import LOADERS

@LOADERS.register("csv")
class CsvLoader(DataLoader):
    """Loader for CSV files."""
    
    def __init__(
        self, 
        path: str, 
        input_field: str = "input", 
        output_field: str = "output",
        delimiter: str = ",",
        limit: Optional[int] = None
    ):
        self.path = path
        self.input_field = input_field
        self.output_field = output_field
        self.delimiter = delimiter
        self.limit = limit
        self._samples: List[EvalSample] = []
        self._loaded = False

    def _load_all(self):
        if self._loaded:
            return
            
        samples = []
        with open(self.path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            for i, row in enumerate(reader):
                if self.limit and i >= self.limit:
                    break
                samples.append(self._parse_row(row))
            
        self._samples = samples
        self._loaded = True

    def _parse_row(self, row: dict) -> EvalSample:
        return EvalSample(
            input=row.get(self.input_field, ""),
            reference=row.get(self.output_field),
            metadata={k: v for k, v in row.items() if k not in [self.input_field, self.output_field]}
        )

    def load(self) -> Iterator[EvalSample]:
        self._load_all()
        yield from self._samples

    def __len__(self) -> int:
        self._load_all()
        return len(self._samples)
