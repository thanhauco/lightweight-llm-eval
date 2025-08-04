from .base import Metric
from ..core.registry import METRICS
import ast
import traceback

@METRICS.register("python_syntax_check")
class PythonSyntaxCheck(Metric):
    """Checks if the prediction is valid Python syntax."""
    
    @property
    def name(self) -> str:
        return "python_syntax_valid"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        try:
            # Extract code from markdown if present
            code = self._extract_code(prediction)
            ast.parse(code)
            return 1.0
        except SyntaxError:
            return 0.0

    def _extract_code(self, text: str) -> str:
        if "```python" in text:
            parts = text.split("```python")
            return parts[1].split("```")[0].strip()
        elif "```" in text:
            parts = text.split("```")
            return parts[1].split("```")[0].strip()
        return text.strip()

@METRICS.register("code_execution")
class CodeExecution(Metric):
    """Executes the code and checks against a test suite or expected output."""
    
    def __init__(self, timeout: int = 5):
        self.timeout = timeout

    @property
    def name(self) -> str:
        return "code_execution_pass"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        """
        Note: Executing arbitrary code is DANGEROUS. 
        In a production eval framework, this should run in a sandbox (Docker/gVisor).
        For this lightweight version, we implement a basic 'try-except' block.
        """
        code = self._extract_code(prediction)
        try:
            # Very basic check: does it run without error?
            # In a real scenario, we would run 'reference' as the test suite.
            exec_globals = {}
            exec(code, exec_globals)
            return 1.0
        except Exception:
            # traceback.print_exc()
            return 0.0

    def _extract_code(self, text: str) -> str:
        if "```python" in text:
            parts = text.split("```python")
            return parts[1].split("```")[0].strip()
        elif "```" in text:
            parts = text.split("```")
            return parts[1].split("```")[0].strip()
        return text.strip()
