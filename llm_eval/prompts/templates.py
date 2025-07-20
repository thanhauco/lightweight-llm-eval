from typing import Dict, Any, Optional
from jinja2 import Template

class PromptTemplate:
    """Manages prompt templates with variable interpolation."""
    
    def __init__(self, template_str: str):
        self.template = Template(template_str)

    def format(self, input_text: str, **kwargs) -> str:
        """Format the template with input and additional metadata."""
        return self.template.render(input=input_text, **kwargs)

class TemplateRegistry:
    """A collection of pre-defined prompt templates."""
    
    def __init__(self):
        self._templates: Dict[str, str] = {
            "default": "Content: {{input}}\n\nTask: Process the above content.",
            "qa": "Question: {{input}}\nAnswer:",
            "summarize": "Summarize the following text:\n\n{{input}}\n\nSummary:",
            "classification": "Classify the following text into categories:\n\n{{input}}\n\nCategory:"
        }

    def get(self, name: str) -> str:
        return self._templates.get(name, name) # Return name if not found (treat as literal template)

TEMPLATES = TemplateRegistry()
