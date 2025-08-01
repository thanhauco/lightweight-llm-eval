from typing import Dict, Any

# Prices per 1M tokens (USD) - rough estimates for tracker
PRICING = {
    "openai:gpt-4o": {"input": 5.00, "output": 15.00},
    "openai:gpt-4o-mini": {"input": 0.150, "output": 0.600},
    "anthropic:claude-3-5-sonnet-20240620": {"input": 3.00, "output": 15.00},
    "anthropic:claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    "google:gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "google:gemini-1.5-pro": {"input": 3.50, "output": 10.50},
}

class CostTracker:
    """Tracks token usage and estimated cost."""
    
    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0

    def add_usage(self, provider_name: str, input_tokens: int, output_tokens: int):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        
        # Calculate cost
        price = PRICING.get(provider_name, {"input": 0, "output": 0})
        cost = (input_tokens / 1_000_000 * price["input"]) + \
               (output_tokens / 1_000_000 * price["output"])
        self.total_cost_usd += cost

    def get_summary(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": round(self.total_cost_usd, 6)
        }
