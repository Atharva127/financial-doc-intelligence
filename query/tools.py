"""
query/tools.py

Tool definitions for the table agent.
Each tool has:
  1. A Python function that executes the logic
  2. An OpenAI function spec (for the API call)

Tools are deterministic - no LLM inside. The LLM (table agent)
decides WHEN to call them and WHAT arguments to pass.
"""

import json
from utils.logging_config import get_logger

logger = get_logger(__name__)


# ── Tool 1: Calculate growth rate ─────────────────────────────────────────────

def calculate_growth_rate(
    current_value: float,
    previous_value: float,
    metric_name: str
) -> dict:
    """
    Compute year-over-year or quarter-over-quarter growth rate.
    Pure math - no LLM needed. Precise to 2 decimal places.

    Handles edge cases:
    - Zero previous value (e.g. a new segment)
    - Negative previous value (e.g. a loss turning to profit)
    """
    logger.info(f"calculate_growth_rate: {metric_name} {previous_value} -> {current_value}")

    if previous_value == 0:
        return {
            "metric": metric_name,
            "error": "Cannot calculate growth rate: previous value is zero",
            "current_value": current_value,
            "previous_value": previous_value
        }

    growth = ((current_value - previous_value) / abs(previous_value)) * 100
    change = current_value - previous_value

    result = {
        "metric":             metric_name,
        "current_value":      current_value,
        "previous_value":     previous_value,
        "change":             round(change, 2),
        "growth_rate_percent": round(growth, 2),
        "direction":          "increase" if growth > 0 else "decrease"
    }
    logger.info(f"Growth rate result: {result}")
    return result


# ── Tool 2: Lookup financial term aliases ─────────────────────────────────────

# Common aliases in financial filings - different companies and documents
# use different labels for the same metric.
FINANCIAL_TERM_ALIASES = {
    "net income": [
        "net earnings",
        "profit attributable to stockholders",
        "net income attributable to alphabet stockholders",
        "net profit",
        "earnings attributable to common stockholders",
        "net income attributable to common stockholders"
    ],
    "revenue": [
        "net revenue",
        "total revenue",
        "revenues",
        "total revenues",
        "net sales",
        "total net revenues"
    ],
    "operating income": [
        "operating profit",
        "income from operations",
        "operating earnings",
        "EBIT"
    ],
    "gross profit": [
        "gross income",
        "gross margin dollars"
    ],
    "earnings per share": [
        "EPS",
        "diluted EPS",
        "diluted earnings per share",
        "basic earnings per share",
        "basic EPS"
    ],
    "operating expenses": [
        "total costs and expenses",
        "total operating costs",
        "costs and expenses"
    ],
    "capital expenditures": [
        "capex",
        "purchases of property and equipment",
        "property and equipment additions"
    ],
    "cash and equivalents": [
        "cash and cash equivalents",
        "cash equivalents and short-term investments",
        "cash short-term investments"
    ]
}


def lookup_financial_term_aliases(term: str) -> dict:
    """
    Return common aliases for a financial term.

    Financial documents use inconsistent terminology - the same metric
    can appear under many different labels across companies and document types.
    Use this before searching for a metric to know all names to look for.
    """
    logger.info(f"lookup_financial_term_aliases: '{term}'")

    term_lower = term.lower().strip()

    # Direct key match
    if term_lower in FINANCIAL_TERM_ALIASES:
        aliases = FINANCIAL_TERM_ALIASES[term_lower]
        return {
            "term":       term_lower,
            "aliases":    aliases,
            "search_for": [term_lower] + aliases
        }

    # Partial match - check if term appears in any key or alias
    for key, aliases in FINANCIAL_TERM_ALIASES.items():
        all_names = [key] + [a.lower() for a in aliases]
        if any(term_lower in name or name in term_lower for name in all_names):
            return {
                "term":       key,
                "aliases":    aliases,
                "search_for": [key] + aliases
            }

    # No match found
    return {
        "term":       term,
        "aliases":    [],
        "search_for": [term],
        "note":       "No known aliases found. Search for the exact term as provided."
    }


# ── Tool 3: Compare financial metrics ─────────────────────────────────────────

def compare_financial_metrics(
    metric_a_name: str,
    metric_a_value: float,
    metric_b_name: str,
    metric_b_value: float
) -> dict:
    """
    Compare two financial metrics and compute the difference.
    Useful for cross-document or cross-segment comparisons.
    """
    logger.info(
        f"compare_financial_metrics: {metric_a_name}={metric_a_value} "
        f"vs {metric_b_name}={metric_b_value}"
    )

    diff        = metric_a_value - metric_b_value
    larger      = metric_a_name if metric_a_value >= metric_b_value else metric_b_name
    smaller     = metric_b_name if metric_a_value >= metric_b_value else metric_a_name
    pct_diff    = (abs(diff) / max(abs(metric_a_value), abs(metric_b_value))) * 100

    return {
        "metric_a":         {"name": metric_a_name, "value": metric_a_value},
        "metric_b":         {"name": metric_b_name, "value": metric_b_value},
        "larger":           larger,
        "smaller":          smaller,
        "absolute_diff":    round(abs(diff), 2),
        "percent_diff":     round(pct_diff, 2),
        "direction":        f"{larger} is larger by {round(abs(diff), 2)} ({round(pct_diff, 2)}%)"
    }


# ── Tool executor ─────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "calculate_growth_rate":      calculate_growth_rate,
    "lookup_financial_term_aliases": lookup_financial_term_aliases,
    "compare_financial_metrics":  compare_financial_metrics
}


def execute_tool(tool_call) -> dict:
    """
    Dispatch a tool call from the OpenAI response to the correct Python function.

    Args:
        tool_call: OpenAI ChatCompletionMessageToolCall object

    Returns:
        Tool result dict (will be JSON-serialized for the API)
    """
    name = tool_call.function.name

    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse tool arguments for {name}: {e}")
        return {"error": f"Invalid tool arguments: {e}"}

    logger.info(f"Executing tool: {name}({args})")

    if name not in TOOL_REGISTRY:
        logger.error(f"Unknown tool: {name}")
        return {"error": f"Unknown tool: {name}"}

    try:
        result = TOOL_REGISTRY[name](**args)
        return result
    except TypeError as e:
        logger.error(f"Tool {name} called with wrong arguments: {e}")
        return {"error": f"Wrong arguments for {name}: {e}"}
    except Exception as e:
        logger.error(f"Tool {name} raised an error: {e}")
        return {"error": f"Tool execution failed: {e}"}


# ── OpenAI function specs ─────────────────────────────────────────────────────
# These are sent to the OpenAI API so GPT-4o knows what tools are available
# and what arguments each tool expects.

OPENAI_TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_growth_rate",
            "description": (
                "Calculate year-over-year or quarter-over-quarter growth rate "
                "between two financial values. Use this whenever you need to "
                "compute a percentage change - do not estimate or eyeball it. "
                "Always use this tool for growth rate questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "current_value": {
                        "type":        "number",
                        "description": "The current period value as a plain number (e.g. 109896 for $109,896 million)"
                    },
                    "previous_value": {
                        "type":        "number",
                        "description": "The previous period value as a plain number"
                    },
                    "metric_name": {
                        "type":        "string",
                        "description": "Name of the metric (e.g. 'Google Cloud Revenue', 'Total Revenue')"
                    }
                },
                "required": ["current_value", "previous_value", "metric_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_financial_term_aliases",
            "description": (
                "Look up all alternative names and aliases for a financial term. "
                "Financial documents use inconsistent terminology - 'net income' might "
                "appear as 'net earnings' or 'profit attributable to stockholders'. "
                "Use this FIRST before searching for any metric in the document pages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type":        "string",
                        "description": "The financial term to look up (e.g. 'net income', 'revenue', 'EPS')"
                    }
                },
                "required": ["term"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_financial_metrics",
            "description": (
                "Compare two financial metrics to determine which is larger "
                "and by how much. Use for comparison questions across segments, "
                "companies, or time periods."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric_a_name":  {"type": "string", "description": "Name of first metric"},
                    "metric_a_value": {"type": "number", "description": "Value of first metric"},
                    "metric_b_name":  {"type": "string", "description": "Name of second metric"},
                    "metric_b_value": {"type": "number", "description": "Value of second metric"}
                },
                "required": ["metric_a_name", "metric_a_value", "metric_b_name", "metric_b_value"]
            }
        }
    }
]
