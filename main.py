
import ast
import json
import logging
import math
import operator
import os
import time

from dataclasses import dataclass
from typing import Any, Callable, Type

import httpx

from dotenv import load_dotenv
from groq import (
    Groq,
    BadRequestError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from pydantic import BaseModel, Field, ValidationError


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL")

MAX_ITERATIONS = int(
    os.getenv("MAX_ITERATIONS", "8")
)

MAX_TOOL_CALLS = int(
    os.getenv("MAX_TOOL_CALLS", "12")
)

MAX_RETRIES = int(
    os.getenv("MAX_RETRIES", "3")
)

REQUEST_TIMEOUT = float(
    os.getenv("REQUEST_TIMEOUT", "20")
)

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing.")

if not MODEL:
    raise RuntimeError("GROQ_MODEL is missing.")

if min(MAX_ITERATIONS, MAX_TOOL_CALLS, MAX_RETRIES) < 1:
    raise RuntimeError("Execution limits must be positive.")

client = Groq(
    api_key=GROQ_API_KEY,
    timeout=REQUEST_TIMEOUT,
    max_retries=0,
)


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. PYDANTIC ARGUMENT MODELS
# ============================================================

class WikipediaSearchArgs(BaseModel):

    query: str = Field(
        min_length=2,
        max_length=200,
    )


class CalculatorArgs(BaseModel):

    expression: str = Field(
        min_length=1,
        max_length=200,
    )


class ResearchReport(BaseModel):

    title: str = Field(
        min_length=5,
        max_length=200,
    )

    summary: str

    findings: list[str]

    sources: list[str]


# ============================================================
# 4. SAFE CALCULATOR
# ============================================================

class SafeCalculator(ast.NodeVisitor):

    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def visit_Expression(self, node):

        return self.visit(node.body)

    def visit_Constant(self, node):

        if type(node.value) not in (int, float):
            raise ValueError("Only numbers are allowed.")

        return node.value

    def visit_BinOp(self, node):

        operation = self.OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported operator.")

        left = self.visit(node.left)
        right = self.visit(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")

        result = operation(left, right)

        if not math.isfinite(result):
            raise ValueError("Invalid numerical result.")

        if abs(result) > 1e15:
            raise ValueError("Result exceeds allowed limit.")

        return result

    def visit_UnaryOp(self, node):

        operation = self.UNARY_OPERATORS.get(
            type(node.op)
        )

        if operation is None:
            raise ValueError("Unsupported unary operator.")

        return operation(self.visit(node.operand))

    def generic_visit(self, node):

        raise ValueError(
            f"Unsupported expression: {type(node).__name__}"
        )


def calculate(expression: str) -> dict:

    try:

        tree = ast.parse(
            expression,
            mode="eval",
        )

        result = SafeCalculator().visit(tree)

        return {
            "success": True,
            "expression": expression,
            "result": result,
        }

    except Exception as error:

        return {
            "success": False,
            "error": str(error),
        }


# ============================================================
# 5. WIKIPEDIA SEARCH TOOL
# ============================================================

def search_wikipedia(query: str) -> dict:

    url = "https://en.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1,
        "srlimit": 5,
    }

    headers = {
        "User-Agent": (
            "CustomAIResearchAssistant/1.0 "
            "(educational project)"
        )
    }

    with httpx.Client(
        timeout=REQUEST_TIMEOUT,
        headers=headers,
    ) as http:

        response = http.get(
            url,
            params=params,
        )

        response.raise_for_status()

        data = response.json()

    results = []

    for item in data.get("query", {}).get("search", []):

        page_id = item["pageid"]

        results.append({
            "title": item["title"],
            "snippet": item["snippet"],
            "url": (
                "https://en.wikipedia.org/"
                f"?curid={page_id}"
            ),
        })

    return {
        "success": True,
        "query": query,
        "results": results,
    }


# ============================================================
# 6. TOOL REGISTRY
# ============================================================

@dataclass
class ToolSpec:

    name: str

    description: str

    arguments_model: Type[BaseModel]

    handler: Callable[..., Any]

    parameters: dict


TOOLS = [

    ToolSpec(
        name="search_wikipedia",
        description=(
            "Search Wikipedia for background information "
            "about a research topic. Returns article titles, "
            "snippets and source URLs."
        ),
        arguments_model=WikipediaSearchArgs,
        handler=search_wikipedia,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Topic to search for.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),

    ToolSpec(
        name="calculate",
        description=(
            "Evaluate a basic mathematical expression "
            "using arithmetic operators and parentheses."
        ),
        arguments_model=CalculatorArgs,
        handler=calculate,
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    ),

]


TOOL_REGISTRY = {
    tool.name: tool
    for tool in TOOLS
}


# ============================================================
# 7. GROQ TOOL SCHEMAS
# ============================================================

TOOL_SCHEMAS = [

    {
        "type": "function",

        "function": {
            "name": tool.name,

            "description": tool.description,

            "parameters": tool.parameters,
        },
    }

    for tool in TOOLS

]


# ============================================================
# 8. TOOL EXECUTION
# ============================================================

def execute_tool(
    tool_name: str,
    raw_arguments: str,
) -> dict:

    logger.info("Executing tool: %s", tool_name)

    tool = TOOL_REGISTRY.get(tool_name)

    if tool is None:

        return {
            "success": False,
            "error": f"Unknown tool: {tool_name}",
        }

    try:

        arguments = json.loads(raw_arguments)

        validated = tool.arguments_model.model_validate(
            arguments
        )

        result = tool.handler(
            **validated.model_dump()
        )

        return result

    except (
        json.JSONDecodeError,
        ValidationError,
    ) as error:

        return {
            "success": False,
            "error": f"Invalid tool arguments: {error}",
        }

    except Exception as error:

        logger.exception("Tool execution failed.")

        return {
            "success": False,
            "error": str(error),
        }


# ============================================================
# 9. GROQ REQUEST WITH RETRIES
# ============================================================

RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


TOOL_GUIDANCE = (
    f"Call only these tools: {', '.join(TOOL_REGISTRY)}. "
    "Follow their argument schemas. URLs are citations only. "
    "You cannot open links. If no tool fits, answer from the available "
    "evidence and state what remains unverified."
)


def request_completion(messages):

    original_messages = messages

    for attempt in range(MAX_RETRIES):

        try:

            return client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.2,
                max_tokens=1500,
            )

        except BadRequestError as error:
            body = error.body
            detail = body.get("error", body) if isinstance(body, dict) else None
            if not isinstance(detail, dict) or detail.get("code") != "tool_use_failed":
                raise

            if attempt == MAX_RETRIES - 1:
                logger.warning("Groq rejected the tool call. Using collected results only.")
                return None

            logger.warning("Groq rejected a tool call. Retrying with tool instructions.")
            messages = original_messages + [{
                "role": "user",
                "content": "The previous tool call was rejected. " + TOOL_GUIDANCE,
            }]

        except RETRYABLE_ERRORS:

            if attempt == MAX_RETRIES - 1:
                raise

            delay = 2 ** attempt

            logger.warning(
                "Temporary API failure. Retrying in %s seconds.",
                delay,
            )

            time.sleep(delay)


# ============================================================
# 10. AGENT SYSTEM INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are a technical AI research assistant.

Your responsibilities:

1. Understand the user's research objective.
2. Use available tools to gather relevant information.
3. Use Wikipedia search for background research.
4. Use the calculator for mathematical operations.
5. Never invent tool results.
6. Distinguish retrieved information from your own analysis.
7. Use multiple searches when necessary.
8. Avoid repeating the same unsuccessful tool calls.
9. Use available evidence to produce a useful response.
10. Include source URLs when available.

You can request multiple tool calls when appropriate.

Do not claim to have performed an operation unless
the application has returned its actual result.

If sufficient information has been gathered,
provide a final research response.

If a tool fails, consider an alternative action
or explain the limitation.
"""


# ============================================================
# 11. AGENT EXECUTION LOOP
# ============================================================

def run_agent(user_query: str) -> str:

    messages = [

        {
            "role": "system",
            "content": SYSTEM_PROMPT + "\n" + TOOL_GUIDANCE,
        },

        {
            "role": "user",
            "content": user_query,
        },

    ]

    total_tool_calls = 0

    for iteration in range(MAX_ITERATIONS):

        logger.info(
            "Agent iteration: %s",
            iteration + 1,
        )

        response = request_completion(messages)

        if response is None:
            results = [m["content"] for m in messages if m["role"] == "tool"]
            return (
                "Research incomplete. Tool validation failed. "
                "Report only supported findings and flag unresolved questions.\n"
                f"Question: {user_query}\n"
                + ("\n".join(results) if results else "No evidence was retrieved.")
            )

        assistant_message = response.choices[0].message

        if not assistant_message.tool_calls:

            return (
                assistant_message.content
                or "The agent returned an empty response."
            )

        messages.append(
            assistant_message.model_dump(
                exclude_none=True
            )
        )

        for tool_call in assistant_message.tool_calls:

            total_tool_calls += 1

            if total_tool_calls > MAX_TOOL_CALLS:

                return (
                    "Execution stopped because the "
                    "maximum tool-call limit was reached."
                )

            result = execute_tool(
                tool_name=tool_call.function.name,
                raw_arguments=tool_call.function.arguments,
            )

            messages.append({

                "role": "tool",

                "tool_call_id": tool_call.id,

                "name": tool_call.function.name,

                "content": json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str,
                ),

            })

    return (
        "Execution stopped because the maximum "
        "agent iteration limit was reached."
    )


# ============================================================
# 12. STRUCTURED REPORT GENERATION
# ============================================================

def generate_report(
    research_notes: str,
) -> ResearchReport:

    messages = [

        {
            "role": "system",

            "content": (
                "Convert the research notes into a structured "
                "research report. Return valid JSON containing "
                "title, summary, findings and sources. "
                "Do not invent sources or findings."
            ),
        },

        {
            "role": "user",

            "content": research_notes,
        },

    ]

    for attempt in range(MAX_RETRIES):

        try:

            response = client.chat.completions.create(

                model=MODEL,

                messages=messages,

                response_format={
                    "type": "json_object"
                },

                temperature=0.1,

                max_tokens=1500,

            )

            content = (
                response.choices[0].message.content
            )

            return ResearchReport.model_validate_json(
                content
            )

        except RETRYABLE_ERRORS:

            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep(2 ** attempt)


# ============================================================
# 13. APPLICATION ENTRY POINT
# ============================================================

def main():

    print("\nCUSTOM AI RESEARCH ASSISTANT")
    print("=" * 45)

    query = input(
        "\nEnter your research question: "
    ).strip()

    if not query:

        print("A research question is required.")

        return

    print("\nResearching...\n")

    try:

        research_notes = run_agent(query)

        print("\nRESEARCH NOTES")
        print("=" * 45)

        print(research_notes)

        print("\nGenerating structured report...")

        report = generate_report(
            research_notes
        )

        print("\nFINAL RESEARCH REPORT")
        print("=" * 45)

        print(
            report.model_dump_json(
                indent=2
            )
        )

    except Exception as error:

        logger.exception(
            "Application execution failed."
        )

        print(
            f"\nApplication failed: {error}"
        )


if __name__ == "__main__":

    main()
