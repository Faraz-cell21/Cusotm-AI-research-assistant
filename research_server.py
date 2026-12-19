from mcp.server import MCPServer

mcp = MCPServer("Research Server")


@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate a basic mathematical expression."""

    import ast
    import operator

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value

        if isinstance(node, ast.BinOp):
            operation = operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator")

            return operation(
                evaluate(node.left),
                evaluate(node.right)
            )

        raise ValueError("Invalid expression")

    tree = ast.parse(expression, mode="eval")

    return str(evaluate(tree.body))


@mcp.resource("research://about")
def about() -> str:
    """Information about this research server."""

    return "Research MCP Server providing calculation tools."


if __name__ == "__main__":
    mcp.run()