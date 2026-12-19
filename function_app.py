import json, os, ast, operator as op
import azure.functions as func
from openai import OpenAI

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)

client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=os.environ["GITHUB_TOKEN"],
)
MODEL = "openai/gpt-4o-mini"

# Safe calculator (never use eval on model output)
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
       ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}

def _calc(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_calc(node.left), _calc(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_calc(node.operand))
    raise ValueError("unsupported expression")

def calculator(expression: str) -> str:
    try:
        return str(_calc(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"error: {e}"

TOOLS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a math expression like '(12*7)/3'.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}]
REGISTRY = {"calculator": calculator}

@app.route(route="ask", methods=["POST"])
def ask(req: func.HttpRequest) -> func.HttpResponse:
    question = req.get_json().get("question", "")
    messages = [
        {"role": "system", "content": "Use tools for any arithmetic."},
        {"role": "user", "content": question},
    ]

    for _ in range(5):  # hard cap on loop iterations
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, max_tokens=500
        )
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:  # model is done
            return func.HttpResponse(
                json.dumps({"answer": msg.content}),
                mimetype="application/json",
            )

        for call in msg.tool_calls:  # run each requested tool
            args = json.loads(call.function.arguments)
            result = REGISTRY[call.function.name](**args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

    return func.HttpResponse("Loop limit reached", status_code=500)
