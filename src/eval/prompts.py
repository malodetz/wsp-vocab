"""LiveCodeBench code-generation prompt and extraction, copied verbatim from the stock runner
(lcb_runner @ 28fef95, lcb_runner/prompts/code_generation.py and lcb_runner/utils/extraction_utils.py)
so that the MLX venv does not need lcb_runner/torch. Parity with the stock functions is checked by
tests/test_prompt_parity.sh (runs both venvs and compares sha256 over all 1055 problems).
"""
from __future__ import annotations

SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
FORMATTING_MESSAGE_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
)
FORMATTING_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). "
    "Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, "
    "runs the algorithm and writes output to STDOUT."
)


def question_template(question: dict) -> str:
    """Verbatim port of get_generic_question_template_answer (LMStyle.OpenAIChat user turn)."""
    prompt = f"### Question:\n{question['question_content']}\n\n"
    if question["starter_code"]:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{question['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


A0_SUFFIX = " Write compact code without comments or explanations."  # control A0 (SPEC E1)


def lcb_messages(question: dict, a0: bool = False) -> list[dict]:
    """The stock chat messages for LMStyle.OpenAIChat / GenericBase-style chat models."""
    return [
        {"role": "system", "content": SYSTEM_MESSAGE_GENERIC + (A0_SUFFIX if a0 else "")},
        {"role": "user", "content": question_template(question)},
    ]


def extract_code_openai_chat(model_output: str) -> str:
    """Verbatim port of extract_code(output, LMStyle.OpenAIChat): content between the LAST two
    lines containing '```'; fewer than two such lines -> '' (counted as wrong by the evaluator)."""
    outputlines = model_output.split("\n")
    indexlines = [i for i, line in enumerate(outputlines) if "```" in line]
    if len(indexlines) < 2:
        return ""
    return "\n".join(outputlines[indexlines[-2] + 1 : indexlines[-1]])
