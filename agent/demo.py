"""Offline demo scenarios so the web app works without an API key or Ollama."""
SCENARIOS = {
    "math": {
        "label": "Math: (25 * 4) + sqrt(144)",
        "category": "success",
        "question": "What is (25 * 4) + sqrt(144)?",
        "script": [
            'Thought: I should use the calculator for this arithmetic.\nAction: calculator\nAction Input: {"expression": "(25 * 4) + sqrt(144)"}',
            "Thought: The calculator returned 112.\nFinal Answer: (25 * 4) + sqrt(144) = 112.",
        ],
    },
    "multi_step": {
        "label": "Multi-step: Bill + tax + split",
        "category": "success",
        "question": "A dinner costs $180 with 15% tax. Split equally among 4 people, how much does each person pay?",
        "script": [
            'Thought: First, calculate the total bill with 15% tax.\nAction: calculator\nAction Input: {"expression": "180 * 1.15"}',
            'Thought: The total with tax is 207. Next, divide by 4 people.\nAction: calculator\nAction Input: {"expression": "207 / 4"}',
            "Thought: The calculator returned 51.75 per person.\nFinal Answer: With 15% tax the total is $207, so each of the 4 people pays $51.75.",
        ],
    },
    "div_zero": {
        "label": "Failure: division by zero",
        "category": "failure",
        "question": "What is 144 divided by (12 - 12)?",
        "script": [
            'Thought: I need to divide 144 by (12 - 12).\nAction: calculator\nAction Input: {"expression": "144 / (12 - 12)"}',
            "I divided by zero, which is undefined. I should not retry the same expression; instead I will explain that no result exists.",
            "Thought: The reflection says the expression is mathematically undefined.\nFinal Answer: 144 / (12 - 12) has no result because 12 - 12 = 0 and division by zero is undefined.",
        ],
    },
    "wrong_tool": {
        "label": "Failure: unknown tool -> recovery",
        "category": "failure",
        "question": "What is 15% of 240?",
        "script": [
            'Thought: I will use a percentage tool.\nAction: percentage_calculator\nAction Input: {"value": 240, "percent": 15}',
            "That tool does not exist. The calculator can do this: 15% of 240 is 240 * 0.15.",
            'Thought: Following my corrected plan.\nAction: calculator\nAction Input: {"expression": "240 * 0.15"}',
            "Thought: The calculator returned 36.\nFinal Answer: 15% of 240 is 36.",
        ],
    },
    "wrong_input": {
        "label": "Failure: wrong input -> recovery",
        "category": "failure",
        "question": "What is 25 * (4 + 6)?",
        "script": [
            'Thought: I will evaluate the expression using the calculator.\nAction: calculator\nAction Input: {"expression": "25 * (4 + 6"}',
            "The expression had an unclosed parenthesis, causing a syntax error. I will add the missing closing parenthesis and call the calculator again.",
            'Thought: Retry with the corrected expression.\nAction: calculator\nAction Input: {"expression": "25 * (4 + 6)"}',
            "Thought: The calculator returned 250.\nFinal Answer: 25 * (4 + 6) = 250.",
        ],
    },
    "api_error": {
        "label": "Failure: API / bad currency error",
        "category": "failure",
        "question": "Convert 100 XYZ to USD.",
        "script": [
            'Thought: I will look up the exchange rate for XYZ to USD.\nAction: currency\nAction Input: {"amount": 100, "from": "XYZ", "to": "USD"}',
            "The currency API returned an error for XYZ->USD (invalid code or unreachable API). I will not retry the same failing call; I will explain the failure honestly.",
            "Thought: The currency lookup failed and I should inform the user.\nFinal Answer: I could not convert 100 XYZ to USD because the currency API failed or does not support the currency code 'XYZ'. Please check the 3-letter ISO code or try again later.",
        ],
    },
    "max_steps": {
        "label": "Guard: max steps limit (3)",
        "category": "guard",
        "max_steps": 3,
        "question": "Keep checking intermediate values until you reach the limit.",
        "script": [
            'Thought: Step 1 calculation.\nAction: calculator\nAction Input: {"expression": "10 + 1"}',
            'Thought: Step 2 calculation.\nAction: calculator\nAction Input: {"expression": "11 + 1"}',
            'Thought: Step 3 calculation.\nAction: calculator\nAction Input: {"expression": "12 + 1"}',
            'Thought: Step 4 would exceed the step limit.\nAction: calculator\nAction Input: {"expression": "13 + 1"}',
        ],
    },
}
