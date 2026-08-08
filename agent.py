import os
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv
from tools import analyze_skill_gap, calculate_match_score, generate_tailored_bullets

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3-flash-preview"

# Gemini ko batana ki kaunse tools available hain
tools_config = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="analyze_skill_gap",
        description="Resume aur job description compare karke matched/missing skills nikalta hai",
        parameters={
            "type": "OBJECT",
            "properties": {},
        },
    ),
    types.FunctionDeclaration(
        name="calculate_match_score",
        description="Resume aur JD ke beech match score (0-100) nikalta hai",
        parameters={
            "type": "OBJECT",
            "properties": {},
        },
    ),
    types.FunctionDeclaration(
        name="generate_tailored_bullets",
        description="JD ke hisaab se tailored resume bullets generate karta hai",
        parameters={
            "type": "OBJECT",
            "properties": {},
        },
    ),
])

# Function naam -> actual Python function mapping
AVAILABLE_TOOLS = {
    "analyze_skill_gap": analyze_skill_gap,
    "calculate_match_score": calculate_match_score,
    "generate_tailored_bullets": generate_tailored_bullets,
}


def run_agent(resume_chunks: list[str], jd_text: str) -> str:
    """Agent loop: Gemini decide karta hai kaunse tools call karne hain, execute karta hai, final answer deta hai"""

    prompt = f"""Tumhare paas 3 tools hain: analyze_skill_gap, calculate_match_score,
aur generate_tailored_bullets. User ka resume aur job description diya gaya hai.

Sabhi teeno tools ko call karo taaki poori analysis mil sake, phir results ko
ek clean, organized summary mein present karo.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(tools=[tools_config]),
    )

    results = []

    # Gemini jo function calls maange, unko execute karo
    for part in response.candidates[0].content.parts:
        if part.function_call:
            fn_name = part.function_call.name
            if fn_name in AVAILABLE_TOOLS:
                fn = AVAILABLE_TOOLS[fn_name]
                result = fn(resume_chunks, jd_text)
                results.append(f"### {fn_name}\n{result}")

    if not results:
        # Agar Gemini ne khud koi tool call nahi maanga, sabhi manually call kar dein
        for name, fn in AVAILABLE_TOOLS.items():
            result = fn(resume_chunks, jd_text)
            results.append(f"### {name}\n{result}")

    return "\n\n".join(results)