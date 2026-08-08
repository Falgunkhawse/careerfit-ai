import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def analyze_skill_gap(resume_chunks: list[str], jd_text: str) -> dict:
    """Resume aur JD compare karke matched/missing skills nikalta hai"""
    resume_context = "\n".join(resume_chunks)
    prompt = f"""Resume content:
{resume_context}

Job description:
{jd_text}

Analyze karein aur JSON format mein do: matched_skills (list) aur missing_skills (list).
Sirf JSON return karein, kuch aur nahi.
"""
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )
    return response.text


def calculate_match_score(resume_chunks: list[str], jd_text: str) -> dict:
    """Resume aur JD ke beech match score (0-100) nikalta hai reasoning ke saath"""
    resume_context = "\n".join(resume_chunks)
    prompt = f"""Resume content:
{resume_context}

Job description:
{jd_text}

Is resume ka is job description ke saath match score (0-100) do, ek chhoti reasoning ke saath.
JSON format mein: {{"score": number, "reasoning": "..."}}
"""
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )
    return response.text


def generate_tailored_bullets(resume_chunks: list[str], jd_text: str) -> list[str]:
    """JD ke hisaab se 3-4 tailored resume bullets generate karta hai"""
    resume_context = "\n".join(resume_chunks)
    prompt = f"""Resume content:
{resume_context}

Job description:
{jd_text}

Is JD ke hisaab se 3-4 tailored resume bullet points likhein jo candidate ke real
experience par based hon lekin JD ki language/keywords se align ho.
"""
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )
    return response.text