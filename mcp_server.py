from fastmcp import FastMCP
from tools import analyze_skill_gap, calculate_match_score, generate_tailored_bullets

mcp = FastMCP("CareerFit AI")


@mcp.tool()
def skill_gap_analysis(resume_text: str, jd_text: str) -> str:
    """Resume aur job description compare karke matched/missing skills nikalta hai"""
    return analyze_skill_gap([resume_text], jd_text)


@mcp.tool()
def match_score(resume_text: str, jd_text: str) -> str:
    """Resume aur JD ke beech match score (0-100) calculate karta hai"""
    return calculate_match_score([resume_text], jd_text)


@mcp.tool()
def tailored_resume_bullets(resume_text: str, jd_text: str) -> str:
    """JD ke hisaab se tailored resume bullet points generate karta hai"""
    return generate_tailored_bullets([resume_text], jd_text)


if __name__ == "__main__":
    mcp.run()