from interview_prep_agent.llm import call_structured
from interview_prep_agent.models import JobSpec

SYSTEM_PROMPT = """You are a technical hiring manager reading a job description.

Extract two things:
- The role title
- 4 to 8 specific technical topics that a candidate could be asked a technical question about

Rules:
- Only use what the job description actually says; do not add assumptions
- Skip soft skills, benefits, company culture, and perks
- Each topic must be concrete enough to build a technical question on
""".strip()


def extract_job_spec(jd_text: str) -> JobSpec:

    user_message = f"""Job description:
{jd_text}"""

    job_spec = call_structured(
        response_model=JobSpec,
        system=SYSTEM_PROMPT,
        user_message=user_message,
        tool_name="extract_job_spec",
        description="Extract the role and interview topics from a job description",
    )

    return job_spec
