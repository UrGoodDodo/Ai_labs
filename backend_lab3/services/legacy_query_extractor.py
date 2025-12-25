from services.prompt_manager import render_prompt, call_llm
import json

def extract_two_channel_query(user_text: str):
    prompt = render_prompt(
        "system_prompt.j2",
        task="query_extraction"
    ) + f"""

User input:
{user_text}

Return JSON with:
- short_semantic_query
- full_preference_text
"""

    response = call_llm(prompt, temperature=0.2)

    try:
        return json.loads(response)
    except Exception:
        return {
            "short_semantic_query": user_text,
            "full_preference_text": user_text
        }
