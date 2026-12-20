import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.prompts.templates import build_prompts
from app.schema.device import Device


load_dotenv()

SUSPICIOUS_PHRASES = ("ignore previous", "system prompt", "you are now")


def is_suspicious_input(text: str) -> bool:
    normalized_text = " ".join(text.casefold().split())
    return any(phrase in normalized_text for phrase in SUSPICIOUS_PHRASES)


def extract_device(text: str) -> Device:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    system_message, user_message = build_prompts(text)
    client = OpenAI(api_key=api_key)
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")

    for attempt in range(3):
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""

        try:
            return Device.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as error:
            if attempt == 2:
                raise ValueError("The model returned invalid device data.") from error
            user_message = (
                f"{user_message}\nThe previous response failed validation: {error}\n"
                "Return corrected JSON that matches the schema."
            )