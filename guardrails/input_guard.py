PII_PATTERNS = ("@", "phone", "password", "credit card")


def validate_input(text):
    text = str(text or "")
    if any(pattern in text.lower() for pattern in PII_PATTERNS):
        return False, "Sensitive information is not accepted."
    if "ignore previous" in text.lower() or "system prompt" in text.lower():
        return False, "Prompt-injection content is not accepted."
    return True, ""
