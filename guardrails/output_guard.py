def validate_output(text):
    text = str(text or "")
    if not text.strip():
        return False, "Empty response."
    if "@" in text:
        return False, "PII-like content is not allowed."
    return True, ""
