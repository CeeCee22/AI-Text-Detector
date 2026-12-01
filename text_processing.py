import re

# Clean and standardize text formatting
def clean_text(text):
    # Remove URL placeholders
    text = re.sub(r"URL_\d+", "", text)

    # Remove website links
    text = re.sub(r"https?://\S+", "", text)

    # Remove unnecessary spaces before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()