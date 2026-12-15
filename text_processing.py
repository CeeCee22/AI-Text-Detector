import re

#text formatting
def clean_text(text):
    #remove URL placeholders
    text = re.sub(r"URL_\d+", "", text)

    #remove website links
    text = re.sub(r"https?://\S+", "", text)

    #remove unnecessary spaces before punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    #replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()