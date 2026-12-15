import re

#extract a shorter passage from a longer writing sample
def extract_passage(text, min_words=50, max_words=100):

    #separate text into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    #search for a suitable passage
    for start in range(len(sentences)):
        passage = []

        for sentence in sentences[start:]:
            passage.append(sentence)

            #combine sentences and count words
            combined = " ".join(passage)
            word_count = len(combined.split())

            #stop if passage exceeds maximum length
            if word_count > max_words:
                break

            #return passage if within desired length
            if min_words <= word_count <= max_words:
                return combined

    #return None if no suitable passage is found
    return None