import re
import numpy as np

#extract additional writing characteristics from text
def extract_features(text):
    #separate text into words
    words = re.findall(r"\b\w+\b", text)

    #separate text into sentences
    sentences = re.split(r"[.!?]+", text)

    #remove empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]

    #count number of words in each sentence
    sentence_lengths = [
        len(re.findall(r"\b\w+\b", s)) for s in sentences
    ]

    #calculate average sentence length
    avg_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0

    #calculate sentence length variation
    sentence_length_variation = np.std(sentence_lengths) if sentence_lengths else 0

    #calculate vocabulary diversity
    unique_words = set(word.lower() for word in words)
    vocabulary_diversity = len(unique_words) / len(words) if words else 0

    #calculate average word length
    avg_word_length = np.mean([len(word) for word in words]) if words else 0

    #count punctuation marks
    punctuation_count = len(re.findall(r"[.,!?;:]", text))

    #calculate punctuation frequency
    punctuation_frequency = punctuation_count / len(words) if words else 0

    return [
        avg_sentence_length,
        sentence_length_variation,
        vocabulary_diversity,
        avg_word_length,
        punctuation_frequency
    ]