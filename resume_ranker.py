import os
import re
from typing import List

import PyPDF2
import spacy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.lemma_) > 2
    ]
    return " ".join(tokens)

def extract_keywords_from_jd(jd_text: str, top_n: int = 15) -> List[str]:
    processed = preprocess_text(jd_text)
    tokens = processed.split()
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [t[0] for t in sorted_tokens[:top_n]]

def rank_resumes(resume_paths: List[str], job_description: str) -> pd.DataFrame:
    resume_texts_raw = [extract_text_from_pdf(p) for p in resume_paths]
    resume_texts_clean = [preprocess_text(t) for t in resume_texts_raw]
    jd_clean = preprocess_text(job_description)

    corpus = resume_texts_clean + [jd_clean]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vec = tfidf_matrix[-1]
    resume_vecs = tfidf_matrix[:-1]

    cos_scores = cosine_similarity(resume_vecs, jd_vec).flatten()

    jd_keywords = extract_keywords_from_jd(job_description)
    keyword_scores = []
    for text in resume_texts_clean:
        tokens = set(text.split())
        matched = tokens.intersection(set(jd_keywords))
        keyword_scores.append(len(matched))

    max_kw = max(keyword_scores) if keyword_scores else 1
    keyword_scores_norm = [k / max_kw if max_kw > 0 else 0 for k in keyword_scores]

    final_scores = [
        0.7 * cos + 0.3 * kw
        for cos, kw in zip(cos_scores, keyword_scores_norm)
    ]

    data = []
    for path, final, cos, kw in zip(resume_paths, final_scores, cos_scores, keyword_scores_norm):
        candidate_name = os.path.basename(path)
        data.append({
            "candidate": candidate_name,
            "score": round(float(final), 4),
            "cosine_score": round(float(cos), 4),
            "keyword_score": round(float(kw), 4)
        })

    df = pd.DataFrame(data)
    df = df.sort_values(by="score", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.insert(0, "rank", df.index)
    return df
