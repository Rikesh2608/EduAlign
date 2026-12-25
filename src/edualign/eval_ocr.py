import re

def normalize_text(text):
    quote_map = str.maketrans({
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
        "\u2018": "'",  # ‘
        "\u2019": "'",  # ’
    })
    
    text = text.translate(quote_map)
    return re.sub(r"\s+", " ", text).strip()

def levenshtein_distance(seq_a, seq_b) -> int:
    
    dp={}

    def backtracking(s1,s2,i,j):
        if (i,j) in dp:
            return dp[(i,j)]
        
        if i==len(s1): 
            return len(s2)-j
        if j==len(s2):
            return len(s1)-i
        
        if s1[i]!=s2[j]:
            dp[(i,j)]=min(backtracking(s1,s2,i+1,j),backtracking(s1,s2,i,j+1),backtracking(s1,s2,i+1,j+1))+1
        else:
            dp[(i,j)]=backtracking(s1,s2,i+1,j+1)

        return dp[(i,j)]


    return backtracking(seq_a,seq_b,0,0)

def compute_cer(reference: str, hypothesis: str) -> float:
    # 1. Normalize both strings using normalize_text()
    reference=normalize_text(reference)
    hypothesis=normalize_text(hypothesis)

    # 2. Handle empty reference: if not ref -> 0.0 if not hyp else 1.0
    if not reference and not hypothesis:
        return 0

    if reference and not hypothesis:
        return 1

    if len(reference)==0:
        return 1

    distance=levenshtein_distance(reference,hypothesis)
    
    # 3. Return levenshtein_distance(ref, hyp) / len(ref)
    
    return distance/len(reference)


def compute_wer(reference: str, hypothesis: str) -> float:
    # 1. Normalize both strings, then .split() into word lists
    ref_words=normalize_text(reference).split()
    hyp_words=normalize_text(hypothesis).split()

    # 2. Handle empty ref_words: if not ref_words -> 0.0 if not hyp_words else 1.0
    
    if not ref_words and not hyp_words:
        return 0

    if ref_words and not hyp_words:
        return 1

    if len(ref_words)==0:
        return 1

    # 3. Return levenshtein_distance(ref_words, hyp_words) / len(ref_words)
    
    distance=levenshtein_distance(ref_words,hyp_words)

    return distance/len(ref_words)


if __name__ == "__main__":
    q9_ref = (
        'Which of the following statements are true about Jawaharlal Nehru? '
        '(i) He wrote the book "Glimpses of Indian History". '
        '(ii) He was the First Prime Minister of India. '
        '(iii) He is considered to be the architect of the modern Indian Nation-state. '
        '(A) (i) only (B) (ii) and (iii) only (C) (i) and (ii) only '
        '(D) (i) and (iii) only (E) Answer not known'
    )
    q9_old_v4 = (
        'Whichof the followingstatements are trueabout Jawaharlal Nehru? '
        '(i) He wrote the book "Glimpses of IndianHistory" '
        '(ii) He was the FirstPrimeMinister of India. '
        '(iii) Heisconsideredtobethe architectof themodernIndian Nation-state. '
        '(A) (i) only (ii) and (ii) only (C) (i) and (ii) only '
        '(D) (i) and (iii) only (E) Answernotknown'
    )
    q9_new_v5 = (
        'Which of the following statements are true about Jawaharlal Nehru? '
        '(i) He wrote the book "Glimpses of Indian History". '
        '(ii) He was the First Prime Minister of India. '
        '(iii) He is considered to be the architect of the modern Indian Nation-state. '
        '(i) only (ii) and (iii) only (C) (i) and (ii) only '
        '(D) (i) and (ii) only (E) Answer not known'
    )

    print(
        f"Old ch_PP-OCRv4 -> CER: {compute_cer(q9_ref, q9_old_v4):.2%}, "
        f"WER: {compute_wer(q9_ref, q9_old_v4):.2%}"
    )
    print(
        f"New en_PP-OCRv5 -> CER: {compute_cer(q9_ref, q9_new_v5):.2%}, "
        f"WER: {compute_wer(q9_ref, q9_new_v5):.2%}"
    )