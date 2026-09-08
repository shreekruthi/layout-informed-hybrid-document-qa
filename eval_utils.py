from Levenshtein import distance as lev_dist

def compute_anls(prediction, ground_truth_list, threshold=0.5):
    """
    Standard DocVQA metric: Average Normalized Levenshtein Similarity.
    """
    if not prediction:
        return 0.0
    
    scores = []
    for gt in ground_truth_list:
        p = prediction.lower().strip()
        t = gt.lower().strip()
        
        # Calculate Normalized Levenshtein Similarity
        dist = lev_dist(p, t)
        max_len = max(len(p), len(t))
        
        if max_len == 0:
            nls = 1.0
        else:
            nls = 1 - (dist / max_len)
        
        # If similarity is less than 50%, the answer is considered wrong (0.0)
        scores.append(nls if nls >= threshold else 0.0)
            
    return max(scores) if scores else 0.0