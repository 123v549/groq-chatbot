def precision_at_k(retrieved_ids, relevant_ids, k):
    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = set(retrieved_top_k) & set(relevant_ids)

    precision = len(relevant_retrieved) / k

    return precision


answer = precision_at_k(
    retrieved_ids=["10", "20", "30", "40", "50"],
    relevant_ids=["10", "30", "50"],
    k=4
)
# print(answer)
# if __name__=="__main__":
#     precision_at_k


def recall_at_k(retrieved_ids,relevant_ids,k):
    retrieved_top_k=retrieved_ids[:k]
    relevant_retrieved=set(retrieved_top_k)&set(relevant_ids)
    
    recall=len(relevant_retrieved)/len(relevant_ids)
    return recall


recall_ans=recall_at_k(
    retrieved_ids = ["3", "1", "5"],
    relevant_ids = ["3", "5", "4"],
    k=3)
# print(f"Recall@3:{recall_ans}")


def reciprocal_rank(retrieved_ids,relevant_ids):
    for rank,doc_id in enumerate(retrieved_ids,start=1):
        if doc_id in relevant_ids:
            return 1/rank
    return 0


retrieved_ids=["1","2","3","4"]
relevant_ids=["3","4"]
score=reciprocal_rank(retrieved_ids,relevant_ids)
# print("RR",score)


def mean_reciprocal_rank(all_retrieved_ids,all_relevant_ids):
    reciprocal_ranks=[]
    for retrieved_ids,relevant_ids in zip(all_retrieved_ids,all_relevant_ids):
        rr=reciprocal_rank(retrieved_ids,relevant_ids)
        reciprocal_ranks.append(rr)
    mrr=sum(reciprocal_ranks)/len(reciprocal_ranks)
    return mrr



question_results = [
    ["1", "2", "3"], 
    ["2", "3", "4"],
    ["1", "4", "5"]
]
relevant_documents = [
    ["1"],
    ["3"],
    ["5"]
]
score=mean_reciprocal_rank(
    question_results,relevant_documents
)
# print("MRR :",score)


from math import log2
def dcg_at_k(relevance_scores,k):
    dcg=0
    for rank,relevance in enumerate(relevance_scores[:k],start=1):
        gain=2**relevance-1
        discount=log2(rank+1)
        dcg+=gain/discount
    return dcg
relevance_scores=[3,2,0]
score=dcg_at_k(relevance_scores,3)
# print("DCG@3:",score)
def ndcg_at_k(relevance_scores,k):
    dcg=dcg_at_k(relevance_scores,k)
    ideal_scores=sorted(relevance_scores,reverse=True)
    idcg=dcg_at_k(ideal_scores,k)
    
    if idcg==0:
        return 0
    ndcg=dcg/idcg
    return ndcg
relevance_scores=[0,2,3]
score=ndcg_at_k(relevance_scores,3)
# print("NDCG@3:",score)



if __name__ == "__main__":

    answer = precision_at_k(
        ["10", "20", "30", "40", "50"],
        ["10", "30", "50"],
        4
    )
    print("Precision@4:", answer)

    recall_ans = recall_at_k(
        ["3", "1", "5"],
        ["3", "5", "4"],
        3
    )
    print("Recall@3:", recall_ans)

    rr = reciprocal_rank(
        ["1", "2", "3", "4"],
        ["3", "4"]
    )
    print("RR:", rr)

    mrr = mean_reciprocal_rank(
        question_results,
        relevant_documents
    )
    print("MRR:", mrr)

    dcg = dcg_at_k([3, 2, 0], 3)
    print("DCG@3:", dcg)

    ndcg = ndcg_at_k([0, 2, 3], 3)
    print("NDCG@3:", ndcg)