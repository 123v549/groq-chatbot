from ragas_evaluation.practice_retrieval_metrics import(
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    ndcg_at_k
)
import chromadb
import csv

csv_file="ragas_evaluation/retrieval_evaluation_results.csv"
with open(csv_file,mode="w",newline="")as file:
    writer=csv.writer(file)
    writer.writerow([
        "Question",
        "precision@3",
        "Recall@3",
        "RR",
        "NDCG@3"
    ])

chroma_client=chromadb.Client()
collection=chroma_client.create_collection(name="rag_documents")
documents = [
    "Python is a programming language.",
    "Machine learning is a branch of AI.",
    "Python is widely used in artificial intelligence.",
    "Deep learning uses neural networks.",
    "Python supports machine learning and deep learning."
]

ids = ["1", "2", "3", "4", "5"]

collection.add(
    ids=ids,
    documents=documents
)
# Ground-truth relevant document IDs
evaluation_data = [
    {
        "question": "How is Python used in AI?",
        "relevant_ids": ["3", "5"]
    },
    {
        "question": "What is machine learning?",
        "relevant_ids": ["2"]
    },
    {
        "question": "What does deep learning use?",
        "relevant_ids": ["4"]
    },
    {
        "question": "What is Python?",
        "relevant_ids": ["1"]
    }
]


def retrieve_documents(question):
    results=collection.query(query_texts=[question],n_results=3)
    retrieved_ids=results["ids"][0]
    return retrieved_ids

all_precision_scores=[]
all_recall_scores=[]
all_rr_scores=[]
all_ndcg_scores=[]

for example in evaluation_data:
    question=example["question"]
    relevant_ids=example["relevant_ids"]
    
    retrieved_ids=retrieve_documents(question)
    
    precision=precision_at_k(retrieved_ids,relevant_ids,3)
    recall=recall_at_k(retrieved_ids,relevant_ids,3)
    rr=reciprocal_rank(retrieved_ids,relevant_ids)
    relevance_score=[
        1 if doc_id in relevant_ids else 0
        for doc_id in retrieved_ids
    ]
    ndcg=ndcg_at_k(relevance_score,3)
    
    with open(csv_file,mode="a",newline="")as file:
        writer=csv.writer(file)
        writer.writerow([
            question,
            precision,
            recall,
            rr,
            ndcg
        ])

    all_precision_scores.append(precision)
    all_recall_scores.append(recall)
    all_rr_scores.append(rr)
    all_ndcg_scores.append(ndcg)

    print("\nQuestion :",question)
    print("Retrieved IDs :",retrieved_ids)  
    print("Relevant IDs :",relevant_ids)  
    print("precision@3 :",precision)  
    print("recall@3 :",recall) 
    print("RR :",rr)
    print("relevance scores:",relevance_score)
    print("NDCG@# :",ndcg)

avg_precision=sum(all_precision_scores)/len(all_precision_scores)
avg_recall=sum(all_recall_scores)/len(all_recall_scores)
avg_mrr=sum(all_rr_scores)/len(all_rr_scores)
avg_ndcg=sum(all_ndcg_scores)/len(all_ndcg_scores)


with open(csv_file,mode="a",newline="")as file:
    writer=csv.writer(file)
    writer.writerow([])
    writer.writerow([
       "AVERAGE",
       avg_precision,
       avg_recall,
       avg_mrr,
       avg_ndcg 
    ])

print("\nAVERAGE EVALUATION SCORES:")
print("Average precision@3:",avg_precision)
print("Average Recall@3:",avg_recall)
print("Average MRR@3:",avg_mrr)
print("Average NDCG@3:",avg_ndcg)
    
    
mrr=sum(all_rr_scores)/len(all_rr_scores)
print("\nMEAN RECIPROCAL RANK:",mrr)
retrieved_ids=retrieve_documents(question)
