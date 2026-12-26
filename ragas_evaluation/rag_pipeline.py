# import os
# import asyncio
# import uuid
# from dotenv import load_dotenv
# from groq import Groq 
# import chromadb

# from ragas_evaluation.evaluate_all_metrics import(
#     context_precision,
#     context_recall,
#     faithfulness,
#     answer_relevancy,
#     answer_correctness,
#     initialize_result_csv,
#     save_results
# )
import os
from dotenv import load_dotenv
from groq import Groq
import chromadb

# run_id=str(uuid.uuid4())[:8]
# initialize_result_csv()

load_dotenv()

groq_client=Groq(api_key=os.getenv("GROQ_API_KEY"))

chroma_client=chromadb.Client()

collection=chroma_client.create_collection(name="rag_documents")

documents = [
    "Python is a programming language.",
    "Machine learning is a branch of AI.",
    "Python is widely used in artificial intelligence.",
    "Deep learning uses neural networks.",
    "Python supports machine learning and deep learning.",
    "Machine learning enables systems to learn patterns from data."
]

metadatas = [
    {"topic": "python", "level": "Beginner"},
    {"topic": "machine_learning", "level": "Beginner"},
    {"topic": "python", "level": "Intermediate"},
    {"topic": "deep_learning", "level": "Intermediate"},
    {"topic": "python", "level": "Advanced"},
    {"topic": "machine_learning", "level": "Intermediate"}
]

ids = ["1", "2", "3", "4", "5","6"]

collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas
)
def retrieve_documents(question):
    results=collection.query(
        query_texts=[question],
        n_results=3
    )
    retrieved_documents=results["documents"][0]
    retrieved_ids=results["ids"][0]
    distances=results["distances"][0]    
    return retrieved_documents,retrieved_ids,distances

def filter_documents(documents,distances,threshold=0.9):
    filtered_documents=[]
    for document,distance in zip(documents,distances):
        if distance<=threshold:
            filtered_documents.append(document)
    return filtered_documents    
        
def build_context(filtered_documents):
    context="\n".join(filtered_documents)
    return context      

def generate_answer(question,context):
    if not context.strip():
        return "I don't have enough information to answer this question."
    
    prompt = f"""
    You are a helpful question-answering assistant.
    
    Instructions:
    1. Answer using only the provided context.
    2. Include all important information relevant to the question.
    3. Give a complete and clear answer.
    4. Do not skip important facts from the context.
    5. Do not add information that is not present in the context.
    6. If the answer is not available in the context,
       say "I don't have enough information."
    
    Context:
    {context}
    
    Question:
    {question}
    
    Answer:
    """
    
    response=groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    answer=response.choices[0].message.content
    
    return answer

def run_rag(question):
    
    retrieved_documents,retrieved_ids,distances=retrieve_documents(question)
    print("Retrieved IDs:", retrieved_ids)
    
    filtered_documents=filter_documents(retrieved_documents,distances)
    
    context=build_context(filtered_documents)
    
    answer=generate_answer(question,context)

    return {
        "user_input":question,
        "retrieved_contexts":filtered_documents,
        "response":answer
    }


"""
async def evaluate_rag_result(result):
    scores={}
    precision_result=await context_precision.ascore(
        user_input=result["user_input"],
        retrieved_contexts=result["retrieved_contexts"],
        reference=result["reference"]
    )
    scores["context_precision"]=precision_result.value
    
    recall_result = await context_recall.ascore(
        user_input=result["user_input"],
        retrieved_contexts=result["retrieved_contexts"],
        reference=result["reference"]
    )
    scores["context_recall"] = recall_result.value

    faithfulness_result = await faithfulness.ascore(
        user_input=result["user_input"],
        retrieved_contexts=result["retrieved_contexts"],
        response=result["response"]
    )
    scores["faithfulness"] = faithfulness_result.value

    relevancy_result = await answer_relevancy.ascore(
        user_input=result["user_input"],
        response=result["response"]
    )
    scores["answer_relevancy"] = relevancy_result.value
    
    correctness_result=await answer_correctness.ascore(
        user_input=result["user_input"],
        response=result["response"],
        reference=result["reference"]
    )
    scores["answer_correctness"]=correctness_result.value
    
    return scores

    

test_cases = [
    {
        "question": "How is Python used in AI?",
        "reference": "Python is used in AI, machine learning, and deep learning.",
        "relevant_ids": ["3", "5"]
    },
    {
        "question": "What is machine learning?",
        "reference": "Machine learning is a branch of AI that enables systems to learn patterns from data.",
        "relevant_ids": ["2"]
    },
    {
        "question": "What does deep learning use?",
        "reference": "Deep learning uses neural networks.",
        "relevant_ids": ["4"]
    },
    {
        "question": "What is Python?",
        "reference": "	Python is a programming language widely used in AI, machine learning, and deep learning..",
        "relevant_ids": ["1"]
    }
]

"""
# question = "What is machine learning?"

# retrieved_documents, retrieved_ids, distances = retrieve_documents(question)

# print("Retrieved IDs:", retrieved_ids)
# print("Retrieved Documents:", retrieved_documents)
# print("Distances:", distances)


"""
async def main():
    all_scores=[]
    
    for test_case in test_cases:
        
        question=test_case["question"]
        reference=test_case["reference"]
        
        result=run_rag(question)
        
        result["reference"]=reference
        
        scores=await evaluate_rag_result(result)
        
        all_scores.append(scores)
        save_results(run_id,test_cases.index(test_case)+1,scores)
        
        print("\n Question:",question)
        print("\n Generated answer: ",result["response"])
        print("\nREVALUATION scores:",scores)  

    avarage_scores={
        metric:sum(result[metric] for result in all_scores)/len(all_scores)
        for metric in all_scores[0]
    }
    # print("\n AVERAGE EVALUATION SCORES:")
    # print(avarage_scores)
        

    # print("\nALL EVALUATION result:")
    # print(all_scores)
    
if __name__ == "__main__":
    asyncio.run(main())
"""