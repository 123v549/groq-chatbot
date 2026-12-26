import asyncio

from ragas.metrics.collections import AnswerRelevancy

from ragas_evaluation.ragas_llm import evaluator_llm
from ragas_evaluation.ragas_embeddings import embeddings

answer_relevancy=AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=embeddings
)
# print("Answer relevancy metric initialized succesfully!")

async def evaluate_answer_relevance():
    
    result=await answer_relevancy.ascore(
        user_input="how is python used in ai.",
        
        response="Python was created by Guido van Rossum."
        
    )
    print("Answer relevancy score:",result.value)
    
if __name__=="__main__":
    asyncio.run(evaluate_answer_relevance())