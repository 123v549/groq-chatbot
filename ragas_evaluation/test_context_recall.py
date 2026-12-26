import asyncio

from ragas.metrics.collections import ContextRecall

from ragas_evaluation.ragas_llm import evaluator_llm

context_recall=ContextRecall(
    llm=evaluator_llm
)

# print("Context Recall metrics initialized successfully!")

async def evaluate_context_recall():
    
    result=await context_recall.ascore(
        user_input="What does Python support in AI?",
        retrieved_contexts = [
            "Python supports machine learning.",
            "Python supports deep learning.",
            "Python supports natural language processing."
        ],
        reference="python supports machine learning,deep learning,natural language processing."
        
    )
    print("Context Recall score:",result.value)
    
if __name__=="__main__":
    asyncio.run(evaluate_context_recall())