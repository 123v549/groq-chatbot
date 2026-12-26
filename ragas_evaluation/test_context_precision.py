import asyncio

from ragas.metrics.collections import ContextPrecision

from ragas_evaluation.ragas_llm import evaluator_llm

context_precision=ContextPrecision(
    llm=evaluator_llm
)
# print("context precision metrics initialized successfully!")

async def evaluate_context_precision():
    
    result=await context_precision.ascore(
        
        user_input="how is python used in ai?",
        
        reference="python is used in ai.machine learning, and deep learning.",
        
        retrieved_contexts = [
            "Python supports machine learning.",
            "Python supports deep learning.",
            "Python supports natural language processing."
        ]
    )
    
    print("context precision score :",result.value)
    
if __name__=="__main__":
    asyncio.run(evaluate_context_precision())