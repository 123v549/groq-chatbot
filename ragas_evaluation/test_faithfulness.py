import asyncio

from ragas.metrics.collections import Faithfulness

from ragas_evaluation.ragas_llm import evaluator_llm

faithfulness = Faithfulness(llm=evaluator_llm)

# print("faithfulness metrics initialized successfully!")

async def evaluate_faithfulness():
    
    result=await faithfulness.ascore(
        user_input="how is python used in ai",
        
        retrieved_contexts=["python is widely used in artificial intelligence"],
        
        response="Python is widely used in AI applications and was created in 1995."
    )
    
    print("Faithfulness ascore:",result.value)

if __name__=="__main__":
    asyncio.run(evaluate_faithfulness())