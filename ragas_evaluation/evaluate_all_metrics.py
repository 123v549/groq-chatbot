import os
import csv
import asyncio
import uuid

from ragas_evaluation.ragas_llm import evaluator_llm
from ragas_evaluation.ragas_embeddings import embeddings
from ragas_evaluation.ragas_dataset import evaluation_data 

from ragas.metrics.collections import(
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness
)

context_precision=ContextPrecision(
    llm=evaluator_llm
)

context_recall=ContextRecall(
    llm=evaluator_llm
)

faithfulness=Faithfulness(
    llm=evaluator_llm
)

answer_relevancy=AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=embeddings
)
answer_correctness=AnswerCorrectness(
    llm=evaluator_llm,
    embeddings=embeddings
)

def initialize_result_csv():
    
    file_path="ragas_evaluation/evaluation_results.csv"
    if not os.path.exists(file_path) or os.path.getsize(file_path)==0:
        
        with open(
            file_path,
            "w",
            newline="",
            encoding="utf-8"
        )as file:
            
            writer=csv.writer(file)
            
            writer.writerow([
                "Run_ID",
                "Example",
                "context_precision",
                "context_recall",
                "faithfulness",
                "answer_relevancy"
                "answer_correctness"
            ])


def save_results(run_id,example_number,scores):
    
    with open(
        "ragas_evaluation/evaluation_results.csv",
        "a",
        newline="",
        encoding="utf-8"
    )as file:
        
        writer=csv.writer(file)
        
        writer.writerow([
            run_id,
            example_number,
            scores["context_precision"],
            scores["context_recall"],
            scores["faithfulness"],
            scores["answer_relevancy"],
            scores["answer_correctness"]
        ])

async def evaluate_all_metrics():
    
    run_id=str(uuid.uuid4())[:8]
    
    initialize_result_csv()
    
    all_results=[]
    
    for sample in evaluation_data:
        
        scores={}
        
        # context precision
        precision_result=await context_precision.ascore(
            user_input=sample["user_input"],
            retrieved_contexts=sample["retrieved_contexts"],
            reference=sample["reference"]
        )
        scores["context_precision"]=precision_result.value
        
        # context recall
        recall_result=await context_recall.ascore(
            user_input=sample["user_input"],
            retrieved_contexts=sample["retrieved_contexts"],
            reference=sample["reference"]
        )
        scores["context_recall"]=recall_result.value
        
        # faithfullness
        faithfulness_result=await faithfulness.ascore(
            user_input=sample["user_input"],
            retrieved_contexts=sample["retrieved_contexts"],
            response=sample["response"]
        )
        scores["faithfulness"]=faithfulness_result.value
        
        # answer relevancy
        relevancy_result=await answer_relevancy.ascore(
            user_input=sample["user_input"],
            response=sample["response"]
        )
        scores["answer_relevancy"]=relevancy_result.value
        
        # answer correctness
        answer_correctness_result=await answer_correctness.ascore(
            
            user_input=sample["user_input"],
            response=sample["response"],
            reference=sample["reference"]
        )
        scores["answer_correctness"]=answer_correctness_result.value
        
        all_results.append(scores)
        
        save_results(
            run_id,
            len(all_results),
            scores
        )
        
    average_scores={}
    
    for metric in all_results[0]:
        metric_score=[
            result[metric]
            for result in all_results
        ]
        
        average_scores[metric]=(
            sum(metric_score)/len(metric_score)
        )
        
    print("\nAverage RAGAS scores:")
    
    for metric,score in average_scores.items():
        print(f"{metric}:{score:.4f}")    
        
  
    # with open("ragas_evaluation/evaluation_results.csv",
    #     "w",
    #     newline="",
    #     encoding="utf-8"
    #     )as file:
        
    #     writer=csv.writer(file)
        
    #     writer.writerow([
    #         "Example",
    #         "context_precision",
    #         "context_recall",
    #         "faithfulness",
    #         "answer_relevancy"
    #     ])
        
    #     for index,scores in enumerate(all_results,start=1):
                
    #             writer.writerow([
    #                 index,
    #                 scores["context_precision"],
    #                 scores["context_recall"],
    #                 scores["faithfulness"],
    #                 scores["answer_relevancy"]
    #             ])
     
        
    return all_results,average_scores

# if __name__=="__main__":
    
#     results,averages=asyncio.run(evaluate_all_metrics())
    
#     for index,scores in enumerate(results,start=1):
        
#         print(f"\nExample {index}")
        
#         for metric,score in scores.items():
#             print(f"{metric}:{score:4f}")

if __name__ == "__main__":

    results, averages = asyncio.run(evaluate_all_metrics())

    for index, example_scores in enumerate(results, start=1):

        print(f"\nExample {index}")

        for metric, score in example_scores.items():
            print(f"{metric}:{score:.6f}")


