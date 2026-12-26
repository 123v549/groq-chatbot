import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from pydantic import BaseModel

# print("imports successfull!")

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

# print("API KEY LOADED:",api_key is not None)
"""
client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)
"""
client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    timeout=60.0,
    max_retries=2
)

# print("Groq API client created successfully!")

evaluator_llm=llm_factory(
    model="openai/gpt-oss-20b",
    client=client
)

# print("RAGAS LLM judge initialized succesfully!")

class JudgeResponse(BaseModel):
    answer:str
    
async def test_ragas_llm():
    
    response=await evaluator_llm.agenerate(
        prompt="what is python? answer in one sentence.",
        response_model=JudgeResponse
    )
    
    print("RAGAS LLM response:")
    print(response.answer)
    
# asyncio.run(test_ragas_llm())


async def test_groq():
    response = await client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": "what is python? answer in one sentence.",
            }
        ],
    )
    print("Groq response:")
    print(response.choices[0].message.content)
    
# asyncio.run(test_groq())

if __name__ == "__main__":
    asyncio.run(test_groq())
    print("\n--------------------\n")
    asyncio.run(test_ragas_llm())


"""
async def main():

    await test_groq()

    print("\n--------------------\n")

    await test_ragas_llm()


if __name__ == "__main__":
    asyncio.run(main())
    
"""    