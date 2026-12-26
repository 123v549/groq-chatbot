evaluation_data = [
    {
        "user_input": "How is Python used in AI?",
        "retrieved_contexts": [
            "Python is widely used in artificial intelligence.",
            "Python is used in machine learning.",
            "Python is used in deep learning."
        ],
        "response": "Python is widely used in AI applications.",
        "reference": "Python is used in AI, machine learning, and deep learning."
    },
    
    
    {
        "user_input": "What is machine learning?",
        "retrieved_contexts": [
            "Machine learning is a branch of AI.",
            "Machine learning enables systems to learn patterns from data."

        ],
        "response": "Machine learning is a branch of artificial intelligence.",
        "reference": "Machine learning is a branch of AI that enables systems to learn from data."
    },
    
    {
        "user_input": "What does deep learning use?",
        "retrieved_contexts": [
            "Deep learning uses neural networks."
          ],
        "response": "Deep learning uses neural networks.",
        "reference": "Deep learning uses neural networks to learn patterns from data."
    }
    
]

# print("total evaluation examples:",len(evaluation_data))
# print(evaluation_data[0])