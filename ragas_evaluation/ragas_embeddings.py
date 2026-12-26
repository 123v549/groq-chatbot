from ragas.embeddings import HuggingFaceEmbeddings

embeddings=HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

text="python is widely used in artificial intelligence."

vector=embeddings.embed_text(text)

print("Embedding dimensions:",len(vector))
print("first 5 values:",vector[:5])

print("Evaluator embeddings intialized successfully!")