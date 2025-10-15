from transformers import AutoTokenizer, AutoModelForCausalLM
from RAG.tokenization import retrieve_context_for_question
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")

def answer_from_context(question: str, context_text: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise and concise AI assistant. "
                "Your task is to answer the user's question exactly based on the provided context and your knowledge."
            )
        },
        {
            "role": "user",
            "content": f"""
    CONTEXT:
    ---
    {context_text}
    ---

    QUESTION:
    {question}

    Answer the question as precisely as possible.
    """
        }
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        min_length=75,
        num_beams=5,
        early_stopping=True,
        no_repeat_ngram_size=3,
        eos_token_id=tokenizer.eos_token_id
    )
    
    response_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return response_text

while True:
    question = input("Enter the question: ").strip()
    if not question:
        continue

    retrieved_data = retrieve_context_for_question(question)
    
    if not retrieved_data.strip():
        print("No context retrieved.")
    else:
        answer = answer_from_context(question, retrieved_data)
        print("\nComprehensive Answer:\n")
        print(answer)
        print("\n" + "="*80 + "\n")
