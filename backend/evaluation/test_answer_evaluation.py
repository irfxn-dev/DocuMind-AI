from answer_evaluation import evaluate_answer

question = "What is self-attention?"

expected_answer = (
    "Self-attention allows each position in a sequence "
    "to attend to other positions in the same sequence."
)

generated_answer = (
    "Self-attention allows each position in a sequence "
    "to attend to other positions in the same sequence. "
    "It is used in the Transformer encoder. (Page 5)"
)

context = """
The encoder contains self-attention layers.
In a self-attention layer, all keys, values and queries
come from the same place, the output of the previous
layer in the encoder.
"""

expected_pages = [5]

results = evaluate_answer(
    question=question,
    generated_answer=generated_answer,
    expected_answer=expected_answer,
    context=context,
    expected_pages=expected_pages
)

print("\n========== ANSWER EVALUATION ==========")

for metric, score in results.items():
    print(f"{metric}: {score}")

print("=======================================")
