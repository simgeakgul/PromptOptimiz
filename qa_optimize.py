import dspy

lm = dspy.LM("openai/llama3.2:1b", api_base="http://localhost:11434/v1", api_key="ollama")
dspy.configure(lm=lm)

class AnswerQuestion(dspy.Signature):
    """Answer concisely using only the context; return 'unknown' if absent."""
    question: str = dspy.InputField()
    context:  str = dspy.InputField()
    answer:   str = dspy.OutputField()

# ---- Module ----
class QA(dspy.Module):
    def __init__(self):
        super().__init__()
        self.pred = dspy.Predict(AnswerQuestion)
    def forward(self, question, context):
        return self.pred(question=question, context=context)

# ---- Run once ----
qa = QA()
out = qa(
    "Who wrote Pride and Prejudice?",
    "Pride and Prejudice is an 1813 novel by Jane Austen."
)
print(out.answer)  # should print: Jane Austen