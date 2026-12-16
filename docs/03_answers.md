# Step 3: cited answers

**Goal:** write an answer that uses only the retrieved passages and shows its sources.

1. `rag/answer.py` retrieves the top 5 candidates with up to 3 passages each.
2. Each passage goes into the prompt with its label, for example `[13836471, experience]`.
3. The prompt requires a citation after every claim and forbids outside knowledge.
4. If the passages do not answer the question, the LLM must reply "not found in the CVs". If nothing was retrieved,
   the LLM is not called at all.

`rag/llm_client.py` sends the prompt to Groq, Gemini or Ollama (`LLM_PROVIDER` in `.env`). It spaces the calls, waits
when the provider asks for it, and can switch to a second provider (`LLM_FALLBACK_PROVIDER`).

## Likely questions

- **How are hallucinations limited?** Only retrieved passages are in the prompt, the temperature is 0, and the citations
  are measured in step 6.
- **Is a citation always right?** Not guaranteed: the prompt asks for it, the code does not block a wrong one. That is
  why the benchmark reports citation validity.
- **Can it run without an external service?** Yes, with Ollama, which keeps the CV text on the machine.
