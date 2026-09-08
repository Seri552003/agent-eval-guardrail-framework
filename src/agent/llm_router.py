"""
WEEK 2 (stub — not yet implemented in this snapshot).

Planned scope: a get_llm_client(model_key) factory that swaps between
AnthropicLLMClient ("claude-haiku-4-5"), OpenAILLMClient ("gpt-4o-mini"),
and GroqLLMClient ("llama-3.1-8b-instant") behind the same BaseLLMClient
interface defined in agent/llm_client.py, so nodes.py can run unmodified
against any of the three backends. See README.md > Roadmap.
"""
