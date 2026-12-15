This repo is ES-MemEval. We are adapting it to compare four memory systems
(Mem0, ReMe, Cognee, Graphiti) on the English EvoEmo data.
Rules:
- Only the question-answering task matters. Do not touch src/lib/dg or src/lib/sum.
- No local models. Every LLM and embedding call must go through an API.
- Make the smallest change that works. Do not refactor unrelated code.
- Never print or commit API keys. Read them from the secrets/ folder.
- After each task, list the files you changed and how to test them.