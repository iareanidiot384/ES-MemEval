Data: data/evo_emo.json (English). 3 seekers chosen with random seed 42.
Conditions: no memory, full history, Mem0, ReMe, Cognee, Graphiti.
Answer model: deepseek-flash  Judge model: gpt-6.2-sol  Temperature 0.
Memory text cap: 2,000 tokens. Each system uses its current Emobot settings.
Primary metric: mean judge score (0-2) over all questions.
Secondary: score per capability, abstention, latency, tokens, ingestion time.
Errors or empty answers score 0 and are kept.
Winner: highest mean, only if the 95% paired-bootstrap interval of its gap
to the runner-up excludes zero. Otherwise a tie.
deepseek-flash runs with reasoning_effort "none" so temperature 0 applies.
gpt-6.2-sol rejects temperature=0, so the judge runs at its default temperature.
Judge: each answer is graded 3 times; the score is the median. (Noise check on p12: 6 of 106 full_history scores changed between two gradings.)