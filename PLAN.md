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
The 2,000-token cap applies only to memory text returned by Mem0, ReMe, Cognee and Graphiti. Full history is sent uncapped.

## Memory system settings (added 16 Dec, before any memory results)
Memory systems are called directly over HTTP on local services. Each
system stores its data in its own kept folder under memory_store/. The
Emobot web app and database are not used.
Scope: one per seeker per system, labelled bench_<system>_<seeker> in
results. The ID sent to the service is prod_<system>_u0_c<seeker number>
(e.g. prod_mem0_u0_c17), because Emobot's services only accept that
format. All of a seeker's sessions go into that one scope, in order.
Writes follow Emobot: seeker (user) messages only, one message per write.
Emobot's crisis-tier skip is not applied.
Timestamps follow Emobot: the session date goes to Graphiti and Cognee;
Mem0 and ReMe get none.
Recall follows Emobot's lab adapter: up to 5 results x 400 characters.
The 2,000-token cap stays as a safety limit.
Ingestion time per seeker and recall latency per question are recorded.

## Added 16 Dec, after Mem0 results
Secondary: mean score excluding abstention questions, because no_memory
scores 2.0 on abstention and about 0 elsewhere.

## Relaxed recall (added 16 Dec, after Mem0, ReMe and Cognee results)
Exploratory. The Emobot-settings results above stay the primary result
and the winner rule applies only to them.
New conditions: mem0_relaxed, reme_relaxed, cognee_relaxed and
graphiti_relaxed. They reuse the stores already built; nothing is
re-ingested.
Recall: request up to 30 results, no per-result character limit, then
trim the memory text to the existing 2,000-token cap.
Everything else is unchanged: same questions, answer model, prompt,
judge and scoring.
## Deviations and failures (added 17 Dec, after results)
- Relaxed recall sent limit=20 (Mem0) and top_k=20 (ReMe), not 30,
  because Emobot's request schemas reject values above 20. ReMe's
  reranker still returns at most five items. Cognee and Graphiti fix
  the count at five server-side.
- Graphiti had four recall failures (p12_conv_14 questions 2-5: three
  HTTP 500, one timeout). They stay scored 0, as the rules above say.
  No rerun was done: the maximum effect on the mean is +0.025, which
  cannot change Graphiti's rank.
- reme_relaxed has one judge_failed row, left blank. Its mean and
  intervals use the 323 graded questions.
