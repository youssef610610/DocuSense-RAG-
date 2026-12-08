# Re-running the Member 5 generation evaluation

```bash
export LLM_PROVIDER=openai LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_MODEL=openai/gpt-oss-120b LLM_API_KEY=<key>
export LLM_MAX_OUTPUT_TOKENS=1500 LLM_REQUEST_DELAY_S=15 RAG_TOP_K=3 RAG_MIN_TOP_SCORE=0.673

python run_generation_eval.py --member3-dir "../member_3" --member4-dir "../Member_4/member_4"
python build_generation_tables.py
```

- The runner saves after every question and resumes from the CSV, so a Groq daily-limit stop (200K TPD) can be continued the next day with the same command.
- It refuses to start if `LLM_MAX_OUTPUT_TOKENS` is below 1500.
- `build_generation_tables.py` warns if results are incomplete or more than 20% of replies are `invalid_model_output`.
- Afterwards, copy the numbers from Table 3/4 into `error_analysis_report.md` (Sections 1-2) and remove the "pending" notes.
