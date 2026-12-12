EgyptTradeAI — PDF Intelligence targeted fix

Files in this package:
1) EgyptTradeAI_v22_Local_AI_OCR.py
2) rag_fast.py

What changed (PDF Knowledge Base / PDF Intelligence only):
- Retrieval is scoped to the selected PDF before ranking the best evidence pages.
- Up to 8 relevant evidence pages are passed to the local model.
- The PDF-only generation instruction requires Arabic, evidence-only answers, no unsupported additions, less repetition, and page references beside important claims.

What was intentionally not changed:
- AI Assistant code and behavior
- Database logic, other pages, local_generator.py, model files, and dependencies

Installation:
1) Make a backup copy of your current app file and rag_fast.py.
2) Extract these two files into the EgyptTradeAI project folder, replacing the files with the same names.
3) Keep your existing local_generator.py, models folder, llama.cpp folder, database.py, and other project files unchanged.
4) Restart Streamlit.

Validation performed:
- Both Python files pass Python syntax compilation.

Note:
The language model can still make mistakes. Check generated claims against the cited PDF pages, especially for technical comparisons and numerical results.
