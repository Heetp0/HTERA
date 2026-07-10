# AMD Hackathon Rules - Track 1 (HTERA)

## General Rules
- **Container Startup:** Must start and be ready within 60 seconds.
- **Response Time:** Per request must be under 30 seconds.
- **Language:** All responses must be in English.
- **No Hardcoding/Caching:** Do not hardcode or cache answers; evaluation uses unseen variants.
- **Image Architecture:** Must be linux/amd64.
- **Image Availability:** Container images must be publicly pullable at submission time.
- **Image Size:** Compressed size must not exceed 10GB.
- **Rate Limit:** Submissions are limited to 10 per hour per team.

## Track 1 Specific Rules
- **Input/Output:** Must read tasks from /input/tasks.json and write results to /output/results.json before exiting with exit code 0.
- **Runtime:** Maximum 10 minutes.
- **Environment Variables:** The harness injects FIREWORKS_API_KEY, FIREWORKS_BASE_URL, and ALLOWED_MODELS. Do NOT bundle a .env file with these values in your image.
- **API Routing:** All remote inference MUST go through FIREWORKS_BASE_URL. Calls bypassing this URL score zero tokens.
- **Allowed Models:** Only models listed in ALLOWED_MODELS are permitted.
- **Token Scoring:** Local models and tokens used locally count as ZERO for the final score.
- **Evaluation:** 
  1. Accuracy Gate (LLM-Judge evaluates intent).
  2. Token Efficiency (Fewer tokens = higher rank).
