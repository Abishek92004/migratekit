"""Which model each agent role uses. Override any of them in .env,
for example MIGRATEKIT_MODEL_WORKER=openai/gpt-oss-20b"""
import os

# Groq retired the Llama models (Nov 2026); gpt-oss-20b also keeps the planner
# off the workers' gpt-oss-120b rate limit.
DEFAULT_MODELS = {
    "planner": "openai/gpt-oss-20b",
    "worker": "openai/gpt-oss-120b",
    "integrator": "openai/gpt-oss-20b",
    "light": "openai/gpt-oss-20b",
}


def model_for(role: str) -> str:
    return os.getenv(f"MIGRATEKIT_MODEL_{role.upper()}", DEFAULT_MODELS[role])