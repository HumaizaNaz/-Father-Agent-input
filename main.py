import asyncio
# import uuid  # For generating unique trace_id
from dotenv import load_dotenv
from pydantic import BaseModel
from agents import (
    Agent,
    RunConfig,
    Runner,
    # enable_verbose_stdout_logging,
    input_guardrail,
    InputGuardrailTripwireTriggered,
    GuardrailFunctionOutput,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
)
import os

# =================== ENV SETUP ===================
load_dotenv()
# enable_verbose_stdout_logging()
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is not set. Please ensure it is defined in your .env file."
    )

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
    )


# Create run_config instance
config = RunConfig(
    model=model,
    model_provider=external_client,
)



# -----------------------------
# Step 1: Father Guard Agent
# -----------------------------

class FatherResponse(BaseModel):
    message: str
    isTooCold: bool

father_guard_agent = Agent(
    name="Father Agent",
    instructions="""
        You are a father who does not allow the child to run the AC below 26°C.
        If the message mentions turning on the AC below 26°C, set isTooCold = true.
        Otherwise, allow it.
    """,
    output_type=FatherResponse
)

# -----------------------------
# Step 2: Guardrail Function
# -----------------------------

@input_guardrail
async def temperature_guardrail(ctx, agent, input_text: str) -> GuardrailFunctionOutput:
    result = await Runner.run(father_guard_agent, input_text, run_config=config)

    return GuardrailFunctionOutput(
        output_info=result.final_output.message,
        tripwire_triggered=result.final_output.isTooCold
    )

# -----------------------------
# Step 3: Child Agent
# -----------------------------

child_agent = Agent(
    name="Child Agent",
    instructions="You are a child who wants to turn on the air conditioner.",
    input_guardrails=[temperature_guardrail]
)

# -----------------------------
# Step 4: Run the Scenario
# -----------------------------

async def main():
    try:
        await Runner.run(child_agent, "I want to turn on the AC at 24°C.", run_config=config)
        print("AC turned on successfully.")
    except InputGuardrailTripwireTriggered:
        print("Guardrail Triggered: Father stopped you from turning on AC below 26°C.")

# -----------------------------
# Main Runner
# -----------------------------

if __name__ == "__main__":
    asyncio.run(main())
