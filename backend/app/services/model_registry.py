from app.schemas import ModelOption

MODEL_REGISTRY: list[ModelOption] = [
    ModelOption(
        label="Llama-2 7B Chat",
        provider="meta",
        hf_model_id="meta-llama/Llama-2-7b-chat-hf",
        default_techniques=["lora", "qlora"],
    ),
    ModelOption(
        label="Mistral 7B Instruct v0.2",
        provider="mistralai",
        hf_model_id="mistralai/Mistral-7B-Instruct-v0.2",
        default_techniques=["lora", "qlora"],
    ),
    ModelOption(
        label="Falcon 7B Instruct",
        provider="tiiuae",
        hf_model_id="tiiuae/falcon-7b-instruct",
        default_techniques=["lora"],
    ),
    ModelOption(
        label="Qwen 2.5 7B Instruct",
        provider="qwen",
        hf_model_id="Qwen/Qwen2.5-7B-Instruct",
        default_techniques=["lora", "qlora"],
    ),
    ModelOption(
        label="TinyLlama 1.1B Chat",
        provider="tinyllama",
        hf_model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        default_techniques=["lora", "qlora"],
    ),
]


def get_model_by_id(model_id: str) -> ModelOption:
    for model in MODEL_REGISTRY:
        if model.hf_model_id == model_id:
            return model
    raise ValueError(f"Unknown model id: {model_id}")
