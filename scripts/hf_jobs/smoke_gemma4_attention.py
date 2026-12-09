import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from halo.models.attention.selection import resolve_build_attn_implementation


MODEL_ID = "google/gemma-4-E2B-it"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Run the Gemma attention smoke on a CUDA-enabled HF Job")

    config = AutoConfig.from_pretrained(MODEL_ID)
    attention = resolve_build_attn_implementation(config, "sdpa")
    print(f"Gemma 4 attention implementation: {attention}", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation=attention,
    ).to("cuda")
    model.eval()

    prompt = processor.apply_chat_template(
        [{"role": "user", "content": "Reply with one number: 1.0"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[prompt], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=8)
    answer = processor.decode(
        output[0, inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )
    print(f"Generated response: {answer}", flush=True)


if __name__ == "__main__":
    main()
