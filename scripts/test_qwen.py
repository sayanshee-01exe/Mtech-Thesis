from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "qwen2.5-vl-3b-instruct"
IMAGE_PATH = ROOT / "data/images/bottles_5drinks.png"

# Safer visual-token limits for Apple Silicon / MPS
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 512 * 28 * 28

# Extra image-size guard before Qwen preprocessing
MAX_IMAGE_SIDE = 1280

# Keep generation short for the first test
MAX_NEW_TOKENS = 192


def main():
    # ------------------------------------------------------------
    # 1. DEVICE
    # ------------------------------------------------------------
    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    print("=" * 70)
    print("QWEN2.5-VL LOCAL TEST")
    print("=" * 70)

    print(f"\nDevice: {device}")
    print(f"Dtype: {dtype}")
    print(f"Model directory: {MODEL_DIR}")

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model folder does not exist:\n{MODEL_DIR}"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Image does not exist:\n{IMAGE_PATH}"
        )

    # ------------------------------------------------------------
    # 2. LOAD MODEL
    # ------------------------------------------------------------
    print("\nLoading Qwen2.5-VL-3B-Instruct...")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model = model.to(device)
    model.eval()

    print("Model loaded successfully.")

    # ------------------------------------------------------------
    # 3. LOAD PROCESSOR
    #
    # min_pixels / max_pixels limit how many visual tokens Qwen
    # creates from the input image. This is important on a Mac
    # because very large images can produce huge attention tensors.
    # ------------------------------------------------------------
    print("\nLoading processor...")

    processor = AutoProcessor.from_pretrained(
        MODEL_DIR,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )

    print("Processor loaded successfully.")

    # ------------------------------------------------------------
    # 4. LOAD IMAGE
    # ------------------------------------------------------------
    image = Image.open(IMAGE_PATH).convert("RGB")

    print(f"\nOriginal image size: {image.size}")

    # Preserve aspect ratio and only shrink if necessary.
    image.thumbnail(
        (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
        Image.Resampling.LANCZOS,
    )

    print(f"Image size sent to Qwen: {image.size}")

    # ------------------------------------------------------------
    # 5. BUILD MULTIMODAL MESSAGE
    # ------------------------------------------------------------

    question = "Suggest the cheapest drink that can quench my thirst."
    

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": question,
                },
            ],
        }
    ]

    # ------------------------------------------------------------
    # 6. APPLY QWEN CHAT TEMPLATE
    # ------------------------------------------------------------
    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\nPrompt created.")

    # ------------------------------------------------------------
    # 7. PROCESS IMAGE + TEXT
    # ------------------------------------------------------------
    inputs = processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    # Move tensors explicitly.
    inputs = {
        key: value.to(device)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in inputs.items()
    }

    print("\nInput tensor information:")

    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            print(
                f"  {key}: "
                f"shape={tuple(value.shape)}, "
                f"dtype={value.dtype}, "
                f"device={value.device}"
            )

    # ------------------------------------------------------------
    # 8. GENERATE
    # ------------------------------------------------------------
    print("\nGenerating response...")

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )

    # model.generate() returns input tokens + newly generated tokens.
    # Remove the input portion before decoding.
    input_length = inputs["input_ids"].shape[1]

    generated_ids_trimmed = generated_ids[:, input_length:]

    # ------------------------------------------------------------
    # 9. DECODE OUTPUT
    # ------------------------------------------------------------
    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print("\n" + "=" * 70)
    print("QWEN OUTPUT")
    print("=" * 70)
    print()
    print(output)
    print()

    # ------------------------------------------------------------
    # 10. CLEAN UP MPS MEMORY
    # ------------------------------------------------------------
    del generated_ids
    del generated_ids_trimmed
    del inputs

    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()