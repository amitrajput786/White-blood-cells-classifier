# Jewellery try-on: which image model to use on free Kaggle GPUs

_Research date: 31 Dec 2026 · checked directly on the Hugging Face Hub and the Qwen blog_

## The task
Put a jeweller's product (necklace, earrings, set) from a **product photo** onto a **model photo**, keep the face, clothes and background, and match the design closely. That means the model must take **2+ reference images** (model photo + product photo) and edit.

## The hardware we have
**Kaggle free tier: 2× NVIDIA T4 (16 GB each, ~14.5 GB usable), ~30 GB RAM, ~30 GPU hours per week.**

What a T4 can't do (matters for choosing a model):
- no fast **bf16** maths (we run attention in fp16 as a workaround)
- no **FP8 / NVFP4** support (FP8/NVFP4 checkpoints don't help us)
- bitsandbytes **8-bit** maths fails on T4 (`cublasLt` error); **4-bit NF4** and **GGUF** work
- **one model must fit in ~29 GB total across both GPUs**, including working memory

Your laptop GPU (RTX 3050, 4 GB) is too small for any of these models.

## What we use today (working notebook)
| Part | Model | Size | Notes |
|---|---|---|---|
| Image model | Qwen-Image-Edit-2511, 4-bit (`ovedrive`) | 20B → 11.6 GB | non-commercial licence (the 4-bit copy) |
| Text encoder | Qwen2.5-VL-7B (4-bit) | ~6 GB | |
| Speed-up | Lightning 8-step LoRA | | |
| Result | ~10 min per image, good match, some fine detail lost | | |

## Candidates found (newest first)

| Model | Released | Image model size | Edit with refs? | Fits 2× T4? | Licence | Verdict |
|---|---|---|---|---|---|---|
| **Qwen-Image-3.5** | Dec 2026 | ? | yes, up to 10 | **no weights** | API only | ❌ not downloadable (Alibaba Model Studio / QwenCloud API only) |
| **MiniMax-H3-Image** | Nov 2026 | 33.1B + 66.7 GB text encoder | yes, up to 16 | ❌ ~135 GB total | MiniMax community | ❌ far too big |
| **FLUX 3 Image Klein** (`black-forest-labs/flux-3-image-klein`) | Nov 2026 | **5.6B** (11 GB bf16, GGUF Q8 6.1 GB) + Qwen3-VL-4B encoder (~8 GB) | **yes, up to 10**, plus bounding boxes | ✅ yes (GGUF/bf16 split) | **FLUX Kommunity: commercial outputs allowed if revenue < US$5M** | ⭐ **best candidate** |
| **Ideogram-4.6-dev** | Dec 2026 | unknown (gated; access not granted) | image-to-image | ? | gated | ❓ could not inspect (needs access request) |
| **Qwen-Image-2.1-Turbo** (`Qwen/Qwen-Image-2.1-Turbo`) | Sep 2026 | **7B** (14.2 GB bf16, GGUF Q8 7.6 GB) + Qwen3-VL-8B encoder (17.5 GB) | **yes, up to 10**, identity preserving | ✅ yes (split + 4-bit encoder) | Qwen Research: **non-commercial only** | ⭐ strong second, research use only |
| **FLUX.2 [klein] 4B** (`black-forest-labs/FLUX.2-klein-4B`) | Jan 2026 | **4B** (7.75 GB) + ~8 GB encoder | yes, multi-reference | ✅ easily (even 1 GPU) | **Apache-2.0 (fully commercial)** | ✅ safest for business, fastest; quality below the two above |
| FLUX.2 [klein] 9B | Jan 2026 | 9B | yes | ✅ with 4-bit/GGUF | non-commercial (gated) | ⚠️ gated, licence weaker than 4B |
| FLUX.2 [dev] | Nov 2025 | 32B | yes, up to 10 | ⚠️ only at 4-bit, slow | non-commercial | ❌ heavier than what we run now |
| LongCat-Image-Edit(-Turbo) | Dec 2025 / Feb 2026 | ~6B | single-image edit | ✅ | check | ⚠️ older, single reference |
| Qwen-Image-Edit-2511 (current) | Dec 2025 | 20B | yes, 2–3 refs | ✅ only at 4-bit | Apache-2.0 (original weights) | current baseline |

## Recommendation

### 1st choice to test: FLUX 3 Image Klein
- **Newest open editing model** (Nov 2026), built for editing with **up to 10 references** — exactly our "model photo + product photo" task.
- **5.6B image model**: about **3.5× smaller** than our 20B model, so it should be several times faster per image on T4 (estimate; must be measured).
- Can run in **near-full quality** (GGUF Q8, 6.1 GB, or bf16 split over both T4s) instead of the 4-bit we use now → **more fine detail** (granulation, beads, stone settings).
- **Licence fits your business:** commercial use of the generated images is allowed for companies under **US$5M revenue** (read the licence before selling).
- **Catches:**
  - It expects a **long, detailed scene caption**. BFL ships a 9B "prompt upsampler" (18.8 GB) that does not fit next to the model on Kaggle. Plan: use the model's **own text encoder (Qwen3-VL-4B-Instruct)** with BFL's published system prompt to write the caption, or our own detailed prompts.
  - Needs the newest diffusers (`ModularPipeline`) → a fresh Kaggle setup (new version pins, test again).
  - BFL's own numbers: 25–31 GB GPU memory at 1024×1024 without the upsampler → on 2× T4 we must use GGUF Q8 or a split, and maybe 768–896 px output.
  - Gated on Hugging Face: you must click "Agree" on the model page with your HF account first.

### 2nd choice: Qwen-Image-2.1-Turbo
- Same Qwen family as today, 7B, 8 steps built in, up to 10 references, better text encoder (Qwen3-VL-8B).
- Fits 2× T4 in **bf16 without compression** (transformer split over both GPUs, encoder in 4-bit).
- **Licence: research / non-commercial only** → good for demos, not for paid work.

### Safe commercial fallback: FLUX.2 [klein] 4B
- **Apache-2.0** (no revenue limit), small (4B), very fast, fits easily, works with diffusers today (`Flux2KleinPipeline`).
- Quality and detail matching are likely below FLUX 3 Klein and Qwen-2.1.

### Not usable
- **Qwen-Image-3.5**: no weights released, API only.
- **MiniMax-H3-Image**: ~135 GB of weights, impossible on Kaggle.

## Suggested next step
Build **one test notebook** that runs the same 3 test pairs (purple-saree model × emerald set, gold collar set, mangalsutra) with:
1. current Qwen-Image-Edit-2511 (baseline, already working),
2. **FLUX 3 Image Klein** (GGUF Q8),
3. Qwen-Image-2.1-Turbo,

and compare **time per image** and **how close the jewellery is** before switching the Studio page.

## Sources (Hugging Face model cards, read 31 Dec 2026)
- black-forest-labs/flux-3-image-klein (README, LICENSE: FLUX Kommunity v1.0), unsloth/flux-3-image-klein-GGUF (file sizes)
- Qwen/Qwen-Image-2.1, Qwen/Qwen-Image-2.1-Turbo (README, LICENSE: Qwen Research), unsloth/Qwen-Image-2.1-GGUF
- black-forest-labs/FLUX.2-klein-4B (README, Apache-2.0)
- MiniMaxAI/MiniMax-H3-Image (README: 33.1B DiT, 66.28 GB transformer, 66.7 GB text encoder)
- Muapi/Qwen-Image-3.5-API ("holds no model weights"), qwen.ai/blog?id=qwen-image-3.5 (links only to API/Model Studio)
- Qwen/Qwen-Image-Edit-2511, ovedrive/Qwen-Image-Edit-2511-4bit (current notebook)
