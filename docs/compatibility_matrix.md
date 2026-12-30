# Matriz de Compatibilidad Técnica y Licencias — AI Novel Studio

Este documento consolida la validación técnica de la **Fase 1** a partir de la documentación oficial de cada repositorio y página de Hugging Face. Sirve como referencia para los perfiles de ejecución (`low_vram`, `standard`, `high_quality`) y para el informe automático `reports/licenses.json`.

## 1. Perfiles de Hardware en Google Colab

| Perfil | GPU típica | Arquitectura CUDA | VRAM | Precisión nativa recomendada | Notas clave |
|---|---|---|---|---|---|
| `low_vram` | NVIDIA T4 (Colab gratuito) | Turing (SM 7.5) | 15–16 GB | `float16` (**sin BF16 nativo**) | Requiere cuantización 4-bit (LLM), CPU offloading y modelos ligeros para imagen/vídeo. |
| `standard` | NVIDIA L4 / RTX 3090 / 4090 | Ada / Ampere (SM 8.6–8.9) | 22–24 GB | `bfloat16` | Soporta Qwen-Image/Edit con offloading/4-bit y Wan 2.2 TI2V 5B con offloading. |
| `high_quality` | NVIDIA A100 / H100 | Ampere / Hopper (SM 8.0–9.0) | 40–80 GB | `bfloat16` | Soporta Wan 2.2 TI2V 5B sin offloading y Wan 2.2 S2V 14B (en 80 GB o con offloading). |

> **Advertencia sobre T4:** Las GPUs NVIDIA T4 (arquitectura Turing, compute capability 7.5) **no tienen soporte nativo de hardware para `bfloat16`**. El módulo `stage00_diagnostics.py` verifica `torch.cuda.is_bf16_supported()` y `major >= 8` antes de habilitar `bfloat16`, usando `float16` en T4.

## 2. Matriz de Modelos, Licencias y Requisitos

| Etapa | Modelo / Librería | ID oficial / Repo | Licencia Código | Licencia Pesos | VRAM mínima estimada | Perfiles compatibles | Limitaciones y alternativas |
|---|---|---|---|---|---|---|---|
| Narrativa y Storyboard | **Qwen3-4B** | `Qwen/Qwen3-4B` | Apache 2.0 | Apache 2.0 | ~4 GB (4-bit NF4) / ~9 GB (FP16/BF16) | `low_vram`, `standard`, `high_quality` | En `low_vram` usa `BitsAndBytesConfig(load_in_4bit=True)`. Se desactiva el modo pensamiento (`enable_thinking=False`) para salida JSON estricta. |
| Imagen base (preferente) | **Qwen-Image** | `Qwen/Qwen-Image` | Apache 2.0 | Apache 2.0 | ~16–24 GB (4-bit + CPU offload) / 60 GB+ sin offload | `standard`, `high_quality` | Modelo DiT 20B + Qwen2.5-VL. No recomendado sin cuantización agresiva en T4 15 GB. **No usar `Qwen-Image-2.1`** por cambio a Qwen Research License (no comercial). |
| Edición / Consistencia (preferente) | **Qwen-Image-Edit** | `Qwen/Qwen-Image-Edit` | Apache 2.0 | Apache 2.0 | ~16–24 GB (4-bit + CPU offload) | `standard`, `high_quality` | Condicionamiento dual (VAE + Qwen2.5-VL) vía `QwenImageEditPipeline` en `diffusers`. |
| Imagen + Consistencia (alternativa T4) | **SDXL Base 1.0 + IP-Adapter Plus Face** | `stabilityai/stable-diffusion-xl-base-1.0` + `h94/IP-Adapter` (`ip-adapter-plus-face_sdxl_vit-h.safetensors`) | Apache 2.0 (Diffusers/IP-Adapter) | CreativeML Open RAIL++-M (SDXL) / Apache 2.0 (IP-Adapter) | ~8–10 GB (FP16 + CPU offload) | `low_vram` | Compatible nativamente con FP16 en T4. Usa `CLIPVisionModelWithProjection` (`models/image_encoder`, ViT-H) para preservar identidad facial desde retrato de referencia. |
| Diseño de voces | **Qwen3-TTS VoiceDesign** | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Apache 2.0 | Apache 2.0 | ~5–6 GB | `low_vram`, `standard`, `high_quality` | Paquete `qwen-tts`. Genera voz sintética original desde descripción textual (`generate_voice_design`). |
| Síntesis vocal LatAm | **Chatterbox Multilingual LatAm Spanish** | `ResembleAI/Chatterbox-Multilingual-es-mx-latam` (`resemble-ai/chatterbox`) | MIT | MIT | ~4–6 GB | `low_vram`, `standard`, `high_quality` | Paquete `chatterbox-tts`. Usa `audio_prompt_path` para clonar la referencia sintética de Qwen3-TTS. Incluye marca de agua de procedencia Perth (no se elimina). Fallback: Qwen3-TTS independiente. |
| Vídeo TI2V (preferente) | **Wan 2.2 TI2V 5B** | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Apache 2.0 | Apache 2.0 | ~24 GB (con CPU offload, BF16) / 80 GB sin offload | `standard`, `high_quality` | Usa `WanImageToVideoPipeline` + `AutoencoderKLWan` (VAE en FP32). Soporta `704x1280` vertical a 24 FPS (`4n+1` frames). No es un modelo de sincronización labial. |
| Vídeo I2V (alternativa T4) | **LTX-Video** | `Lightricks/LTX-Video` | Apache 2.0 (Diffusers) | LTX-Video Community License (verificar umbral comercial vigente) | ~12–16 GB (con CPU/group offload, resolución reducida) | `low_vram` | Usa `LTXImageToVideoPipeline`. En T4 usar resolución vertical reducida (ej. `384x672` o `480x832`, múltiplos de 32) y `8n+1` frames (ej. 49 u 81). |
| Vídeo I2V (alternativa documentada) | **FramePack** | `lllyasviel/FramePack` | Apache 2.0 | Tencent Hunyuan Community License | ~6–12 GB | Opcional manual (`low_vram`) | **Restricción geográfica de pesos:** la licencia de HunyuanVideo excluye uso en UE, Reino Unido y Corea del Sur. No se activa por defecto; se documenta como opción manual. |
| Animación por audio / Lip-Sync (preferente) | **Wan 2.2 S2V 14B** | `Wan-AI/Wan2.2-S2V-14B` | Apache 2.0 | Apache 2.0 | ~40–80 GB | `high_quality` | Inviable en T4 15 GB. |
| Lip-Sync ligero (alternativa T4) | **MuseTalk** | `TMElyralab/MuseTalk` | MIT | MIT (dependencias de detección facial con licencias propias) | ~4–8 GB | `low_vram`, `standard` (opcional) | Inpainting en espacio latente en 1 paso. Si no está instalado en el entorno, el pipeline marca explícitamente `lip_sync_applied: false` sin fingir sincronización labial. |
| Transcripción / QA | **Faster-Whisper** | `SYSTRAN/faster-whisper` (`small` / `medium`) | MIT | MIT (Whisper weights) | ~1–2 GB (o CPU `int8`) | `low_vram`, `standard`, `high_quality` | Verifica diálogos generados mediante WER y CER reales contra el texto esperado. |
| Montaje y Audio | **FFmpeg / Pillow / OpenCV / SoundFile** | Binarios estándar / PyPI | LGPL/GPL (FFmpeg), HPND/Apache/BSD | N/A | CPU | Todos | Montaje MP4 H.264/AAC, ducking musical, normalización `loudnorm`, subtítulos SRT e incrustados. |

## 3. Conflictos de Dependencias Conocidos en Colab

1. **`qwen-tts` vs `chatterbox-tts` vs `diffusers`:** Pueden fijar versiones distintas de `transformers` o `numpy`. En Colab se recomienda instalar `qwen-tts` y `chatterbox-tts` sin sobreescribir `torch`/`torchaudio` de Colab, o ejecutar cada etapa vocal en un subproceso/entorno aislado si `pip check` reporta incompatibilidad.
2. **`flash-attn` en T4:** FlashAttention-2 requiere GPU Ampere o superior (SM >= 8.0). En T4 (SM 7.5) se debe usar `sdpa` o `eager` automáticamente.
