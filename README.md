# AI Novel Studio

Generador automatizado, modular y reproducible de mininovelas audiovisuales verticales (formato 9:16) mediante modelos open-weights ejecutables en **Google Colab**.

## Estado de Verificación (Transparencia Técnica)

| Ámbito | Estado | Detalle |
|---|---|---|
| **Código implementado** | Completo (Etapas 0–11) | Configuración YAML, contratos Pydantic, persistencia atómica y `manifest.json`, gestión secuencial de VRAM, 12 etapas del pipeline, CLI y `notebooks/generate_novel.ipynb`. |
| **Probado localmente (CPU/Windows)** | Verificado con `pytest` | Validación de YAML/Pydantic, detección de hardware y perfiles (`low_vram` / `standard` / `high_quality` sin asumir BF16 en T4), preservación literal de guion del usuario, generación de biblia y storyboard 9:16, caché/reanudación de `manifest.json`, métricas reales WER/CER y similitud de histograma RGB, generación SRT y ejecución end-to-end en modo `dry_run`. |
| **Pendiente de validar en Google Colab GPU** | Listo para ejecución en Colab | Descarga e inferencia real de pesos (`Qwen/Qwen3-4B`, `SDXL + IP-Adapter Plus Face` / `Qwen-Image` + `Qwen-Image-Edit`, `Qwen3-TTS VoiceDesign`, `Chatterbox LatAm Spanish`, `LTX-Video` / `Wan2.2-TI2V-5B`, `Faster-Whisper`) y montaje final MP4 con `ffmpeg` en runtime Colab GPU (T4 / L4 / A100). |

## Arquitectura y Estructura

```text
├── configs/
│   └── pilot_korean_heir.yaml     # Caso de prueba de aceptación (piloto ~30s)
├── docs/
│   └── compatibility_matrix.md    # Matriz técnica, VRAM y licencias verificadas
├── assets/audio/catalog.json      # Catálogo CC0/dominio público (con respaldo procedural CC0)
├── notebooks/
│   └── generate_novel.ipynb       # Punto de entrada Google Colab (10 secciones)
├── src/ai_novel_studio/
│   ├── config.py                  # Configuración YAML + Pydantic
│   ├── schemas.py                 # Contratos estrictos JSON entre etapas
│   ├── persistence.py             # Escrituras atómicas, hashes SHA-256, manifest.json, sync Drive
│   ├── resource_manager.py        # Carga bajo demanda, liberación VRAM, manejo OOM
│   ├── licenses.py                # Registro verificado y exportación reports/licenses.json
│   ├── pipeline.py                # generate_novel(), run_single_stage(), regenerate_shot()
│   ├── cli.py                     # CLI (diagnose, run, regenerate-shot)
│   └── stages/                    # stage00_diagnostics.py .. stage11_postprod.py
└── tests/                         # Suite de pruebas unitarias e integración local
```

## Uso Rápido

### 1. Desarrollo y pruebas locales (sin GPU)

```bash
uv venv --python 3.11
uv pip install -r requirements-core.txt
uv pip install -e .
uv run pytest
```

Ejecutar diagnóstico o prueba estructural (`dry_run`) desde CLI:

```bash
uv run ai-novel-studio diagnose
uv run ai-novel-studio run --config configs/pilot_korean_heir.yaml --stage stage05_storyboard
```

### 2. Ejecución real en Google Colab

1. Sube o clona este repositorio en Google Colab con acelerador **GPU** (T4 gratuita, L4 o A100).
2. Abre [`notebooks/generate_novel.ipynb`](notebooks/generate_novel.ipynb).
3. Ejecuta las secciones 1 a 9 secuencialmente. El sistema detectará automáticamente la GPU, seleccionará el perfil adecuado (`low_vram` en T4, `standard` en L4/24GB, `high_quality` en A100/40GB+), descargará solo modelos compatibles y sincronizará cada etapa completada con Google Drive.

## Limitaciones Documentadas en el MVP

- **Sincronización labial en T4 (`low_vram`):** `Wan 2.2 S2V 14B` excede la VRAM de una T4 (15 GB). Si `MuseTalk` no está instalado en el entorno, el pipeline genera clips reales I2V con audio de diálogo superpuesto y registra explícitamente `lip_sync_applied: false` y `lip_sync_limitation` en `storyboard.json`, `quality_report.json` y `performance_summary.md`.
- **BF16 en T4:** Se desactiva automáticamente al comprobar `compute_capability < 8.0` (Turing SM 7.5), usando `float16` y los modelos T4-compatibles (`SDXL + IP-Adapter Plus Face` + `LTX-Video`).
- **FramePack:** Documentado como opción manual en [`docs/compatibility_matrix.md`](docs/compatibility_matrix.md), no activado por defecto debido a las restricciones geográficas de la licencia de pesos de HunyuanVideo (UE/UK/Corea del Sur).
