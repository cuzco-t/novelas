"""Command-line interface for AI Novel Studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_novel_studio.pipeline import ORDERED_STAGES, generate_novel, regenerate_shot, run_single_stage
from ai_novel_studio.stages.stage00_diagnostics import run_diagnostics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-novel-studio",
        description="Generador automatizado de mininovelas audiovisuales verticales con IA open-weights.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diag = sub.add_parser("diagnose", help="Ejecutar diagnóstico de hardware/entorno (Etapa 0).")
    p_diag.add_argument("--storage-dir", default="./projects", help="Directorio para verificar espacio en disco.")

    p_run = sub.add_parser("run", help="Ejecutar el pipeline completo o hasta una etapa específica.")
    p_run.add_argument("--config", required=True, help="Ruta al archivo YAML de configuración.")
    p_run.add_argument("--no-resume", action="store_true", help="Ignorar caché previa y regenerar.")
    p_run.add_argument(
        "--stage",
        choices=ORDERED_STAGES,
        default=None,
        help="Opcional: detener después de completar la etapa indicada.",
    )

    p_regen = sub.add_parser("regenerate-shot", help="Regenerar un plano individual y reensamblar el episodio.")
    p_regen.add_argument("--config", required=True, help="Ruta al archivo YAML de configuración.")
    p_regen.add_argument("--episode", type=int, required=True, help="Número de episodio (1-indexado).")
    p_regen.add_argument("--shot", required=True, help="Identificador del plano (ej. ep001_shot002).")
    p_regen.add_argument(
        "--regenerate-image",
        action="store_true",
        help="También regenerar la imagen inicial del plano (por defecto reutiliza la aprobada).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "diagnose":
        diag = run_diagnostics(Path(args.storage_dir))
        print(diag.model_dump_json(indent=2))
        return 0

    if args.command == "run":
        resume = not args.no_resume
        if args.stage:
            result = run_single_stage(args.config, stage_name=args.stage, resume=resume)
        else:
            result = generate_novel(args.config, resume=resume)
        summary = {
            "project_dir": result.get("project_dir"),
            "exported_videos": result.get("exported_videos", []),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.command == "regenerate-shot":
        out = regenerate_shot(
            config_path=args.config,
            episode_number=args.episode,
            shot_id=args.shot,
            regenerate_image=args.regenerate_image,
        )
        print(json.dumps({"regenerated_shot": args.shot, "exported_video": str(out) if out else None}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
