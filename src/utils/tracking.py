def build_emissions_tracker(enabled: bool, output_dir: str, project_name: str):
    if not enabled:
        return None

    try:
        from codecarbon import EmissionsTracker
    except ImportError:
        print("CodeCarbon nao esta instalado. Rodando sem rastreamento de emissoes.")
        return None

    return EmissionsTracker(
        project_name=project_name,
        output_dir=output_dir,
        save_to_file=True,
        log_level="error",
    )
