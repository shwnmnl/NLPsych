"""Allowlisted package replay; configurations are data, never executable code."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash, json_safe

SUPPORTED = {
    "data_exploration",
    "scale_scoring",
    "reliability",
    "efa",
    "representation",
    "projection",
    "projection_robustness",
    "representation_comparison",
    "structure",
    "structure_stability",
    "structure_search",
    "prediction",
    "linguistic_descriptives",
}


def replay_capability(result):
    if result.analysis_type not in SUPPORTED:
        return {
            "status": "unsupported",
            "reason": "No validated package replay adapter is registered for this analysis type.",
        }
    if result.analysis_type == "prediction" and not {"predictor_definitions", "outcome"}.issubset(
        result.settings
    ):
        return {
            "status": "unsupported",
            "reason": "Prediction requires recorded predictor definitions and an outcome column.",
        }
    if result.analysis_type == "representation_comparison" and result.provenance.get(
        "external_labels"
    ):
        return {
            "status": "unsupported",
            "reason": "External cluster-label comparisons require replayable label inputs; these were not recorded.",
        }
    if result.analysis_type == "representation":
        revision = result.settings.get("revision")
        return {
            "status": "conditional",
            "reason": "Replay requires model files and compatible dependencies; "
            + (
                "an immutable model revision was not resolved."
                if revision in {None, "unknown", "default"}
                else "the recorded revision is requested."
            ),
        }
    if result.analysis_type == "linguistic_descriptives":
        return {
            "status": "conditional",
            "reason": "Surface measures replay without trained models; POS, syntax, and lemmas require the recorded compatible spaCy pipelines.",
        }
    return {
        "status": "supported",
        "reason": "Package replay is implemented; matching data, upstream analyses and compatible dependencies are required.",
    }


def _efa(frame, inputs, settings):
    from nlpsych.measures import ScaleSpec, exploratory_factor_analysis, prepare_items

    s = deepcopy(settings)
    specification = s.pop("scoring_spec", None)
    prepared = prepare_items(frame, ScaleSpec.from_dict(specification)) if specification else frame
    allowed = {
        "n_factors",
        "correlation",
        "item_types",
        "extraction",
        "rotation",
        "score_method",
        "parallel_iterations",
        "parallel_percentile",
        "seed",
        "cross_loading_cutoff",
        "maxiter",
        "tolerance",
    }
    result = exploratory_factor_analysis(
        prepared, inputs, **{key: value for key, value in s.items() if key in allowed}
    )
    result.settings["scoring_spec"] = specification
    result.provenance["input_hash"] = dataframe_hash(frame[list(inputs)])
    return result


def replay_analysis(project, configuration: dict, *, allow_model_downloads=False) -> AnalysisResult:
    """Rerun one saved configuration using current project inputs and saved parents.

    Returns a fresh result. It does not save the result, overwrite derived scores,
    execute configuration code, or mutate any existing saved analysis.
    """
    config = deepcopy(configuration)
    kind, settings = config.get("analysis_type"), config.get("settings", {})
    inputs, provenance = tuple(config.get("inputs", ())), config.get("provenance", {})
    if kind not in SUPPORTED:
        raise ValueError(f"Package replay is not implemented for analysis type {kind!r}.")
    frame = project.frame
    if set(inputs) - set(frame):
        raise ValueError(f"Replay inputs are missing: {sorted(set(inputs) - set(frame))}")
    project.refresh_staleness()
    used_parents = {}

    def upstream(identifier=None, *, expected=None):
        identifiers = provenance.get("analysis_dependencies", [])
        identifier = identifier or (identifiers[0] if len(identifiers) == 1 else None)
        entry = project.analyses.get(identifier)
        if entry is None or entry.stale:
            raise ValueError(f"A required upstream analysis {identifier!r} is missing or stale.")
        if expected and entry.analysis_type != expected:
            raise ValueError(f"Upstream analysis {identifier!r} must be a {expected} result.")
        used_parents[entry.id] = entry
        return entry

    if kind == "data_exploration":
        from nlpsych.data.exploration import build_exploration_panel
        from nlpsych.data.plotting import multipanel_figure

        panels = settings.get("panels")
        if panels:
            built = []
            for panel in panels:
                if panel.get("source") == "saved_analysis":
                    parent = upstream(panel.get("analysis_id"), expected="data_exploration")
                    figure = deepcopy(parent.result.figures.get("exploration"))
                    if figure is None:
                        raise ValueError(
                            "The saved Data figure does not contain a replayable figure."
                        )
                    built.append(
                        {
                            "figure": figure,
                            "tables": parent.result.tables,
                            "diagnostics": [],
                            "inputs": parent.result.inputs,
                            "n": int(parent.result.results.get("n_rows", len(frame))),
                        }
                    )
                else:
                    panel_appearance = {
                        **panel.get("appearance", {}),
                        "title": None,
                        "x_label": panel.get("x_label"),
                        "y_label": panel.get("y_label"),
                    }
                    built.append(build_exploration_panel(frame, panel, panel_appearance))
            figure = multipanel_figure(
                [panel["figure"] for panel in built],
                panel_titles=[
                    (
                        (f"{chr(65 + index)} · " if settings.get("panel_letters") else "")
                        + (panel.get("title") or panel.get("kind", "Panel"))
                        + (f"<br><sup>{panel['subtitle']}</sup>" if panel.get("subtitle") else "")
                    )
                    for index, panel in enumerate(panels)
                ],
                layout=settings.get("layout", "2×2"),
                appearance=settings.get("appearance", {}),
            )
            inputs = tuple(dict.fromkeys(column for panel in built for column in panel["inputs"]))
            tables = {
                f"panel_{index + 1}_{name}": table
                for index, panel in enumerate(built)
                for name, table in panel["tables"].items()
            }
            messages = [message for panel in built for message in panel["diagnostics"]]
            result = AnalysisResult(
                "data_exploration",
                inputs=inputs,
                settings=settings,
                results={
                    "n_rows": len(frame),
                    "panel_sample_sizes": [panel["n"] for panel in built],
                },
                diagnostics=[Diagnostic("exploration", message, "warning") for message in messages],
                figures={"exploration": figure},
                tables=tables,
                provenance={
                    "missingness": "Each panel records its own complete available observations.",
                    "schema_version": settings.get("schema_version", 2),
                },
            )
        else:
            legacy_settings = deepcopy(settings)
            if legacy_settings.get("kind") == "Correlation" and not legacy_settings.get(
                "variables"
            ):
                legacy_settings["variables"] = list(inputs)
            built = build_exploration_panel(frame, legacy_settings, settings.get("appearance", {}))
            result = AnalysisResult(
                "data_exploration",
                inputs=built["inputs"],
                settings=settings,
                results={"n_rows": len(frame)},
                diagnostics=[
                    Diagnostic("exploration", message, "warning")
                    for message in built["diagnostics"]
                ],
                figures={"exploration": built["figure"]},
                tables=built["tables"],
                provenance={
                    "missingness": "Pairwise complete finite numeric values where required.",
                    "regression_interval": "classical OLS confidence interval for mean response",
                },
            )
    elif kind == "linguistic_descriptives":
        from nlpsych.data import analyze_linguistic_descriptives
        from nlpsych.project import TextLanguage

        assignments = {
            column: TextLanguage(**record)
            for column, record in settings.get("assignments", {}).items()
        }
        options = {
            key: settings[key]
            for key in (
                "alpha_only",
                "drop_stopwords",
                "use_lemmas",
                "mattr_window",
                "mtld_threshold",
                "hdd_sample",
            )
            if key in settings
        }
        result = analyze_linguistic_descriptives(frame, assignments, **options)
    elif kind == "scale_scoring":
        from nlpsych.measures import ScaleSpec, score_scale

        result = score_scale(frame, ScaleSpec.from_dict(settings))
    elif kind == "reliability":
        from nlpsych.measures import ScaleSpec, reliability

        specification = settings.get("scoring_spec")
        result = reliability(
            frame,
            inputs,
            spec=ScaleSpec.from_dict(specification) if specification else None,
            omega=settings.get("omega", True),
            omega_if_deleted=settings.get("omega_if_deleted", False),
        )
    elif kind == "efa":
        result = _efa(frame, inputs, settings)
    elif kind == "representation":
        from nlpsych.language import (
            generate_representation,
            load_representation_model,
            preview_tokens,
        )

        revision = settings.get("revision")
        if revision in {None, "unknown", "default"}:
            revision = settings.get("requested_revision")
            if revision in {None, "unknown", "default"}:
                revision = None
        model, card = load_representation_model(
            settings["model_id"], revision=revision, local_files_only=not allow_model_downloads
        )
        if settings.get("maximum_length") is not None:
            model.max_seq_length = int(settings["maximum_length"])
        preview = preview_tokens(
            frame, inputs, model, model_id=settings["model_id"], revision=revision, card=card
        )
        result = generate_representation(
            preview,
            model,
            strategy=settings["strategy"],
            normalize=settings.get("normalize", True),
            acknowledge_truncation=provenance.get("truncation_acknowledged", False),
            substantial_fraction=provenance.get("substantial_fraction", 0.1),
            batch_size=provenance.get("batch_size", 32),
        )
    elif kind in {"projection", "projection_robustness"}:
        from nlpsych.language import fit_projection, projection_robustness

        parent = upstream(expected="representation")
        if kind == "projection":
            options = {
                key: settings[key]
                for key in (
                    "method",
                    "dimensions",
                    "seed",
                    "parameters",
                    "n_neighbors",
                    "diagnostic_metric",
                    "max_samples",
                )
                if key in settings
            }
            options["thresholds"] = settings.get("variance_thresholds", (0.5, 0.8, 0.9, 0.95))
            result = fit_projection(parent.result.results["embeddings"], **options)
        else:
            options = {
                key: settings[key]
                for key in (
                    "method",
                    "seeds",
                    "parameter_sets",
                    "max_samples",
                    "n_neighbors",
                    "metric",
                )
                if key in settings
            }
            result = projection_robustness(parent.result.results["embeddings"], **options)
        result.results["metadata"] = parent.result.results["metadata"].copy()
    elif kind == "representation_comparison":
        from nlpsych.language import compare_representations

        identifiers = provenance.get("analysis_dependencies", [])
        names = settings.get("representation_names", [])
        if len(names) != len(identifiers) or len(names) < 2:
            raise ValueError(
                "Representation comparison requires ordered parent identifiers and names."
            )
        if provenance.get("external_labels") or settings.get("labels"):
            raise ValueError(
                "External cluster labels are not replayable without recorded label inputs."
            )
        result = compare_representations(
            {
                name: upstream(identifier, expected="representation").result
                for name, identifier in zip(names, identifiers)
            },
            **{
                key: settings[key]
                for key in ("n_neighbors", "max_samples", "seed")
                if key in settings
            },
        )
    elif kind == "structure":
        from nlpsych.structure import fit_structure

        parent = upstream(provenance.get("representation_analysis_id"), expected="representation")
        source = parent.result.results
        positions = (
            provenance.get("sample_positions")
            if provenance.get("perturbation") == "bootstrap"
            else None
        )
        result = fit_structure(
            source["texts"],
            source["embeddings"],
            source["metadata"],
            settings=settings,
            representation_id=parent.id,
            inputs=inputs,
            sample_positions=positions,
            reference_id=provenance.get("reference_structure_analysis_id"),
        )
    elif kind == "structure_search":
        from nlpsych.structure import search_solutions

        parent = upstream(provenance.get("representation_analysis_id"), expected="representation")
        source = parent.result.results
        result = search_solutions(
            source["texts"],
            source["embeddings"],
            source["metadata"],
            settings=settings["base_settings"],
            min_cluster_sizes=settings["min_cluster_sizes"],
            seeds=settings["seeds"],
            representation_id=parent.id,
            inputs=inputs,
        )
    elif kind == "structure_stability":
        from nlpsych.structure import run_stability

        parent = upstream(provenance.get("reference_structure_analysis_id"), expected="structure")
        result = run_stability(
            parent.result,
            settings["reruns"],
            reference_id=parent.id,
            max_embedding_bytes=settings.get("max_embedding_bytes", 512 * 1024**2),
        )
    else:
        from nlpsych.prediction import (
            CVConfig,
            ModelConfig,
            build_predictor_blocks,
            evaluate_prediction,
        )

        if not {"predictor_definitions", "outcome"}.issubset(settings):
            raise ValueError(
                "Prediction replay requires predictor_definitions and outcome in the saved configuration."
            )
        definitions = settings["predictor_definitions"]
        outcome = settings["outcome"]

        def depends_on_outcome(column):
            if column == outcome:
                return True
            derived = project.derived_variables.get(column)
            return bool(derived and any(depends_on_outcome(source) for source in derived.inputs))

        if any(
            depends_on_outcome(column)
            for definition in definitions.values()
            for column in definition.get("variables", [])
        ):
            raise ValueError("Predictors cannot contain the outcome or variables derived from it.")
        representations = {
            identifier: upstream(identifier, expected="representation")
            for definition in definitions.values()
            for identifier in definition.get("representations", [])
        }
        blocks = build_predictor_blocks(
            frame,
            definitions,
            representations=representations,
            derived_variables=project.derived_variables,
        )
        model_settings = deepcopy(settings.get("model", {}))
        if settings.get("resolved_search_space"):
            model_settings["parameter_grid"] = settings["resolved_search_space"]
        options = {
            key: settings[key]
            for key in (
                "task",
                "n_permutations",
                "permutation_scheme",
                "exchangeability_confirmed",
                "primary_metric",
                "bootstrap_iterations",
                "confidence",
                "correction",
                "correction_family",
                "positive_class",
            )
            if key in settings
        }
        group, permutation_block = settings.get("group"), settings.get("permutation_block")
        result = evaluate_prediction(
            blocks,
            frame[settings["outcome"]],
            cv=CVConfig(**settings.get("cv", {})),
            model=ModelConfig(**model_settings),
            groups=frame[group] if group else None,
            blocks_for_permutation=frame[permutation_block] if permutation_block else None,
            **options,
        )
        result.settings.update(
            {
                key: settings[key]
                for key in ("predictor_definitions", "outcome", "group", "permutation_block")
                if key in settings
            }
        )
        actual_inputs = {outcome} | {column for column in (group, permutation_block) if column}
        actual_inputs.update(
            column
            for definition in definitions.values()
            for column in definition.get("variables", [])
        )
        actual_inputs.update(
            column for parent in used_parents.values() for column in parent.result.inputs
        )
        result.inputs = tuple(column for column in frame if column in actual_inputs)
    # Backend results define their actual inputs. Matrix-only methods inherit
    # them from the parents they really used, including edited configurations.
    if used_parents:
        result.inputs = tuple(
            dict.fromkeys(
                (
                    *result.inputs,
                    *(
                        column
                        for parent in used_parents.values()
                        for column in parent.result.inputs
                    ),
                )
            )
        )
        result.provenance["analysis_dependencies"] = list(used_parents)
    elif not result.inputs:
        result.inputs = inputs
    for key in ("representation_analysis_id", "reference_structure_analysis_id"):
        if key in provenance:
            result.provenance[key] = deepcopy(provenance[key])
    return result


def replay_project(
    manifest, frame, *, analysis_ids=None, allow_model_downloads=False, allow_data_mismatch=False
):
    """Rebuild required derived inputs and saved parents, then replay selected analyses.

    Returns `(project, statuses)`. Failed/unsupported analyses remain explicit in
    statuses and are not represented by copied original numerical results.
    """
    from nlpsych.data import derive_text_variables
    from nlpsych.measures import ScaleSpec, score_scale
    from nlpsych.project import ProjectState

    if manifest.get("schema_version") != "nlpsych-project-manifest-2.0":
        raise ValueError("Unsupported reproducibility manifest schema.")
    expected = manifest.get("dataset", {}).get("data_hash")
    if expected and dataframe_hash(frame) != expected and not allow_data_mismatch:
        raise ValueError(
            "Dataset content, dtypes, or row identities differ from the recorded hash. "
            "Use the original data or explicitly allow a changed-data rerun."
        )
    project = ProjectState(name=manifest.get("project_name", "Reproduced project"))
    project.load_dataset(frame, manifest.get("dataset", {}).get("name", "dataset"))
    project.scale_specs = deepcopy(manifest.get("scale_specs", {}))
    project.predictor_blocks = deepcopy(manifest.get("predictor_blocks", {}))
    from nlpsych.project import AuditReview, TextLanguage

    project.confirmed_item_families = {
        name: tuple(columns)
        for name, columns in manifest.get("confirmed_item_families", {}).items()
    }
    project.item_family_decisions = deepcopy(manifest.get("item_family_decisions", {}))
    project.text_languages = {
        name: TextLanguage(**record)
        for name, record in manifest.get("text_languages", {}).items()
        if name in project.dataset
    }
    project.audit_reviews = {
        name: AuditReview(**record) for name, record in manifest.get("audit_reviews", {}).items()
    }
    for name, definition in manifest.get("roles", {}).items():
        if name in project.roles and name in project.dataset:
            project.set_role(name, definition["role"])
    inventory = {entry["id"]: entry for entry in manifest.get("analyses", [])}
    definitions = manifest.get("derived_variables", {})
    requested = (
        list(manifest.get("report_analysis_ids", []))
        if analysis_ids is None
        else list(analysis_ids)
    )
    statuses, active, completed, failed = [], set(), set(), set()
    variable_active = set()

    def materialize(name):
        if name in project.frame:
            return
        if name in variable_active:
            raise ValueError("Derived-variable definitions contain a cycle.")
        definition = definitions.get(name)
        if definition is None:
            raise ValueError(f"No replay definition exists for derived input {name!r}.")
        variable_active.add(name)
        try:
            for source in definition["inputs"]:
                materialize(source)
            kind, specification = definition["kind"], definition["definition"]
            if kind == "scale":
                spec = ScaleSpec.from_dict(specification["scoring_spec"])
                values = score_scale(project.frame, spec).tables["scores"][
                    specification.get("output", name)
                ]
                project.scale_specs[spec.name] = spec.to_dict()
            elif kind == "factor_score":
                config = dict(specification["settings"])
                config["parallel_iterations"] = 0
                result = _efa(project.frame, tuple(definition["inputs"]), config)
                if "factor_scores" not in result.tables:
                    raise ValueError(
                        "The recorded factor-score definition did not produce an admissible replay solution."
                    )
                values = result.tables["factor_scores"][specification["factor"]]
            elif kind == "text_count":
                values, _ = derive_text_variables(
                    project.dataset,
                    [
                        source
                        for source, role in project.roles.items()
                        if role.role == "text" and source in project.dataset
                    ],
                )
                if name not in values:
                    raise ValueError(
                        "The recorded text-count definition cannot be reconstructed under the current roles."
                    )
                values = values[name]
            elif kind == "linguistic":
                from nlpsych.data import analyze_linguistic_descriptives
                from nlpsych.project import TextLanguage

                source = definition["inputs"][0]
                settings = specification.get("settings", {})
                record = settings.get("assignments", {}).get(source)
                if not record:
                    raise ValueError(
                        "The linguistic variable is missing its recorded language assignment."
                    )
                options = {
                    key: settings[key]
                    for key in (
                        "alpha_only",
                        "drop_stopwords",
                        "use_lemmas",
                        "mattr_window",
                        "mtld_threshold",
                        "hdd_sample",
                    )
                    if key in settings
                }
                linguistic = analyze_linguistic_descriptives(
                    project.frame, {source: TextLanguage(**record)}, **options
                )
                metric = specification["metric"]
                rows = linguistic.tables["row_metrics"].xs(source, level="source_column")
                if metric not in rows:
                    raise ValueError(
                        f"The recorded linguistic metric {metric!r} is unavailable with the installed pipeline."
                    )
                values = rows[metric].reindex(project.dataset.index)
            else:
                raise ValueError(f"Replay of derived variable kind {kind!r} is not implemented.")
            project.add_derived(
                name,
                values,
                inputs=tuple(definition["inputs"]),
                definition=specification,
                kind=kind,
            )
        finally:
            variable_active.remove(name)

    def run(identifier):
        if identifier in completed:
            return
        if identifier in failed:
            raise ValueError(f"Upstream analysis {identifier!r} failed replay.")
        if identifier in active:
            raise ValueError("Saved analysis dependencies contain a cycle.")
        config = inventory.get(identifier)
        if config is None:
            raise ValueError(f"Saved analysis {identifier!r} is absent from the manifest.")
        if config.get("stale"):
            raise ValueError(
                f"Saved analysis {identifier!r} is stale; it is not replayed as a current result."
            )
        active.add(identifier)
        try:
            provenance = config.get("provenance", {})
            dependencies = list(provenance.get("analysis_dependencies", []))
            for key in ("representation_analysis_id", "reference_structure_analysis_id"):
                if provenance.get(key) and provenance[key] not in dependencies:
                    dependencies.append(provenance[key])
            for parent in dependencies:
                run(parent)
            for name in config.get("inputs", []):
                materialize(name)
            result = replay_analysis(project, config, allow_model_downloads=allow_model_downloads)
            result.provenance.update(
                replay_source_data_hash=expected,
                replay_current_data_hash=project.data_hash,
                replay_data_match=project.data_hash == expected,
            )
            saved = project.save_analysis(result, config.get("name", identifier))
            del project.analyses[saved.id]
            saved.id = identifier
            saved.include_in_report = identifier in requested
            project.analyses[identifier] = saved
            completed.add(identifier)
            statuses.append(
                {
                    "id": identifier,
                    "analysis_type": config["analysis_type"],
                    "status": "completed",
                    "requested": identifier in requested,
                }
            )
        except Exception as exc:
            failed.add(identifier)
            statuses.append(
                {
                    "id": identifier,
                    "analysis_type": config.get("analysis_type"),
                    "status": "failed",
                    "requested": identifier in requested,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        finally:
            active.remove(identifier)

    for identifier in requested:
        try:
            run(identifier)
        except Exception as exc:
            if not any(status["id"] == identifier for status in statuses):
                statuses.append(
                    {
                        "id": identifier,
                        "status": "failed",
                        "requested": True,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
    return project, statuses


def replay_cli(directory):
    import argparse

    from .dataset import read_dataset
    from .manifest import safe_artifact_name
    from .render import render_html, render_markdown

    parser = argparse.ArgumentParser(
        description="Replay recorded NLPsych analyses through the Python package."
    )
    parser.add_argument("--data", type=Path, default=directory / "dataset.json")
    parser.add_argument("--output", type=Path, default=directory / "reproduced")
    parser.add_argument("--allow-model-downloads", action="store_true")
    parser.add_argument("--allow-data-mismatch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((directory / "manifest.json").read_text())
    frame = read_dataset(args.data)
    project, statuses = replay_project(
        manifest,
        frame,
        allow_model_downloads=args.allow_model_downloads,
        allow_data_mismatch=args.allow_data_mismatch,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "replay_status.json").write_text(json.dumps(statuses, indent=2))
    (args.output / "report.html").write_text(render_html(project))
    (args.output / "report.md").write_text(render_markdown(project))
    for identifier, saved in project.analyses.items():
        path = args.output / safe_artifact_name(identifier)
        path.mkdir(exist_ok=True)
        (path / "results.json").write_text(
            json.dumps(json_safe(saved.result.results), indent=2)
        ) if saved.analysis_type not in {"structure", "structure_stability"} else None
        for name, table in saved.result.tables.items():
            table.to_csv(path / (safe_artifact_name(name) + ".csv"))
    failures = [status for status in statuses if status["status"] == "failed"]
    print(
        f"Replayed {len(project.analyses)} analyses; {len(failures)} failed. Statuses: {args.output / 'replay_status.json'}"
    )
    if failures:
        raise SystemExit(1)
