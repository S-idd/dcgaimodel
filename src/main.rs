use dcgaimodel::api::{
    DEFAULT_HEALTHCHECK_TIMEOUT, DEFAULT_HEALTHCHECK_URL, ShadowInferenceService,
    healthcheck_exit_code, serve_frozen_v9,
};
use dcgaimodel::dataset::DatasetSplitConfig;
use dcgaimodel::evaluation::{ClassificationMetrics, evaluate_binary_classification};
use dcgaimodel::generation::{
    BackwardEquivalenceAuditConfig, CoverageTarget, GeneratedPair, GeneratorConfig,
    JsonSchemaBenchSource, MutationKind, OptionalProfileCoverageTarget, OracleConfig, PinnedOracle,
    SeedSchema, SourceSamplingProfile, TrainingDataGenerator,
    build_forward_removal_mechanism_audit, build_matched_optional_field_conformance_matrix,
    build_oracle_conformance_matrix, candidates_for_schema, has_fatal_oracle_runtime_failure,
    refeature_v5_as_v6, run_backward_equivalence_audit,
};
use dcgaimodel::models::{
    ChallengeProtocol, CompatibilityLabel, DatasetRole, DcgPipelineConfig, DcgPipelineResult,
    ExternalEvaluationConfig, ExternalFeatureDiagnosticConfig, ExternalManifestPreflightConfig,
    InvariantEvidenceConfig, ModelArtifact, ModelConfig, OracleCompatibilityMode,
    OracleConformanceReport, OracleInvariantPromotionManifest, PreparedDcgDataset, TargetMode,
    ThreeWayExperimentConfig, TrainingInputProvenance, TrainingMetadata,
    audit_challenge_near_duplicates, diagnose_external_feature_space,
    evaluate_external_transitions, evaluate_three_way, preflight_external_manifest,
    run_binary_three_seed_experiment, run_three_way_compatibility_pipeline,
    run_three_way_experiment, structural_variant_key,
};
use dcgaimodel::nn::Sgd;
use dcgaimodel::prediction::PredictionKind;
use dcgaimodel::training::TrainingConfig;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let mut arguments = env::args().skip(1);
    let result = match arguments.next().as_deref() {
        Some("generate") => generate(arguments.collect()),
        Some("refeature-v6") => refeature_v6(arguments.collect()),
        Some("audit") => audit(arguments.collect()),
        Some("oracle-conformance") => oracle_conformance(arguments.collect()),
        Some("audit-forward-removals") => audit_forward_removals(arguments.collect()),
        Some("audit-backward-v10-equivalence") => {
            audit_backward_v10_equivalence(arguments.collect())
        }
        Some("reclassify-conformance") => reclassify_conformance(arguments.collect()),
        Some("merge-conformance") => merge_conformance(arguments.collect()),
        Some("promote-invariants") => promote_invariants(arguments.collect()),
        Some("train") => train(arguments.collect()),
        Some("train-three-way") => train_three_way(arguments.collect()),
        Some("evaluate-three-way-mutation") => evaluate_three_way_mutation(arguments.collect()),
        Some("evaluate-protocols") => evaluate_protocols(arguments.collect()),
        Some("run-three-way-experiments") => run_three_way_experiments(arguments.collect()),
        Some("run-binary-three-seed-experiment") => {
            run_binary_three_seed_experiment_command(arguments.collect())
        }
        Some("run-feature-ablation") => run_feature_ablation(arguments.collect()),
        Some("audit-challenge-near-duplicates") => {
            audit_challenge_near_duplicates_command(arguments.collect())
        }
        Some("evaluate-external") => evaluate_external(arguments.collect()),
        Some("preflight-external") => preflight_external(arguments.collect()),
        Some("generate-forward-optional-isolated") => {
            generate_forward_optional_isolated(arguments.collect())
        }
        Some("promote-forward-optional-benchmark-ready") => {
            promote_forward_optional_benchmark_ready(arguments.collect())
        }
        Some("diagnose-external-features") => diagnose_external_features(arguments.collect()),
        Some("serve-shadow-inference") => serve_shadow_inference(arguments.collect()),
        Some("healthcheck") => healthcheck(arguments.collect()),
        _ => Err("Usage: dcgaimodel <generate|generate-forward-optional-isolated|promote-forward-optional-benchmark-ready|refeature-v6|audit|oracle-conformance|audit-forward-removals|audit-backward-v10-equivalence|reclassify-conformance|merge-conformance|promote-invariants|train|train-three-way|evaluate-three-way-mutation|evaluate-protocols|run-three-way-experiments|run-binary-three-seed-experiment|run-feature-ablation|audit-challenge-near-duplicates|evaluate-external|preflight-external|diagnose-external-features|serve-shadow-inference|healthcheck> [options]".to_owned()),
    };
    if let Err(error) = result {
        eprintln!("dcgaimodel failed: {error}");
        std::process::exit(2);
    }
}

/// `dcgaimodel healthcheck [--url URL]`: exits 0 when URL answers HTTP 200 within 3 s, else 1.
/// Exits directly (instead of returning an error) so Docker sees 1, not the generic CLI code 2.
fn healthcheck(arguments: Vec<String>) -> Result<(), String> {
    let url = match arguments.as_slice() {
        [] => DEFAULT_HEALTHCHECK_URL.to_owned(),
        [flag, url] if flag == "--url" => url.clone(),
        _ => {
            eprintln!("Usage: dcgaimodel healthcheck [--url {DEFAULT_HEALTHCHECK_URL}]");
            std::process::exit(1);
        }
    };
    std::process::exit(healthcheck_exit_code(&url, DEFAULT_HEALTHCHECK_TIMEOUT));
}

fn serve_shadow_inference(arguments: Vec<String>) -> Result<(), String> {
    let mut artifact_root = None;
    let mut bind = "127.0.0.1:8080".to_owned();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--artifact-root" => artifact_root = Some(PathBuf::from(value)),
            "--bind" => bind = value.clone(),
            _ => return Err(format!("Unknown serve-shadow-inference option: {flag}")),
        }
        index += 2;
    }
    let artifact_root = artifact_root.ok_or("Missing --artifact-root")?;
    let address = bind
        .parse::<std::net::SocketAddr>()
        .map_err(|error| format!("Invalid --bind address `{bind}`: {error}"))?;
    let service = ShadowInferenceService::load_frozen_v9(&artifact_root)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("could not create inference runtime: {error}"))?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address)
            .await
            .map_err(|error| format!("could not bind shadow inference service: {error}"))?;
        println!("shadow inference listening on http://{address}/v1/shadow/predict");
        serve_frozen_v9(listener, service)
            .await
            .map_err(|error| format!("shadow inference service failed: {error}"))
    })
}

fn audit_backward_v10_equivalence(arguments: Vec<String>) -> Result<(), String> {
    let mut v9_dataset = None;
    let mut source_parquet = None;
    let mut v10_jar = None;
    let mut divergent_control_jar = None;
    let mut policy_packs = None;
    let mut workspace = None;
    let mut output = None;
    let mut workers = 1usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--v9-dataset" => v9_dataset = Some(PathBuf::from(value)),
            "--source-parquet" => source_parquet = Some(PathBuf::from(value)),
            "--v10-jar" => v10_jar = Some(PathBuf::from(value)),
            "--divergent-control-jar" => divergent_control_jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--workers" => {
                workers = value.parse().map_err(|_| {
                    format!("--workers must be a positive whole number, got {value}")
                })?;
            }
            _ => {
                return Err(format!(
                    "Unknown audit-backward-v10-equivalence option: {flag}"
                ));
            }
        }
        index += 2;
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let report = run_backward_equivalence_audit(&BackwardEquivalenceAuditConfig {
        v9_dataset_path: v9_dataset.ok_or("Missing --v9-dataset")?,
        source_parquet_path: source_parquet.ok_or("Missing --source-parquet")?,
        v10_jar_path: v10_jar.ok_or("Missing --v10-jar")?,
        divergent_control_jar_path: divergent_control_jar
            .ok_or("Missing --divergent-control-jar")?,
        policy_packs_path: policy_packs.ok_or("Missing --policy-packs")?,
        workspace: workspace.ok_or("Missing --workspace")?,
        workers,
    })
    .map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &output,
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "BACKWARD V10 equivalence audit complete: result={}, invocations={}, outcome_mismatches={}, stdout_mismatches={}, output={}",
        report.conclusion.behavioral_result,
        report.preserved_v9_replay.invocations,
        report.preserved_v9_replay.outcome_mismatches,
        report.preserved_v9_replay.exact_stdout_mismatches,
        output.display(),
    );
    if report.conclusion.behavioral_result == "BEHAVIORAL_DIVERGENCE" {
        return Err(format!(
            "behavioral divergence recorded in {}",
            output.display()
        ));
    }
    Ok(())
}

fn audit_forward_removals(arguments: Vec<String>) -> Result<(), String> {
    let mut output = None;
    let mut jar = None;
    let mut pinned_policy_packs = None;
    let mut audit_policy_fixture = None;
    let mut workspace = None;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--output" => output = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--pinned-policy-packs" => pinned_policy_packs = Some(PathBuf::from(value)),
            "--audit-policy-fixture" => audit_policy_fixture = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            _ => return Err(format!("Unknown audit-forward-removals option: {flag}")),
        }
        index += 2;
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let jar = jar.ok_or("Missing --jar")?;
    let pinned_oracle = PinnedOracle::new(OracleConfig {
        java_program: PathBuf::from("java"),
        jar_path: jar.clone(),
        policy_packs_path: pinned_policy_packs.ok_or("Missing --pinned-policy-packs")?,
    })
    .map_err(|error| error.to_string())?;
    let audit_oracle = PinnedOracle::new_policy_mechanism_audit(OracleConfig {
        java_program: PathBuf::from("java"),
        jar_path: jar,
        policy_packs_path: audit_policy_fixture.ok_or("Missing --audit-policy-fixture")?,
    })
    .map_err(|error| error.to_string())?;
    let report = build_forward_removal_mechanism_audit(
        &pinned_oracle,
        &audit_oracle,
        &workspace.ok_or("Missing --workspace")?,
    )
    .map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &output,
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let passed = report["passed"].as_bool() == Some(true);
    println!(
        "FORWARD removal mechanism audit: passed={passed}, preflights={}, invocations={}, assertions={}, jar_sha256={}, pinned_policy_packs_sha256={}, audit_fixture_sha256={}, output={}",
        report["preflights"].as_array().map_or(0, Vec::len),
        report["invocations"].as_array().map_or(0, Vec::len),
        report["assertions"].as_array().map_or(0, Vec::len),
        report["identity"]["oracle_jar_sha256"]
            .as_str()
            .unwrap_or("missing"),
        report["identity"]["pinned_policy_packs_sha256"]
            .as_str()
            .unwrap_or("missing"),
        report["identity"]["audit_only_policy_fixture_sha256"]
            .as_str()
            .unwrap_or("missing"),
        output.display(),
    );
    if !passed {
        return Err(format!(
            "removal-focused conformance assertions failed; inspect {}",
            output.display()
        ));
    }
    Ok(())
}

/// Writes a bounded, reproducible overlap audit for selected held-out
/// challenge protocols. This audit reports family/pair identity leakage and
/// model-visible feature overlap; raw schema text is not persisted in a
/// prepared corpus and therefore cannot be compared here.
fn audit_challenge_near_duplicates_command(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut protocols = Vec::new();
    let mut max_samples = 5usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--protocol" => protocols.push(value.clone()),
            "--max-samples" => {
                max_samples = value.parse().map_err(|_| {
                    format!("--max-samples must be a positive whole number, got {value}")
                })?
            }
            _ => {
                return Err(format!(
                    "Unknown audit-challenge-near-duplicates option: {flag}"
                ));
            }
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let report = audit_challenge_near_duplicates(&dataset, &protocols, max_samples)?;
    let serialized = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&output, serialized).map_err(|error| error.to_string())?;
    println!(
        "Challenge near-duplicate audit complete: protocols={}, output={}",
        report.protocols.len(),
        output.display()
    );
    for protocol in &report.protocols {
        println!(
            "{}: families_leak={}, pairs_leak={}, full_feature_overlap={}/{}, structural_overlap={}/{}, within_one={}/{}",
            protocol.protocol,
            protocol.family_leakage,
            protocol.pair_fingerprint_leakage,
            protocol
                .exact_model_feature_overlap
                .challenge_records_with_match,
            protocol.challenge_records,
            protocol
                .exact_policy_free_structural_overlap
                .challenge_records_with_match,
            protocol.challenge_records,
            protocol.challenge_records_within_one_structural_coordinate,
            protocol.challenge_records,
        );
    }
    Ok(())
}

/// Writes a no-oracle feature-space explanation for one external transition.
fn diagnose_external_features(arguments: Vec<String>) -> Result<(), String> {
    let mut manifest = None;
    let mut v9_dataset = None;
    let mut policy_packs = None;
    let mut record_id = None;
    let mut output = None;
    let mut nearest_record_limit = 5usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--v9-dataset" => v9_dataset = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--record-id" => record_id = Some(value.clone()),
            "--output" => output = Some(PathBuf::from(value)),
            "--nearest-record-limit" => {
                nearest_record_limit = value.parse().map_err(|_| {
                    format!("--nearest-record-limit must be a positive whole number, got {value}")
                })?
            }
            _ => return Err(format!("Unknown diagnose-external-features option: {flag}")),
        }
        index += 2;
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let report = diagnose_external_feature_space(&ExternalFeatureDiagnosticConfig {
        manifest_path: manifest.ok_or("Missing --manifest")?,
        v9_dataset_path: v9_dataset.ok_or("Missing --v9-dataset")?,
        policy_packs_path: policy_packs.ok_or("Missing --policy-packs")?,
        record_id: record_id.ok_or("Missing --record-id")?,
        nearest_record_limit,
    })?;
    let serialized = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&output, serialized).map_err(|error| error.to_string())?;
    println!(
        "External feature diagnostic complete: record={}, nearest_distance={}, output={}",
        report.record_id,
        report.nearest_v9_structural_distance,
        output.display()
    );
    Ok(())
}

/// Validates external input and applies V9 overlap gates without launching
/// Java, applying a scaler, or running a model.
fn preflight_external(arguments: Vec<String>) -> Result<(), String> {
    let mut manifest = None;
    let mut v9_dataset = None;
    let mut jar = None;
    let mut policy_packs = None;
    let mut output = None;
    let mut max_structural_distance = 1usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--v9-dataset" => v9_dataset = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--max-structural-distance" => {
                max_structural_distance = value.parse().map_err(|_| {
                    format!(
                        "--max-structural-distance must be a non-negative whole number, got {value}"
                    )
                })?
            }
            _ => return Err(format!("Unknown preflight-external option: {flag}")),
        }
        index += 2;
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let report = preflight_external_manifest(&ExternalManifestPreflightConfig {
        manifest_path: manifest.ok_or("Missing --manifest")?,
        v9_dataset_path: v9_dataset.ok_or("Missing --v9-dataset")?,
        jar_path: jar.ok_or("Missing --jar")?,
        policy_packs_path: policy_packs.ok_or("Missing --policy-packs")?,
        max_structural_coordinate_distance: max_structural_distance,
    })?;
    let serialized = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&output, serialized).map_err(|error| error.to_string())?;
    println!(
        "External manifest preflight complete: passed={}, total={}, accepted={}, rejected={}, output={}",
        report.passed,
        report.total_records,
        report.accepted_records,
        report.rejected_records,
        output.display(),
    );
    Ok(())
}

/// Generates only the FORWARD/FULL optional-addition track from a manifest
/// that has passed the existing V9 external-contamination gate. The gate is
/// called here directly before `PinnedOracle` is constructed, so a rejected
/// source/family/pair/feature record cannot reach a JAR invocation.
fn generate_forward_optional_isolated(arguments: Vec<String>) -> Result<(), String> {
    let mut manifest = None;
    let mut v9_dataset = None;
    let mut jar = None;
    let mut policy_packs = None;
    let mut workspace = None;
    let mut output = None;
    let mut preflight_output = None;
    let mut evidence_output = None;
    let mut seed = 2u64;
    let mut challenge_family_ratio = 0.30f64;
    let mut oracle_workers = 15usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--v9-dataset" => v9_dataset = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--preflight-output" => preflight_output = Some(PathBuf::from(value)),
            "--evidence-output" => evidence_output = Some(PathBuf::from(value)),
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            "--challenge-family-ratio" => {
                challenge_family_ratio = value
                    .parse()
                    .map_err(|_| format!("--challenge-family-ratio must be finite, got {value}"))?
            }
            "--oracle-workers" => {
                oracle_workers = value
                    .parse()
                    .map_err(|_| format!("--oracle-workers must be a whole number, got {value}"))?
            }
            _ => {
                return Err(format!(
                    "Unknown generate-forward-optional-isolated option: {flag}"
                ));
            }
        }
        index += 2;
    }
    let manifest = manifest.ok_or("Missing --manifest")?;
    let v9_dataset = v9_dataset.ok_or("Missing --v9-dataset")?;
    let jar = jar.ok_or("Missing --jar")?;
    let policy_packs = policy_packs.ok_or("Missing --policy-packs")?;
    let workspace = workspace.ok_or("Missing --workspace")?;
    let output = output.ok_or("Missing --output")?;
    let preflight_output = preflight_output.ok_or("Missing --preflight-output")?;
    let evidence_output = evidence_output.ok_or("Missing --evidence-output")?;
    for path in [&output, &preflight_output, &evidence_output] {
        if path.exists() {
            return Err(format!(
                "refusing to overwrite existing isolated-track artifact {}",
                path.display()
            ));
        }
    }

    // This is the already-reviewed isolation implementation. Do not replace
    // it with a track-local approximation.
    let preflight = preflight_external_manifest(&ExternalManifestPreflightConfig {
        manifest_path: manifest.clone(),
        v9_dataset_path: v9_dataset,
        jar_path: jar.clone(),
        policy_packs_path: policy_packs.clone(),
        max_structural_coordinate_distance: 1,
    })?;
    if let Some(parent) = preflight_output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &preflight_output,
        serde_json::to_vec_pretty(&preflight).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    if !preflight.passed {
        return Err(format!(
            "preflight_external_manifest rejected {} of {} transitions; no JAR was invoked and no corpus was generated",
            preflight.rejected_records, preflight.total_records
        ));
    }

    let manifest_document = fs::read_to_string(&manifest).map_err(|error| error.to_string())?;
    let manifest_json = serde_json::from_str::<serde_json::Value>(&manifest_document)
        .map_err(|error| error.to_string())?;
    let transitions = manifest_json
        .get("transitions")
        .and_then(serde_json::Value::as_array)
        .ok_or("isolated optional manifest has no transitions array")?;
    let mut seeds = BTreeMap::<String, SeedSchema>::new();
    let mut allowed_variants = BTreeMap::<String, BTreeSet<String>>::new();
    let mut family_profiles = BTreeMap::<String, BTreeSet<String>>::new();
    let mut policies = BTreeSet::new();
    for transition in transitions {
        let field = |name: &str| {
            transition
                .get(name)
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("isolated optional manifest transition lacks {name}"))
        };
        if field("mutation_id")? != "OPTIONAL_FIELD_ADDED" {
            return Err(
                "isolated optional corpus manifest contains a non-optional-addition mutation"
                    .to_owned(),
            );
        }
        if field("external_use")? != "traceability-only" {
            return Err(
                "generated-source isolation manifests must remain traceability-only and cannot claim external accuracy evidence"
                    .to_owned(),
            );
        }
        let family_id = field("family_id")?.to_owned();
        let profile_id = field("contract_id")?.to_owned();
        let mutation_variant = field("mutation_variant")?.to_owned();
        let source = field("source")?.to_owned();
        let base = transition
            .get("base_schema")
            .ok_or("isolated optional manifest transition lacks base_schema")?;
        let profile = if base
            .get("additionalProperties")
            .and_then(serde_json::Value::as_bool)
            == Some(false)
        {
            "closed"
        } else {
            "open"
        };
        family_profiles
            .entry(family_id.clone())
            .or_default()
            .insert(profile.to_owned());
        policies.insert(field("policy_pack")?.to_owned());
        allowed_variants
            .entry(profile_id.clone())
            .or_default()
            .insert(mutation_variant);
        let schema = serde_json::to_string(base).map_err(|error| error.to_string())?;
        match seeds.entry(profile_id.clone()) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(SeedSchema {
                    id: profile_id,
                    family_id,
                    source,
                    schema,
                });
            }
            std::collections::btree_map::Entry::Occupied(entry)
                if entry.get().schema != schema || entry.get().family_id != family_id =>
            {
                return Err(format!(
                    "profile seed {} maps to inconsistent base schemas or families",
                    entry.key()
                ));
            }
            _ => {}
        }
    }
    let incomplete_families = family_profiles
        .iter()
        .filter(|(_, profiles)| !profiles.contains("open") || !profiles.contains("closed"))
        .map(|(family, _)| family.clone())
        .collect::<Vec<_>>();
    if !incomplete_families.is_empty() {
        return Err(format!(
            "isolated optional corpus requires matched open/closed profiles for every family; incomplete families: {incomplete_families:?}"
        ));
    }
    if family_profiles.len() < 4 {
        return Err(
            "isolated optional corpus requires at least four matched source families so standard and challenge roles can both remain independent"
                .to_owned(),
        );
    }
    let seeds = seeds.into_values().collect::<Vec<_>>();
    let policies = policies.into_iter().collect::<Vec<_>>();
    let oracle = PinnedOracle::new(OracleConfig {
        java_program: PathBuf::from("java"),
        jar_path: jar,
        policy_packs_path: policy_packs,
    })
    .map_err(|error| error.to_string())?;
    let mut schema_preflights = Vec::new();
    for source_seed in &seeds {
        let allowed = allowed_variants
            .get(&source_seed.id)
            .expect("manifest-derived seed has a variant allowlist");
        for candidate in candidates_for_schema(&source_seed.schema)
            .map_err(|error| error.to_string())?
            .into_iter()
            .filter(|candidate| {
                candidate.kind == MutationKind::OptionalFieldAdded
                    && allowed.contains(&candidate.variant)
            })
        {
            let preflight_run = oracle
                .preflight(
                    &workspace.join("schema-preflight"),
                    &GeneratedPair {
                        contract_id: source_seed.id.clone(),
                        policy_pack: "baseline".to_owned(),
                        base_schema: source_seed.schema.clone(),
                        candidate_schema: candidate.candidate_schema,
                    },
                )
                .map_err(|error| error.to_string())?;
            schema_preflights.push(serde_json::json!({
                "seed_id": source_seed.id,
                "family_id": source_seed.family_id,
                "mutation_variant": candidate.variant,
                "accepted": preflight_run.accepted,
                "exit_code": preflight_run.exit_code,
                "rejection_stage": preflight_run.rejection_stage,
                "rejection_reason": preflight_run.rejection_reason,
                "stdout": preflight_run.stdout,
                "stderr": preflight_run.stderr
            }));
            if !preflight_run.accepted {
                fs::write(
                    &evidence_output,
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "format_version": "dcg-forward-full-optional-isolated-generation-evidence-v1",
                        "corpus_generated": false,
                        "contamination_preflight_passed": true,
                        "schema_preflights": schema_preflights
                    }))
                    .map_err(|error| error.to_string())?,
                )
                .map_err(|error| error.to_string())?;
                return Err(
                    "schema lint preflight rejected a projected optional-addition pair; compatibility evaluation was not started"
                        .to_owned(),
                );
            }
        }
    }
    let mut combined_records = Vec::new();
    let mut generation_reports = Vec::new();
    for mode in [
        OracleCompatibilityMode::Forward,
        OracleCompatibilityMode::Full,
    ] {
        let config = GeneratorConfig::new(
            format!(
                "forward-full-optional-field-isolated-{}",
                mode.as_str().to_lowercase()
            ),
            policies.clone(),
            seeds.len(),
        )
        .map_err(|error| error.to_string())?
        .with_seed(seed)
        .with_compatibility_mode(mode)
        .with_oracle_workers(oracle_workers)
        .map_err(|error| error.to_string())?
        .with_challenge_family_ratio(challenge_family_ratio)
        .map_err(|error| error.to_string())?
        .with_mutation_filter([MutationKind::OptionalFieldAdded.as_str().to_owned()])
        .map_err(|error| error.to_string())?
        .with_variant_retention([MutationKind::OptionalFieldAdded.as_str().to_owned()])
        .map_err(|error| error.to_string())?
        .with_seed_variant_allowlist(allowed_variants.clone())
        .map_err(|error| error.to_string())?;
        let (dataset, report) = TrainingDataGenerator::new(oracle.clone())
            .generate(
                &config,
                &workspace.join(mode.as_str().to_lowercase()),
                seeds.clone(),
            )
            .map_err(|error| error.to_string())?;
        for mut record in dataset.records().iter().cloned() {
            record.record_id = format!("{}:{}", mode.as_str(), record.record_id);
            combined_records.push(record);
        }
        generation_reports.push(serde_json::json!({
            "mode": mode.as_str(),
            "seeds_seen": report.seeds_seen,
            "candidates_proposed": report.candidates_proposed,
            "oracle_safe": report.oracle_safe,
            "oracle_warning": report.oracle_warning,
            "oracle_breaking": report.oracle_breaking,
            "oracle_rejected": report.oracle_rejected,
            "duplicates_rejected": report.duplicates_rejected,
            "quota_skipped": report.outcome_quota_skipped,
            "seeds_skipped": report.seeds_skipped
        }));
    }
    let dataset = PreparedDcgDataset::new(
        "forward-full-optional-field-family-isolated-v1",
        combined_records,
    )
    .map_err(|error| error.to_string())?;
    if dataset.benchmark_ready().is_some() {
        return Err(
            "new isolated corpus was unexpectedly readiness-stamped during generation".to_owned(),
        );
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    dataset.save(&output).map_err(|error| error.to_string())?;
    let statistics = dataset.statistics();
    let concrete_traces = ["open", "closed"]
        .into_iter()
        .filter_map(|profile| {
            dataset.records().iter().find(|record| {
                record.generation.as_ref().is_some_and(|generation| {
                    generation.root_object_profile.as_deref() == Some(profile)
                        && record.policy_pack == "baseline"
                        && generation.mutation_variant == "optional-string-field"
                        && generation.compatibility_mode == "FORWARD"
                })
            })
        })
        .map(|record| {
            let generation = record.generation.as_ref().expect("trace is generated");
            serde_json::json!({
                "record_id": record.record_id,
                "family_id": record.family_id,
                "dataset_role": record.dataset_role.as_str(),
                "policy_pack": record.policy_pack,
                "compatibility_mode": generation.compatibility_mode,
                "mutation": generation.declared_mutation,
                "mutation_variant": generation.mutation_variant,
                "root_object_profile": generation.root_object_profile,
                "oracle_outcome": generation.oracle_outcome,
                "compatibility_label": record.compatibility_label.map(|label| label.as_str()),
                "pair_fingerprint": generation.pair_fingerprint,
                "oracle_stdout": generation.oracle_stdout
            })
        })
        .collect::<Vec<_>>();
    let evidence = serde_json::json!({
        "format_version": "dcg-forward-full-optional-isolated-generation-evidence-v1",
        "isolation_gate": {
            "reused_function": "src/models/external_evaluation.rs::preflight_external_manifest",
            "new_isolation_check_written": false,
            "max_structural_coordinate_distance": 1,
            "passed": preflight.passed,
            "records": preflight.total_records,
            "source_family_pair_exact_feature_near_structural_checks": true,
            "report_path": preflight_output,
            "manifest_path": manifest,
            "manifest_sha256": preflight.manifest_sha256,
            "v9_dataset_sha256": preflight.v9_dataset_sha256
        },
        "oracle_identity": {
            "jar_sha256": preflight.oracle_jar_sha256,
            "policy_packs_sha256": preflight.policy_packs_sha256,
            "audit_fixture_used": false
        },
        "generation": {
            "seed": seed,
            "challenge_family_ratio": challenge_family_ratio,
            "matched_source_families": family_profiles.len(),
            "profile_seeds": seeds.len(),
            "policy_packs": policies,
            "modes": ["FORWARD", "FULL"],
            "mutation": "optional_field_added",
            "reports": generation_reports
        },
        "schema_preflights": schema_preflights,
        "corpus": {
            "path": output,
            "dataset_version": dataset.dataset_version(),
            "benchmark_ready": dataset.benchmark_ready(),
            "total_records": statistics.total_records,
            "independent_families": statistics.independent_families,
            "safe": statistics.safe,
            "warning": statistics.warning,
            "breaking": statistics.breaking,
            "policy_packs": statistics.policy_packs,
            "mutation_categories": statistics.mutation_categories
        },
        "concrete_traces": concrete_traces,
        "next_gate": "benchmark_ready remains missing until runner enforcement tests pass and a separate readiness-promotion command verifies this exact preflight report"
    });
    if let Some(parent) = evidence_output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &evidence_output,
        serde_json::to_vec_pretty(&evidence).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "Family-isolated FORWARD/FULL optional corpus generated but not readiness-promoted: records={}, families={}, safe={}, warning={}, breaking={}, output={}",
        statistics.total_records,
        statistics.independent_families,
        statistics.safe,
        statistics.warning,
        statistics.breaking,
        output.display()
    );
    Ok(())
}

/// Promotes the exact isolated corpus only after its persisted contamination
/// report and frozen track identities are revalidated. This command cannot
/// manufacture readiness: it delegates the decision to the dataset audit.
fn promote_forward_optional_benchmark_ready(arguments: Vec<String>) -> Result<(), String> {
    const TRACK_JAR_SHA256: &str =
        "fee3759a1f09bad477d2624a5c5342dd4f7c35d3d9089f7b9cbba5333949d923";
    const PINNED_POLICY_SHA256: &str =
        "8f82b058f81ace43c89180803c7ec26ac734b84d0092036a77115688337e1bb6";
    let mut input = None;
    let mut isolation_report = None;
    let mut output = None;
    let mut evidence_output = None;
    let mut seed = 5u64;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--isolation-report" => isolation_report = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--evidence-output" => evidence_output = Some(PathBuf::from(value)),
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            _ => {
                return Err(format!(
                    "Unknown promote-forward-optional-benchmark-ready option: {flag}"
                ));
            }
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let isolation_report = isolation_report.ok_or("Missing --isolation-report")?;
    let output = output.ok_or("Missing --output")?;
    let evidence_output = evidence_output.ok_or("Missing --evidence-output")?;
    for path in [&output, &evidence_output] {
        if path.exists() {
            return Err(format!(
                "refusing to overwrite existing readiness artifact {}",
                path.display()
            ));
        }
    }
    let isolation_bytes = fs::read(&isolation_report).map_err(|error| error.to_string())?;
    let isolation = serde_json::from_slice::<serde_json::Value>(&isolation_bytes)
        .map_err(|error| error.to_string())?;
    let isolation_passed =
        isolation.get("passed").and_then(serde_json::Value::as_bool) == Some(true);
    let rejected = isolation
        .get("rejected_records")
        .and_then(serde_json::Value::as_u64)
        .ok_or("isolation report lacks rejected_records")?;
    let accepted = isolation
        .get("accepted_records")
        .and_then(serde_json::Value::as_u64)
        .ok_or("isolation report lacks accepted_records")?;
    let total = isolation
        .get("total_records")
        .and_then(serde_json::Value::as_u64)
        .ok_or("isolation report lacks total_records")?;
    let report_jar = isolation
        .get("oracle_jar_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or("isolation report lacks oracle_jar_sha256")?;
    let report_policies = isolation
        .get("policy_packs_sha256")
        .and_then(serde_json::Value::as_str)
        .ok_or("isolation report lacks policy_packs_sha256")?;
    if !isolation_passed
        || rejected != 0
        || accepted != total
        || report_jar != TRACK_JAR_SHA256
        || report_policies != PINNED_POLICY_SHA256
    {
        return Err(
            "readiness promotion refused: isolation report did not pass cleanly under the frozen track JAR and real pinned policy file"
                .to_owned(),
        );
    }
    let mut dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    if dataset.benchmark_ready().is_some() {
        return Err("readiness promotion requires the original unstamped corpus".to_owned());
    }
    let identities_are_frozen = dataset.records().iter().all(|record| {
        record.generation.as_ref().is_some_and(|generation| {
            generation.oracle_jar_sha256 == TRACK_JAR_SHA256
                && generation.policy_packs_sha256 == PINNED_POLICY_SHA256
                && matches!(generation.compatibility_mode.as_str(), "FORWARD" | "FULL")
                && generation.declared_mutation == "optional_field_added"
        })
    });
    if !identities_are_frozen {
        return Err(
            "readiness promotion refused: corpus records escape the frozen FORWARD/FULL optional-addition identity boundary"
                .to_owned(),
        );
    }
    let readiness = dataset.stamp_benchmark_readiness(None);
    if !readiness.ready_for_generalization_benchmark {
        return Err(format!(
            "readiness promotion refused by the generalization audit: {:?}",
            readiness.reasons
        ));
    }
    dataset
        .require_benchmark_ready()
        .map_err(|reason| format!("stamped corpus failed its runner gate: {reason}"))?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    dataset.save(&output).map_err(|error| error.to_string())?;
    let split =
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?;
    let binary = dataset.training_readiness(TargetMode::BinaryBreaking, split);
    let three_way = dataset.training_readiness(TargetMode::ThreeWayCompatibility, split);
    let evidence = serde_json::json!({
        "format_version": "dcg-forward-full-optional-benchmark-readiness-v1",
        "input_corpus": input,
        "input_corpus_sha256": sha256_file(&input)?,
        "isolation_report": isolation_report,
        "isolation_report_sha256": format!("{:x}", Sha256::digest(&isolation_bytes)),
        "frozen_identity": {
            "oracle_jar_sha256": TRACK_JAR_SHA256,
            "policy_packs_sha256": PINNED_POLICY_SHA256,
            "audit_fixture_used": false
        },
        "isolation": {
            "passed": isolation_passed,
            "accepted_records": accepted,
            "rejected_records": rejected,
            "total_records": total,
            "reused_gate": "src/models/external_evaluation.rs::preflight_external_manifest"
        },
        "benchmark_ready": dataset.benchmark_ready(),
        "runner_gate_verified_in_process": dataset.require_benchmark_ready().is_ok(),
        "generalization": {
            "ready": readiness.ready_for_generalization_benchmark,
            "standard_families": readiness.standard_families,
            "challenge_families": readiness.challenge_families,
            "family_leakage": readiness.challenge_family_leakage,
            "pair_leakage": readiness.challenge_pair_leakage,
            "complete_policy_counterfactual_pairs": readiness.complete_policy_counterfactual_pairs,
            "shortcut_risks": readiness.shortcut_risks,
            "reasons": readiness.reasons
        },
        "training_targets": {
            "binary_breaking": {
                "ready": binary.ready_for_training,
                "reasons": binary.reasons,
                "partition_records": binary.partition_records,
                "partition_families": binary.partition_families
            },
            "three_way_compatibility": {
                "ready": three_way.ready_for_training,
                "reasons": three_way.reasons,
                "note": "The pinned policy file produces no WARNING optional-addition rows. The scientifically valid three-seed evaluation target for this isolated corpus is binary BREAKING/non-breaking; three-class training remains refused."
            }
        },
        "output_corpus": output
    });
    if let Some(parent) = evidence_output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &evidence_output,
        serde_json::to_vec_pretty(&evidence).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "benchmark_ready=true persisted after clean isolation and readiness audits: binary_ready={}, three_way_ready={}, output={}",
        binary.ready_for_training,
        three_way.ready_for_training,
        output.display()
    );
    Ok(())
}

/// Labels externally sourced transitions with the pinned oracle, excludes all
/// V9 identity/near-feature overlap, and runs frozen three-way inference only.
/// It cannot train a network, refit a scaler, or modify either V9 artifact.
fn evaluate_external(arguments: Vec<String>) -> Result<(), String> {
    let mut manifest = None;
    let mut v9_dataset = None;
    let mut model = None;
    let mut jar = None;
    let mut policy_packs = None;
    let mut oracle_equivalence_audit = None;
    let mut workspace = None;
    let mut output = None;
    let mut max_structural_distance = 1usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(value)),
            "--v9-dataset" => v9_dataset = Some(PathBuf::from(value)),
            "--model" => model = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--oracle-equivalence-audit" => oracle_equivalence_audit = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--max-structural-distance" => {
                max_structural_distance = value.parse().map_err(|_| {
                    format!(
                        "--max-structural-distance must be a non-negative whole number, got {value}"
                    )
                })?
            }
            _ => return Err(format!("Unknown evaluate-external option: {flag}")),
        }
        index += 2;
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite {}",
            output.display()
        ));
    }
    let config = ExternalEvaluationConfig {
        manifest_path: manifest.ok_or("Missing --manifest")?,
        v9_dataset_path: v9_dataset.ok_or("Missing --v9-dataset")?,
        model_path: model.ok_or("Missing --model")?,
        oracle_config: OracleConfig {
            java_program: PathBuf::from("java"),
            jar_path: jar.ok_or("Missing --jar")?,
            policy_packs_path: policy_packs.ok_or("Missing --policy-packs")?,
        },
        oracle_workspace: workspace.ok_or("Missing --workspace")?,
        oracle_equivalence_audit_path: Some(
            oracle_equivalence_audit.ok_or(
                "Missing --oracle-equivalence-audit; model-scored external evaluation requires an approved training/execution oracle pairing",
            )?,
        ),
        max_structural_coordinate_distance: max_structural_distance,
    };
    let report = evaluate_external_transitions(&config)?;
    let serialized = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(&output, serialized).map_err(|error| error.to_string())?;
    println!(
        "Frozen external evaluation complete: total={}, scored={}, oracle_rejected={}, overlap_rejected={}, output={}",
        report.total_manifest_records,
        report.scored_records,
        report.oracle_rejected_records,
        report.overlap_rejected_records,
        output.display(),
    );
    println!(
        "overall: records={}, accuracy={:?}, confusion={:?}",
        report.overall.records, report.overall.accuracy, report.overall.confusion_matrix
    );
    for (mutation, metrics) in &report.by_mutation {
        println!(
            "mutation {mutation}: records={}, accuracy={:?}, confusion={:?}",
            metrics.records, metrics.accuracy, metrics.confusion_matrix
        );
    }
    for (policy, metrics) in &report.by_policy_pack {
        println!(
            "policy {policy}: records={}, accuracy={:?}, confusion={:?}",
            metrics.records, metrics.accuracy, metrics.confusion_matrix
        );
    }
    Ok(())
}

/// Rebuilds label-free V6 features for an existing V5 artifact after proving
/// every persisted pair still matches its source/schema/policy/JAR identity.
/// This command intentionally never invokes the oracle executable.
fn refeature_v6(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut source_path = None;
    let mut source_name = "jsonschemabench".to_owned();
    let mut max_source_schemas = None;
    let mut policy_packs = None;
    let mut oracle_jar = None;
    let mut output = None;
    let mut dataset_version = None;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--source" => source_path = Some(PathBuf::from(value)),
            "--source-name" => source_name = value.to_owned(),
            "--max-source-schemas" => {
                max_source_schemas = Some(value.parse::<usize>().map_err(|_| {
                    format!("--max-source-schemas must be a positive whole number, got {value}")
                })?)
            }
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--oracle-jar" => oracle_jar = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--dataset-version" => dataset_version = Some(value.to_owned()),
            _ => return Err(format!("Unknown refeature-v6 option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let source_path = source_path.ok_or("Missing --source")?;
    let max_source_schemas = max_source_schemas.ok_or("Missing --max-source-schemas")?;
    if max_source_schemas == 0 {
        return Err("--max-source-schemas must be positive".to_owned());
    }
    let policy_packs = policy_packs.ok_or("Missing --policy-packs")?;
    let oracle_jar = oracle_jar.ok_or("Missing --oracle-jar")?;
    let output = output.ok_or("Missing --output")?;
    let dataset_version = dataset_version.ok_or("Missing --dataset-version")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; choose a new artifact path: {}",
            output.display()
        ));
    }
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let source = JsonSchemaBenchSource {
        path: source_path,
        source: source_name,
    };
    let (migrated, report) = refeature_v5_as_v6(
        &dataset,
        &source,
        max_source_schemas,
        &policy_packs,
        &oracle_jar,
        dataset_version,
    )
    .map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    migrated.save(&output).map_err(|error| error.to_string())?;
    let persisted = PreparedDcgDataset::load(&output).map_err(|error| error.to_string())?;
    println!(
        "V6 feature migration complete: records={}, families={}, feature_version={}, generation_seed={}, sampled_source_families={}, verified_pair_fingerprints={}, output={}",
        persisted.len(),
        persisted.statistics().independent_families,
        persisted.feature_version(),
        report.generation_seed,
        report.sampled_source_families,
        report.verified_records,
        output.display(),
    );
    Ok(())
}

fn run_three_way_experiments(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output_dir = None;
    let mut oracle_jar = None;
    let mut policy_packs = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seeds = Vec::new();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output-dir" => output_dir = Some(PathBuf::from(value)),
            "--oracle-jar" => oracle_jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be a finite number, got {value}"))?
            }
            "--seed" => seeds.push(
                value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?,
            ),
            "--seeds" => {
                let parsed = value
                    .split(',')
                    .map(str::trim)
                    .filter(|seed| !seed.is_empty())
                    .map(|seed| {
                        seed.parse::<u64>().map_err(|_| {
                            format!("--seeds contains an invalid whole number: {seed}")
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if parsed.is_empty() {
                    return Err("--seeds must contain at least one whole number".to_owned());
                }
                seeds.extend(parsed);
            }
            _ => return Err(format!("Unknown run-three-way-experiments option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let output_dir = output_dir.ok_or("Missing --output-dir")?;
    let oracle_jar = oracle_jar.ok_or("Missing --oracle-jar")?;
    let policy_packs = policy_packs.ok_or("Missing --policy-packs")?;
    if seeds.is_empty() {
        // Stable default seeds make the ordinary command a multi-seed run.
        seeds = vec![20_260_826, 20_260_827, 20_260_828];
    }
    let configuration = ThreeWayExperimentConfig::new(seeds, epochs, batch_size, learning_rate)?;
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let input_provenance =
        verify_experiment_input_provenance(&dataset, &input, &oracle_jar, &policy_packs)?;
    ensure_fresh_output_directory(&output_dir)?;
    fs::create_dir_all(&output_dir).map_err(|error| error.to_string())?;
    let report = run_three_way_experiment(&dataset, input_provenance, configuration, &output_dir)?;
    let report_path = output_dir.join("three-way-experiment-report.json");
    report.save(&report_path)?;
    println!(
        "Three-way CPU experiment complete: seeds={:?}, models={}, report={}",
        report.configuration.seeds,
        report
            .seed_runs
            .iter()
            .flat_map(|seed| seed.protocols.iter())
            .filter(|protocol| protocol.model_artifact.is_some())
            .count(),
        report_path.display(),
    );
    for aggregate in &report.aggregate_protocols {
        println!(
            "aggregate {}: runs={}, mean_accuracy={:.6}, range=[{:.6}, {:.6}], confusion={:?}",
            aggregate.protocol,
            aggregate.scored_runs,
            aggregate.mean_accuracy,
            aggregate.minimum_accuracy,
            aggregate.maximum_accuracy,
            aggregate.summed_confusion_matrix,
        );
    }
    Ok(())
}

fn run_binary_three_seed_experiment_command(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output_dir = None;
    let mut oracle_jar = None;
    let mut policy_packs = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seeds = Vec::new();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output-dir" => output_dir = Some(PathBuf::from(value)),
            "--oracle-jar" => oracle_jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be finite, got {value}"))?
            }
            "--seeds" => {
                seeds = value
                    .split(',')
                    .map(str::trim)
                    .filter(|seed| !seed.is_empty())
                    .map(|seed| {
                        seed.parse::<u64>()
                            .map_err(|_| format!("--seeds contains invalid seed {seed}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            _ => {
                return Err(format!(
                    "Unknown run-binary-three-seed-experiment option: {flag}"
                ));
            }
        }
        index += 2;
    }
    if seeds.is_empty() {
        seeds = vec![20_260_826, 20_260_827, 20_260_828];
    }
    seeds.sort_unstable();
    seeds.dedup();
    if seeds.len() != 3 {
        return Err(format!(
            "binary three-seed experiment requires exactly three distinct seeds, got {seeds:?}"
        ));
    }
    let input = input.ok_or("Missing --input")?;
    let output_dir = output_dir.ok_or("Missing --output-dir")?;
    let oracle_jar = oracle_jar.ok_or("Missing --oracle-jar")?;
    let policy_packs = policy_packs.ok_or("Missing --policy-packs")?;
    ensure_fresh_output_directory(&output_dir)?;
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let provenance =
        verify_experiment_input_provenance(&dataset, &input, &oracle_jar, &policy_packs)?;
    let configuration = ThreeWayExperimentConfig::new(seeds, epochs, batch_size, learning_rate)?;
    let report =
        run_binary_three_seed_experiment(&dataset, provenance, configuration, &output_dir)?;
    let report_path = output_dir.join("binary-three-seed-experiment-report.json");
    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "Binary three-seed experiment complete: mean_test_accuracy={:.6}, mean_challenge_accuracy={:.6}, report={}",
        report.mean_test_accuracy,
        report.mean_challenge_accuracy,
        report_path.display()
    );
    Ok(())
}

const OPTIONAL_CLOSED_OBJECT_FEATURE_INDEX: usize = 65;

fn run_feature_ablation(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut reference_report = None;
    let mut output = None;
    let mut feature_index = OPTIONAL_CLOSED_OBJECT_FEATURE_INDEX;
    let mut seeds = vec![20_260_826, 20_260_827, 20_260_828];
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--reference-report" => reference_report = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--feature-index" => {
                feature_index = value
                    .parse()
                    .map_err(|_| format!("--feature-index must be a whole number, got {value}"))?
            }
            "--seeds" => {
                seeds = value
                    .split(',')
                    .map(str::trim)
                    .filter(|seed| !seed.is_empty())
                    .map(|seed| {
                        seed.parse::<u64>()
                            .map_err(|_| format!("--seeds contains invalid seed {seed}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            _ => return Err(format!("Unknown run-feature-ablation option: {flag}")),
        }
        index += 2;
    }
    if feature_index != OPTIONAL_CLOSED_OBJECT_FEATURE_INDEX {
        return Err(format!(
            "this bounded ablation requires feature index {OPTIONAL_CLOSED_OBJECT_FEATURE_INDEX}, got {feature_index}"
        ));
    }
    seeds.sort_unstable();
    seeds.dedup();
    if seeds != [20_260_826, 20_260_827, 20_260_828] {
        return Err(format!(
            "the ablation must replay the original three seeds [20260826, 20260827, 20260828], got {seeds:?}"
        ));
    }
    let input = input.ok_or("Missing --input")?;
    let reference_report = reference_report.ok_or("Missing --reference-report")?;
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; refusing to overwrite ablation evidence: {}",
            output.display()
        ));
    }

    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    dataset
        .require_benchmark_ready()
        .map_err(|reason| format!("feature ablation refused: {reason}"))?;
    if dataset.feature_version() != dcgaimodel::features::DCG_FEATURE_V6_VERSION {
        return Err(format!(
            "feature ablation requires {}, got {}",
            dcgaimodel::features::DCG_FEATURE_V6_VERSION,
            dataset.feature_version()
        ));
    }
    let feature_name = dcgaimodel::features::DCG_FEATURE_V6_NAMES[feature_index];
    if feature_name != "root_optional_fields_added_to_closed_object" {
        return Err(format!(
            "feature index {feature_index} unexpectedly resolves to {feature_name}"
        ));
    }

    let standard = PreparedDcgDataset::new(
        format!("{}-feature-65-standard", dataset.dataset_version()),
        dataset
            .records()
            .iter()
            .filter(|record| record.dataset_role == DatasetRole::Standard)
            .cloned()
            .collect(),
    )
    .map_err(|error| error.to_string())?;
    let challenge = dataset
        .records()
        .iter()
        .filter(|record| record.dataset_role == DatasetRole::Challenge)
        .collect::<Vec<_>>();
    if challenge.is_empty() {
        return Err("feature ablation requires the persisted challenge family".to_owned());
    }

    let reference_bytes = fs::read(&reference_report).map_err(|error| error.to_string())?;
    let reference: serde_json::Value =
        serde_json::from_slice(&reference_bytes).map_err(|error| error.to_string())?;
    let reference_runs = reference
        .get("seed_runs")
        .and_then(serde_json::Value::as_array)
        .ok_or("reference report is missing seed_runs")?;
    let mut seed_reports = Vec::with_capacity(seeds.len());
    let mut all_match = true;
    for seed in seeds {
        let split = standard
            .split_by_group(
                DatasetSplitConfig::new(0.70, 0.15, 0.15, seed)
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
        let (bucket_counts, bucket_predictions) =
            fit_feature_bucket_rule(split.train().records(), feature_index)?;
        let test_metrics = evaluate_feature_bucket_rule(
            split.test().records().iter().collect::<Vec<_>>().as_slice(),
            feature_index,
            bucket_predictions,
        )?;
        let challenge_metrics =
            evaluate_feature_bucket_rule(&challenge, feature_index, bucket_predictions)?;
        let test_metrics_json = binary_metrics_json(test_metrics);
        let challenge_metrics_json = binary_metrics_json(challenge_metrics);
        let reference_seed = reference_runs
            .iter()
            .find(|run| run.get("seed").and_then(serde_json::Value::as_u64) == Some(seed))
            .ok_or_else(|| format!("reference report has no seed {seed}"))?;
        let test_matches = reference_seed.get("test_metrics") == Some(&test_metrics_json);
        let challenge_matches =
            reference_seed.get("challenge_metrics") == Some(&challenge_metrics_json);
        all_match &= test_matches && challenge_matches;
        seed_reports.push(serde_json::json!({
            "seed": seed,
            "training_records": split.train().len(),
            "validation_records": split.validation().len(),
            "test_records": split.test().len(),
            "challenge_records": challenge.len(),
            "training_bucket_counts": {
                "feature_below_0_5": {"non_breaking": bucket_counts[0][0], "breaking": bucket_counts[0][1]},
                "feature_at_least_0_5": {"non_breaking": bucket_counts[1][0], "breaking": bucket_counts[1][1]}
            },
            "learned_rule": {
                "feature_below_0_5_prediction": if bucket_predictions[0] == 1.0 { "breaking" } else { "non_breaking" },
                "feature_at_least_0_5_prediction": if bucket_predictions[1] == 1.0 { "breaking" } else { "non_breaking" }
            },
            "test_metrics": test_metrics_json,
            "challenge_metrics": challenge_metrics_json,
            "matches_full_model_test": test_matches,
            "matches_full_model_challenge": challenge_matches
        }));
    }
    let output_document = serde_json::json!({
        "format_version": "dcg-one-feature-ablation-v1",
        "status": if all_match { "CONFIRMED" } else { "DIFFERS" },
        "scope": "Existing FORWARD/FULL optional-field corpus only; no JAR was loaded or executed.",
        "input": {
            "dataset_path": input.display().to_string(),
            "dataset_sha256": sha256_file(&input)?,
            "records": dataset.len(),
            "benchmark_ready": dataset.benchmark_ready(),
            "reference_full_model_report_path": reference_report.display().to_string(),
            "reference_full_model_report_sha256": format!("{:x}", Sha256::digest(&reference_bytes))
        },
        "target": "binary_breaking",
        "class_order": ["non_breaking", "breaking"],
        "single_feature": {
            "index": feature_index,
            "name": feature_name,
            "threshold": 0.5,
            "all_other_features_used": false
        },
        "training_method": "For each seed, independently fit the majority binary label in the <0.5 and >=0.5 feature buckets using only that seed's training partition.",
        "split_contract": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "seed_runs": seed_reports,
        "matches_full_model_on_every_test_and_challenge_split": all_match,
        "conclusion": if all_match {
            "The full model's 100% result is fully explained by feature index 65 on this corpus; this benchmark confirms mechanical wiring and does not demonstrate generalization beyond that feature."
        } else {
            "The one-feature baseline does not fully explain the persisted full-model result."
        }
    });
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    fs::write(
        &output,
        serde_json::to_vec_pretty(&output_document).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "Feature-65 ablation complete: matches_full_model={}, output={}",
        all_match,
        output.display()
    );
    Ok(())
}

fn fit_feature_bucket_rule(
    records: &[dcgaimodel::models::PreparedDcgRecord],
    feature_index: usize,
) -> Result<([[usize; 2]; 2], [f64; 2]), String> {
    let mut counts = [[0usize; 2]; 2];
    for record in records {
        let bucket = usize::from(
            record
                .features
                .get(feature_index)
                .map_err(|error| error.to_string())?
                >= 0.5,
        );
        let label = match record.compatibility_label {
            Some(CompatibilityLabel::Breaking) => 1,
            Some(CompatibilityLabel::Safe) | Some(CompatibilityLabel::Warning) => 0,
            None => {
                return Err(format!(
                    "record {} has no compatibility label",
                    record.record_id
                ));
            }
        };
        counts[bucket][label] += 1;
    }
    let mut predictions = [0.0; 2];
    for bucket in 0..2 {
        if counts[bucket][0] == 0 && counts[bucket][1] == 0 {
            return Err(format!(
                "training split has no records in feature bucket {bucket}"
            ));
        }
        if counts[bucket][0] == counts[bucket][1] {
            return Err(format!(
                "training split has a tied label vote in feature bucket {bucket}: {:?}",
                counts[bucket]
            ));
        }
        predictions[bucket] = f64::from(counts[bucket][1] > counts[bucket][0]);
    }
    Ok((counts, predictions))
}

fn evaluate_feature_bucket_rule(
    records: &[&dcgaimodel::models::PreparedDcgRecord],
    feature_index: usize,
    bucket_predictions: [f64; 2],
) -> Result<ClassificationMetrics, String> {
    let mut predictions = Vec::with_capacity(records.len());
    let mut targets = Vec::with_capacity(records.len());
    for record in records {
        let bucket = usize::from(
            record
                .features
                .get(feature_index)
                .map_err(|error| error.to_string())?
                >= 0.5,
        );
        let label = record
            .compatibility_label
            .ok_or_else(|| format!("record {} has no compatibility label", record.record_id))?;
        predictions.push(bucket_predictions[bucket]);
        targets.push(label.binary_breaking());
    }
    evaluate_binary_classification(&predictions, &targets).map_err(|error| error.to_string())
}

fn binary_metrics_json(metrics: ClassificationMetrics) -> serde_json::Value {
    serde_json::json!({
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "confusion_matrix": [
            [metrics.confusion_matrix.true_negative(), metrics.confusion_matrix.false_positive()],
            [metrics.confusion_matrix.false_negative(), metrics.confusion_matrix.true_positive()]
        ]
    })
}

fn ensure_fresh_output_directory(path: &Path) -> Result<(), String> {
    if path.exists() {
        if !path.is_dir() {
            return Err(format!(
                "--output-dir is not a directory: {}",
                path.display()
            ));
        }
        if fs::read_dir(path)
            .map_err(|error| error.to_string())?
            .next()
            .is_some()
        {
            return Err(format!(
                "--output-dir must be empty to prevent overwriting an experiment: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

fn verify_experiment_input_provenance(
    dataset: &PreparedDcgDataset,
    dataset_path: &Path,
    oracle_jar: &Path,
    policy_packs: &Path,
) -> Result<TrainingInputProvenance, String> {
    let dataset_sha256 = sha256_file(dataset_path)?;
    let oracle_jar_sha256 = sha256_file(oracle_jar)?;
    let policy_packs_sha256 = sha256_file(policy_packs)?;
    let dataset_jar_hashes = dataset
        .records()
        .iter()
        .filter_map(|record| {
            record
                .generation
                .as_ref()
                .map(|generation| generation.oracle_jar_sha256.clone())
        })
        .collect::<BTreeSet<_>>();
    let dataset_policy_hashes = dataset
        .records()
        .iter()
        .filter_map(|record| {
            record
                .generation
                .as_ref()
                .map(|generation| generation.policy_packs_sha256.clone())
        })
        .collect::<BTreeSet<_>>();
    if dataset_jar_hashes.len() != 1 || dataset_policy_hashes.len() != 1 {
        return Err(format!(
            "prepared dataset must have exactly one generated oracle and policy-pack identity; found jar={dataset_jar_hashes:?}, policies={dataset_policy_hashes:?}"
        ));
    }
    if dataset_jar_hashes.first() != Some(&oracle_jar_sha256) {
        return Err(format!(
            "--oracle-jar SHA-256 does not match the dataset's oracle evidence: expected {:?}, got {oracle_jar_sha256}",
            dataset_jar_hashes.first()
        ));
    }
    if dataset_policy_hashes.first() != Some(&policy_packs_sha256) {
        return Err(format!(
            "--policy-packs SHA-256 does not match the dataset's oracle evidence: expected {:?}, got {policy_packs_sha256}",
            dataset_policy_hashes.first()
        ));
    }
    TrainingInputProvenance {
        dataset_sha256,
        oracle_jar_sha256,
        policy_packs_sha256,
    }
    .validate()
    .map_err(|error| error.to_string())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let contents = fs::read(path).map_err(|error| {
        format!(
            "could not read pinned input {}: {error}",
            path.to_string_lossy()
        )
    })?;
    Ok(format!("{:x}", Sha256::digest(contents)))
}

fn audit(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut promotions = None;
    let mut seed = 42u64;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--promotions" => promotions = Some(PathBuf::from(value)),
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            _ => return Err(format!("Unknown audit option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let split_config =
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?;
    let binary = dataset.training_readiness(TargetMode::BinaryBreaking, split_config);
    let three_way = dataset.training_readiness(TargetMode::ThreeWayCompatibility, split_config);
    let promotion_manifest = promotions
        .map(|path| OracleInvariantPromotionManifest::load(&path))
        .transpose()?;
    let generalization = promotion_manifest.as_ref().map_or_else(
        || dataset.generalization_readiness(),
        |manifest| dataset.generalization_readiness_with_promotions(manifest),
    );
    let challenge_families = dataset
        .records()
        .iter()
        .filter(|record| record.dataset_role == DatasetRole::Challenge)
        .map(|record| record.family_id.as_str())
        .collect::<BTreeSet<_>>();
    let challenge_records = dataset
        .records()
        .iter()
        .filter(|record| record.dataset_role == DatasetRole::Challenge)
        .count();
    println!(
        "Dataset audit: version={}, feature_version={}, records={}, families={}, challenge_records={}, challenge_families={}, binary_ready={}, three_way_ready={}",
        dataset.dataset_version(),
        dataset.feature_version(),
        dataset.len(),
        binary.statistics.independent_families,
        challenge_records,
        challenge_families.len(),
        binary.ready_for_training,
        three_way.ready_for_training,
    );
    match dataset.split_by_group(split_config) {
        Ok(split) => {
            for (name, partition) in [
                ("train", split.train()),
                ("validation", split.validation()),
                ("test", split.test()),
            ] {
                let mut labels = BTreeMap::<&str, usize>::new();
                let mut policies = BTreeMap::<&str, usize>::new();
                let mut mutations = BTreeMap::<&str, usize>::new();
                let mut families = BTreeSet::new();
                for record in partition.records() {
                    *labels
                        .entry(
                            record
                                .compatibility_label
                                .map_or("missing", |label| label.as_str()),
                        )
                        .or_default() += 1;
                    *policies.entry(&record.policy_pack).or_default() += 1;
                    if let Some(generation) = &record.generation {
                        *mutations.entry(&generation.declared_mutation).or_default() += 1;
                    }
                    families.insert(&record.split_group_id);
                }
                println!(
                    "{name}: records={}, families={}, labels={labels:?}, policies={policies:?}, mutations={mutations:?}",
                    partition.len(),
                    families.len(),
                );
            }
        }
        Err(error) => println!("Normal split unavailable: {error}"),
    }
    println!(
        "Shortcut audit: policy×label={:?}",
        generalization.policy_by_label
    );
    println!(
        "Shortcut audit: mutation×label={:?}",
        generalization.mutation_by_label
    );
    println!(
        "Shortcut audit: policy×mutation×label={:?}",
        generalization.policy_mutation_by_label
    );
    println!(
        "Counterfactual audit: family_mutation_pairs={}, complete_three_policy_pairs={}, observed_oracle_invariant_mutations={:?}, shortcut_risks={:?}",
        generalization.family_mutation_pairs,
        generalization.complete_policy_counterfactual_pairs,
        generalization.observed_oracle_invariant_mutations,
        generalization.shortcut_risks,
    );
    println!(
        "Optional-field structural coverage: {:?}",
        generalization.optional_field_profile_coverage
    );
    for exception in &generalization.oracle_invariant_exceptions {
        println!(
            "oracle-invariant mutation {}: policies={:?}, labels={:?}, rationale={}",
            exception.mutation,
            exception.observed_policies,
            exception.observed_labels,
            exception.rationale,
        );
    }
    println!(
        "Challenge audit: standard_families={}, family_leakage={}, pair_leakage={}, benchmark_ready={}, reasons={:?}",
        generalization.standard_families,
        generalization.challenge_family_leakage,
        generalization.challenge_pair_leakage,
        generalization.ready_for_generalization_benchmark,
        generalization.reasons,
    );
    for protocol in generalization.challenge_protocols {
        println!(
            "challenge {}: records={}, families={}, policies={}, mutations={}, labels={:?}, meaningful={}, reason={:?}",
            protocol.protocol,
            protocol.records,
            protocol.families,
            protocol.policies,
            protocol.mutations,
            protocol.labels,
            protocol.meaningful,
            protocol.reason,
        );
    }
    Ok(())
}

fn oracle_conformance(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut jar = None;
    let mut policy_packs = None;
    let mut workspace = None;
    let mut policies = Vec::new();
    let mut source_profile = SourceSamplingProfile::Broad;
    let mut compatibility_modes = Vec::new();
    let mut mutation_families = Vec::new();
    let mut max = 50usize;
    let mut seed = 42u64;
    let mut min_families = 25usize;
    let mut min_policies = 3usize;
    let mut min_checks = 75usize;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            "--policy" => policies.push(value.clone()),
            "--source-profile" => {
                source_profile = SourceSamplingProfile::parse(value).ok_or_else(|| {
                    format!(
                        "--source-profile must be broad, optional-open, optional-closed, or matched-optional, got {value}"
                    )
                })?
            }
            "--mode" => compatibility_modes.push(
                OracleCompatibilityMode::parse(value).ok_or_else(|| {
                    format!("--mode must be BACKWARD, FORWARD, or FULL, got {value}")
                })?,
            ),
            "--mutation" => {
                let mutation = MutationKind::parse(value)
                    .ok_or_else(|| format!("Unknown mutation family for --mutation: {value}"))?;
                mutation_families.push(mutation.as_str().to_owned());
            }
            "--max" => {
                max = value
                    .parse()
                    .map_err(|_| format!("--max must be a whole number, got {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            "--min-families" => {
                min_families = value
                    .parse()
                    .map_err(|_| format!("--min-families must be a whole number, got {value}"))?
            }
            "--min-policies" => {
                min_policies = value
                    .parse()
                    .map_err(|_| format!("--min-policies must be a whole number, got {value}"))?
            }
            "--min-checks" => {
                min_checks = value
                    .parse()
                    .map_err(|_| format!("--min-checks must be a whole number, got {value}"))?
            }
            _ => return Err(format!("Unknown oracle-conformance option: {flag}")),
        }
        index += 2;
    }
    let (input, output, jar, policy_packs, workspace) = (
        input.ok_or("Missing --input")?,
        output.ok_or("Missing --output")?,
        jar.ok_or("Missing --jar")?,
        policy_packs.ok_or("Missing --policy-packs")?,
        workspace.ok_or("Missing --workspace")?,
    );
    if max == 0 || min_families == 0 || min_policies == 0 || min_checks == 0 {
        return Err("conformance limits must be positive".to_owned());
    }
    if policies.is_empty() {
        policies = approved_policy_names(&policy_packs)?;
    }
    if compatibility_modes.is_empty() {
        compatibility_modes = OracleCompatibilityMode::all().to_vec();
    }
    compatibility_modes.sort_unstable();
    compatibility_modes.dedup();
    let source = JsonSchemaBenchSource {
        path: input,
        source: "jsonschemabench-conformance".to_owned(),
    };
    let source_pool_limit = if source_profile == SourceSamplingProfile::MatchedOptional {
        max.saturating_mul(4)
    } else {
        max
    };
    let seeds = source
        .load_sampled_with_profile(source_pool_limit, seed, source_profile)
        .map_err(|error| error.to_string())?;
    let oracle = PinnedOracle::new(OracleConfig {
        java_program: PathBuf::from("java"),
        jar_path: jar,
        policy_packs_path: policy_packs,
    })
    .map_err(|error| error.to_string())?;
    let thresholds = InvariantEvidenceConfig {
        min_independent_families: min_families,
        min_policies,
        min_oracle_checks: min_checks,
    };
    let report = if source_profile == SourceSamplingProfile::MatchedOptional {
        if mutation_families
            .iter()
            .any(|mutation| mutation != "optional_field_added")
        {
            return Err("matched-optional only supports optional_field_added".to_owned());
        }
        build_matched_optional_field_conformance_matrix(
            &oracle,
            &workspace,
            &policies,
            &compatibility_modes,
            thresholds,
            max,
            seeds,
        )
    } else {
        build_oracle_conformance_matrix(
            &oracle,
            &workspace,
            &policies,
            &compatibility_modes,
            &mutation_families,
            thresholds,
            seeds,
        )
    }
    .map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    report.save(&output)?;
    println!(
        "Oracle conformance: preflights={}, runs={}, cells={}, cross_policy={}, jar_sha256={}, policy_packs_sha256={}, output={}",
        report.preflight_runs.len(),
        report.runs.len(),
        report.cells.len(),
        report.cross_policy.len(),
        report.oracle_jar_sha256,
        report.policy_packs_sha256,
        output.display()
    );
    for evidence in &report.cross_policy {
        println!(
            "{} {}: families={}, policies={:?}, accepted_policies={:?}, checks={}, accepted_checks={}, accepted_labels={:?}, all_outcomes={:?}, candidate={}",
            evidence.mutation_family,
            evidence.compatibility_mode.as_str(),
            evidence.independent_families,
            evidence.policies_checked,
            evidence.accepted_policies_checked,
            evidence.oracle_checks,
            evidence.accepted_oracle_checks,
            evidence.accepted_labels_observed,
            evidence.labels_observed,
            evidence.candidate_invariant
        );
    }
    Ok(())
}

/// Returns every declared approved policy name from the immutable pack file.
/// Conformance defaults to this complete set: silently auditing only the
/// historical baseline/strict/relaxed trio would make an expanded approved
/// V5/V6 pack look more complete than it is.
fn approved_policy_names(policy_packs: &Path) -> Result<Vec<String>, String> {
    let document = fs::read_to_string(policy_packs).map_err(|error| error.to_string())?;
    let parsed =
        serde_json::from_str::<serde_json::Value>(&document).map_err(|error| error.to_string())?;
    let packs = parsed
        .get("packs")
        .and_then(serde_json::Value::as_object)
        .ok_or("policy-pack file must contain an object `packs`")?;
    let names = packs.keys().cloned().collect::<Vec<_>>();
    if names.is_empty() {
        return Err("policy-pack file contains no approved packs".to_owned());
    }
    Ok(names)
}

/// Rebuilds derived conformance evidence after rejecting raw exit-1 runs that
/// contain an uncaught JVM exception rather than a compatibility decision.
/// Raw JAR output, hashes, modes, policies, and non-fatal outcomes are kept
/// exactly as captured; this command never invokes the oracle or invents a
/// new label.
fn reclassify_conformance(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("Unknown reclassify-conformance option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; choose a new evidence path: {}",
            output.display()
        ));
    }
    let mut report = OracleConformanceReport::load(&input)?;
    let mut corrected = 0usize;
    for run in &mut report.runs {
        if run.exit_code == 1 && has_fatal_oracle_runtime_failure(&run.stdout, &run.stderr) {
            run.outcome = "rejected".to_owned();
            corrected += 1;
        }
    }
    report.rebuild_aggregates();
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    report.save(&output)?;
    println!(
        "Reclassified conformance: fatal_exit_one_rejected={}, runs={}, jar_sha256={}, policy_packs_sha256={}, output={}",
        corrected,
        report.runs.len(),
        report.oracle_jar_sha256,
        report.policy_packs_sha256,
        output.display()
    );
    Ok(())
}

/// Combines independent, hash-identical conformance samples into one reviewable
/// evidence artifact. It preserves every raw invocation and refuses duplicate
/// family/mutation/mode/policy cells rather than silently hiding evidence.
fn merge_conformance(arguments: Vec<String>) -> Result<(), String> {
    let mut inputs = Vec::new();
    let mut output = None;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => inputs.push(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("Unknown merge-conformance option: {flag}")),
        }
        index += 2;
    }
    if inputs.len() < 2 {
        return Err("merge-conformance requires at least two --input reports".to_owned());
    }
    let output = output.ok_or("Missing --output")?;
    if output.exists() {
        return Err(format!(
            "--output already exists; choose a new evidence path: {}",
            output.display()
        ));
    }

    let first_input = &inputs[0];
    let first = OracleConformanceReport::load(first_input)?;
    let jar_hash = first.oracle_jar_sha256.clone();
    let policy_hash = first.policy_packs_sha256.clone();
    let thresholds = first.thresholds.clone();
    let mut runs = first.runs;
    let mut seen = runs
        .iter()
        .map(|run| {
            (
                run.family_id.clone(),
                run.mutation_family.clone(),
                run.compatibility_mode,
                run.policy_pack.clone(),
            )
        })
        .collect::<BTreeSet<_>>();

    for input in inputs.iter().skip(1) {
        let report = OracleConformanceReport::load(input)?;
        if report.oracle_jar_sha256 != jar_hash
            || report.policy_packs_sha256 != policy_hash
            || report.thresholds != thresholds
        {
            return Err(format!(
                "cannot merge {}: JAR hash, policy-pack hash, or evidence thresholds differ from {}",
                input.display(),
                first_input.display()
            ));
        }
        for run in report.runs {
            let identity = (
                run.family_id.clone(),
                run.mutation_family.clone(),
                run.compatibility_mode,
                run.policy_pack.clone(),
            );
            if !seen.insert(identity) {
                return Err(format!(
                    "cannot merge {}: duplicate family/mutation/mode/policy evidence cell",
                    input.display()
                ));
            }
            runs.push(run);
        }
    }

    let merged = OracleConformanceReport::new(jar_hash, policy_hash, thresholds, runs);
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    merged.save(&output)?;
    println!(
        "Merged conformance: reports={}, runs={}, cells={}, cross_policy={}, jar_sha256={}, policy_packs_sha256={}, output={}",
        inputs.len(),
        merged.runs.len(),
        merged.cells.len(),
        merged.cross_policy.len(),
        merged.oracle_jar_sha256,
        merged.policy_packs_sha256,
        output.display()
    );
    Ok(())
}

fn promote_invariants(arguments: Vec<String>) -> Result<(), String> {
    let mut evidence = None;
    let mut output = None;
    let mut existing = None;
    let mut selections = Vec::new();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--evidence" => evidence = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--existing" => existing = Some(PathBuf::from(value)),
            "--select" => {
                let (key, rationale) = value
                    .split_once('=')
                    .ok_or("--select must use mutation:MODE:policy=rationale")?;
                let mut parts = key.split(':');
                let (Some(mutation), Some(mode), Some(policy), None) =
                    (parts.next(), parts.next(), parts.next(), parts.next())
                else {
                    return Err("--select must use mutation:MODE:policy=rationale".to_owned());
                };
                let mode = OracleCompatibilityMode::parse(mode)
                    .ok_or("--select mode must be BACKWARD, FORWARD, or FULL")?;
                selections.push((
                    mutation.to_owned(),
                    mode,
                    policy.to_owned(),
                    rationale.to_owned(),
                ));
            }
            _ => return Err(format!("Unknown promote-invariants option: {flag}")),
        }
        index += 2;
    }
    let report = OracleConformanceReport::load(&evidence.ok_or("Missing --evidence")?)?;
    let manifest = report.promote(&selections)?;
    let manifest = if let Some(existing) = existing {
        OracleInvariantPromotionManifest::load(&existing)?.merge(manifest)?
    } else {
        manifest
    };
    let output = output.ok_or("Missing --output")?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    manifest.save(&output)?;
    println!(
        "Promoted {} qualified oracle invariants: {}",
        manifest.promotions.len(),
        output.display()
    );
    Ok(())
}

fn generate(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut jar = None;
    let mut policy_packs = None;
    let mut workspace = None;
    let mut source = "jsonschemabench".to_owned();
    let mut policies = Vec::new();
    let mut source_profile = SourceSamplingProfile::Broad;
    let mut compatibility_mode = OracleCompatibilityMode::Backward;
    let mut mutation_families = Vec::new();
    let mut retain_variant_families = Vec::new();
    let mut max = 100usize;
    let mut seed = 42u64;
    let mut oracle_workers = 1usize;
    let mut per_outcome = None;
    let mut per_policy_mutation_outcome = None;
    let mut challenge_family_ratio = 0.15f64;
    let mut target_records = None;
    let mut target_standard_families = None;
    let mut target_challenge_families = None;
    let mut target_counterfactual_pairs = None;
    let mut optional_profile_standard_families = None;
    let mut optional_profile_challenge_families = None;
    let mut promotions = None;
    let mut dataset_version = "dcg-oracle-generated-v1".to_owned();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--jar" => jar = Some(PathBuf::from(value)),
            "--policy-packs" => policy_packs = Some(PathBuf::from(value)),
            "--workspace" => workspace = Some(PathBuf::from(value)),
            "--source" => source = value.clone(),
            "--policy" => policies.push(value.clone()),
            "--source-profile" => {
                source_profile = SourceSamplingProfile::parse(value).ok_or_else(|| {
                    format!(
                        "--source-profile must be broad, optional-open, optional-closed, or balanced-optional, got {value}"
                    )
                })?
            }
            "--mode" => {
                compatibility_mode = OracleCompatibilityMode::parse(value).ok_or_else(|| {
                    format!("--mode must be BACKWARD, FORWARD, or FULL, got {value}")
                })?
            }
            "--mutation" => {
                let mutation = MutationKind::parse(value)
                    .ok_or_else(|| format!("Unknown mutation family for --mutation: {value}"))?;
                mutation_families.push(mutation.as_str().to_owned());
            }
            "--retain-variants-for" => {
                let mutation = MutationKind::parse(value).ok_or_else(|| {
                    format!("Unknown mutation family for --retain-variants-for: {value}")
                })?;
                retain_variant_families.push(mutation.as_str().to_owned());
            }
            "--max" => {
                max = value
                    .parse::<usize>()
                    .map_err(|_| format!("--max must be a positive whole number, got {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            "--oracle-workers" => {
                oracle_workers = value.parse().map_err(|_| {
                    format!("--oracle-workers must be a positive whole number, got {value}")
                })?
            }
            "--per-outcome" => {
                per_outcome = Some(value.parse::<usize>().map_err(|_| {
                    format!("--per-outcome must be a positive whole number, got {value}")
                })?)
            }
            "--per-policy-mutation-outcome" => {
                per_policy_mutation_outcome = Some(value.parse::<usize>().map_err(|_| {
                    format!(
                        "--per-policy-mutation-outcome must be a positive whole number, got {value}"
                    )
                })?)
            }
            "--challenge-family-ratio" => {
                challenge_family_ratio = value.parse().map_err(|_| {
                    format!("--challenge-family-ratio must be in [0, 1), got {value}")
                })?
            }
            "--target-records" => {
                target_records = Some(value.parse::<usize>().map_err(|_| {
                    format!("--target-records must be a positive whole number, got {value}")
                })?)
            }
            "--target-standard-families" => {
                target_standard_families = Some(value.parse::<usize>().map_err(|_| {
                    format!("--target-standard-families must be a whole number, got {value}")
                })?)
            }
            "--target-challenge-families" => {
                target_challenge_families = Some(value.parse::<usize>().map_err(|_| {
                    format!(
                        "--target-challenge-families must be a positive whole number, got {value}"
                    )
                })?)
            }
            "--target-counterfactual-pairs" => {
                target_counterfactual_pairs = Some(value.parse::<usize>().map_err(|_| {
                    format!(
                        "--target-counterfactual-pairs must be a positive whole number, got {value}"
                    )
                })?)
            }
            "--min-optional-profile-standard-families" => {
                optional_profile_standard_families = Some(value.parse::<usize>().map_err(|_| {
                    format!(
                        "--min-optional-profile-standard-families must be a positive whole number, got {value}"
                    )
                })?)
            }
            "--min-optional-profile-challenge-families" => {
                optional_profile_challenge_families = Some(value.parse::<usize>().map_err(|_| {
                    format!(
                        "--min-optional-profile-challenge-families must be a positive whole number, got {value}"
                    )
                })?)
            }
            "--promotions" => promotions = Some(PathBuf::from(value)),
            "--dataset-version" => dataset_version = value.clone(),
            _ => return Err(format!("Unknown generate option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let output = output.ok_or("Missing --output")?;
    let jar = jar.ok_or("Missing --jar")?;
    let policy_packs = policy_packs.ok_or("Missing --policy-packs")?;
    let workspace = workspace.ok_or("Missing --workspace")?;
    if policies.is_empty() {
        policies = vec![
            "baseline".to_owned(),
            "strict".to_owned(),
            "relaxed".to_owned(),
        ];
    }
    let source = JsonSchemaBenchSource {
        path: input,
        source,
    };
    let mut config = GeneratorConfig::new(dataset_version, policies, max)
        .map_err(|error| error.to_string())?
        .with_seed(seed)
        .with_compatibility_mode(compatibility_mode);
    config = config
        .with_oracle_workers(oracle_workers)
        .map_err(|error| error.to_string())?;
    if !mutation_families.is_empty() {
        config = config
            .with_mutation_filter(mutation_families)
            .map_err(|error| error.to_string())?;
    }
    if !retain_variant_families.is_empty() {
        config = config
            .with_variant_retention(retain_variant_families)
            .map_err(|error| error.to_string())?;
    }
    if let Some(limit) = per_outcome {
        config = config
            .with_outcome_balance(limit)
            .map_err(|error| error.to_string())?;
    }
    if let Some(limit) = per_policy_mutation_outcome {
        config = config
            .with_policy_mutation_outcome_balance(limit)
            .map_err(|error| error.to_string())?;
    }
    config = config
        .with_challenge_family_ratio(challenge_family_ratio)
        .map_err(|error| error.to_string())?;
    if let Some(path) = promotions {
        config = config.with_promotion_manifest(OracleInvariantPromotionManifest::load(&path)?);
    }
    let target_values = [
        target_records,
        target_standard_families,
        target_challenge_families,
        target_counterfactual_pairs,
    ];
    if target_values.iter().any(Option::is_some) {
        let [
            Some(records),
            Some(standard_families),
            Some(challenge_families),
            Some(counterfactual_pairs),
        ] = target_values
        else {
            return Err("Coverage-driven generation requires --target-records, --target-standard-families, --target-challenge-families, and --target-counterfactual-pairs together".to_owned());
        };
        config = config.with_coverage_target(
            CoverageTarget::new(
                records,
                standard_families,
                challenge_families,
                counterfactual_pairs,
            )
            .map_err(|error| error.to_string())?,
        );
    }
    match (
        optional_profile_standard_families,
        optional_profile_challenge_families,
    ) {
        (None, None) => {}
        (Some(standard_families), Some(challenge_families)) => {
            if config.coverage_target.is_none() {
                return Err(
                    "optional root-profile coverage requires the four --target-* coverage options"
                        .to_owned(),
                );
            }
            config = config.with_optional_profile_coverage_target(
                OptionalProfileCoverageTarget::new(standard_families, challenge_families)
                    .map_err(|error| error.to_string())?,
            );
        }
        _ => {
            return Err(
                "provide both --min-optional-profile-standard-families and --min-optional-profile-challenge-families"
                    .to_owned(),
            );
        }
    }
    let oracle = PinnedOracle::new(OracleConfig {
        java_program: PathBuf::from("java"),
        jar_path: jar,
        policy_packs_path: policy_packs,
    })
    .map_err(|error| error.to_string())?;
    let seeds = source
        .load_sampled_with_profile(config.max_seed_schemas, config.seed, source_profile)
        .map_err(|error| error.to_string())?;
    let (mut dataset, report) = TrainingDataGenerator::new(oracle)
        .generate(&config, &workspace, seeds)
        .map_err(|error| error.to_string())?;
    let generalization = dataset.stamp_benchmark_readiness(config.promotion_manifest.as_ref());
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    dataset.save(&output).map_err(|error| error.to_string())?;
    println!(
        "Generated {} records ({} safe, {} warning, {} breaking, {} rejected, {} duplicates, {} quota-skipped) from {} sampled source schemas: {}",
        dataset.len(),
        report.oracle_safe,
        report.oracle_warning,
        report.oracle_breaking,
        report.oracle_rejected,
        report.duplicates_rejected,
        report.outcome_quota_skipped,
        report.seeds_seen,
        output.display()
    );
    if let Some(reached) = report.coverage_target_reached {
        println!(
            "Coverage-driven result: target_reached={reached}, reasons={:?}",
            report.coverage_reasons
        );
    }
    let readiness = dataset.training_readiness(
        TargetMode::BinaryBreaking,
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?,
    );
    println!(
        "Dataset report: families={}, policies={}, mutations={}, binary-ready={}, reasons={:?}",
        readiness.statistics.independent_families,
        readiness.statistics.policy_packs,
        readiness.statistics.mutation_categories,
        readiness.ready_for_training,
        readiness.reasons,
    );
    println!(
        "Generalization report: benchmark-ready={}, challenge_families={}, complete_three_policy_pairs={}, shortcut_risks={:?}, reasons={:?}",
        generalization.ready_for_generalization_benchmark,
        generalization.challenge_families,
        generalization.complete_policy_counterfactual_pairs,
        generalization.shortcut_risks,
        generalization.reasons,
    );
    Ok(())
}

fn train(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut output = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seed = 42u64;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be a finite number, got {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            _ => return Err(format!("Unknown train option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let output = output.ok_or("Missing --output")?;
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let split =
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?;
    let model = ModelConfig::new(dataset.records()[0].features.len(), vec![12, 6], 0.5)
        .map_err(|error| error.to_string())?;
    let training = TrainingConfig::new(epochs, batch_size).map_err(|error| error.to_string())?;
    let pipeline = DcgPipelineConfig::new(
        PredictionKind::BreakingChange,
        split,
        model,
        training,
        vec![0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
    )
    .map_err(|error| error.to_string())?;
    let result = pipeline
        .run(
            &dataset,
            Sgd::new(learning_rate).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
    let metadata = TrainingMetadata {
        optimizer: "sgd".to_owned(),
        epochs,
        batch_size,
        learning_rate: Some(learning_rate.to_string()),
        seed,
        training_samples: result.split.train().len(),
        validation_samples: result.split.validation().len(),
        test_samples: result.split.test().len(),
        dataset_id: dataset.dataset_version().to_owned(),
    }
    .validate()
    .map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    ModelArtifact::new_with_feature_version(
        "dcg-oracle-breaking-v2",
        dataset.feature_version(),
        result.model,
        result.scaler,
        metadata,
    )
    .map_err(|error| error.to_string())?
    .save(&output)
    .map_err(|error| error.to_string())?;
    ModelArtifact::load(&output).map_err(|error| error.to_string())?;
    println!(
        "Training complete: train={}, validation={}, test={}, final={:?}, reports={:?}, artifact={}",
        result.split.train().len(),
        result.split.validation().len(),
        result.split.test().len(),
        result.evaluation,
        result.classification_report,
        output.display()
    );
    println!(
        "Loss: train_first={:?}, train_last={:?}, validation_first={:?}, validation_last={:?}",
        result.training_history.epoch_losses().first(),
        result.training_history.epoch_losses().last(),
        result.training_history.validation_losses().first(),
        result.training_history.validation_losses().last(),
    );
    Ok(())
}

/// Runs the normal and three challenge evaluation protocols on one audited
/// prepared dataset. Challenge families never enter a protocol's training,
/// validation, or normal test split.
fn evaluate_protocols(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seeds = Vec::new();
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be a finite number, got {value}"))?
            }
            "--seed" => seeds.push(
                value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?,
            ),
            "--seeds" => {
                let parsed = value
                    .split(',')
                    .map(str::trim)
                    .filter(|seed| !seed.is_empty())
                    .map(|seed| {
                        seed.parse::<u64>().map_err(|_| {
                            format!("--seeds contains an invalid whole number: {seed}")
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if parsed.is_empty() {
                    return Err("--seeds must contain at least one whole number".to_owned());
                }
                seeds.extend(parsed);
            }
            _ => return Err(format!("Unknown evaluate-protocols option: {flag}")),
        }
        index += 2;
    }
    let dataset = PreparedDcgDataset::load(&input.ok_or("Missing --input")?)
        .map_err(|error| error.to_string())?;
    if seeds.is_empty() {
        seeds.push(42);
    }
    seeds.sort_unstable();
    seeds.dedup();
    for seed in seeds {
        println!("evaluation split seed={seed}");
        evaluate_protocols_for_seed(&dataset, epochs, batch_size, learning_rate, seed)?;
    }
    Ok(())
}

fn evaluate_protocols_for_seed(
    dataset: &PreparedDcgDataset,
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    seed: u64,
) -> Result<(), String> {
    let standard = standard_protocol_training_set(dataset, |_| true)?;
    let normal = run_binary_protocol(&standard, epochs, batch_size, learning_rate, seed)?;
    println!("protocol normal: test={:?}", normal.evaluation);

    let policies = standard
        .records()
        .iter()
        .map(|record| record.policy_pack.clone())
        .collect::<BTreeSet<_>>();
    for policy in policies {
        let training =
            standard_protocol_training_set(dataset, |record| record.policy_pack != policy)?;
        let challenge = dataset
            .challenge_subset(&ChallengeProtocol::HeldOutPolicy {
                policy_pack: policy.clone(),
            })
            .map_err(|error| error.to_string())?;
        let result = run_binary_protocol(&training, epochs, batch_size, learning_rate, seed)?;
        println!(
            "protocol held-out-policy:{policy}: training_records={}, challenge_records={}, metrics={:?}",
            training.len(),
            challenge.len(),
            evaluate_binary_challenge(&result, &challenge)?
        );
    }

    let mutations = standard
        .records()
        .iter()
        .filter_map(|record| {
            record
                .generation
                .as_ref()
                .map(|generation| generation.declared_mutation.clone())
        })
        .collect::<BTreeSet<_>>();
    for mutation in mutations {
        let training = standard_protocol_training_set(dataset, |record| {
            record
                .generation
                .as_ref()
                .is_none_or(|generation| generation.declared_mutation != mutation)
        })?;
        let challenge = dataset
            .challenge_subset(&ChallengeProtocol::HeldOutMutation {
                mutation: mutation.clone(),
            })
            .map_err(|error| error.to_string())?;
        let labels = challenge
            .records()
            .iter()
            .filter_map(|record| {
                record
                    .compatibility_label
                    .map(|label| label.as_str().to_owned())
            })
            .collect::<BTreeSet<_>>();
        if labels.len() < 2 {
            println!(
                "protocol held-out-mutation:{mutation}: unscored traceability challenge; labels={labels:?}"
            );
            continue;
        }
        let result = run_binary_protocol(&training, epochs, batch_size, learning_rate, seed)?;
        println!(
            "protocol held-out-mutation:{mutation}: training_records={}, challenge_records={}, metrics={:?}",
            training.len(),
            challenge.len(),
            evaluate_binary_challenge(&result, &challenge)?
        );
    }

    let paired_challenge = dataset
        .challenge_subset(&ChallengeProtocol::SameMutationDifferentPolicy)
        .map_err(|error| error.to_string())?;
    println!(
        "protocol same-mutation-different-policy: training_records={}, challenge_records={}, metrics={:?}",
        standard.len(),
        paired_challenge.len(),
        evaluate_binary_challenge(&normal, &paired_challenge)?
    );
    Ok(())
}

fn standard_protocol_training_set(
    dataset: &PreparedDcgDataset,
    keep: impl Fn(&dcgaimodel::models::PreparedDcgRecord) -> bool,
) -> Result<PreparedDcgDataset, String> {
    PreparedDcgDataset::new(
        format!("{}-protocol-training", dataset.dataset_version()),
        dataset
            .records()
            .iter()
            .filter(|record| record.dataset_role == DatasetRole::Standard && keep(record))
            .cloned()
            .collect(),
    )
    .map_err(|error| error.to_string())
}

fn run_binary_protocol(
    dataset: &PreparedDcgDataset,
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    seed: u64,
) -> Result<DcgPipelineResult, String> {
    let split =
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?;
    let model = ModelConfig::new(dataset.records()[0].features.len(), vec![12, 6], 0.5)
        .map_err(|error| error.to_string())?;
    let training = TrainingConfig::new(epochs, batch_size).map_err(|error| error.to_string())?;
    DcgPipelineConfig::new(
        PredictionKind::BreakingChange,
        split,
        model,
        training,
        vec![0.30, 0.40, 0.50, 0.60, 0.70, 0.80],
    )
    .map_err(|error| error.to_string())?
    .run(
        dataset,
        Sgd::new(learning_rate).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())
}

fn evaluate_binary_challenge(
    result: &DcgPipelineResult,
    challenge: &PreparedDcgDataset,
) -> Result<ClassificationMetrics, String> {
    let raw = challenge
        .to_dataset(PredictionKind::BreakingChange)
        .map_err(|error| error.to_string())?;
    let normalized = result
        .scaler
        .transform_dataset(&raw)
        .map_err(|error| error.to_string())?;
    let predictions = result
        .model
        .predict_batch(normalized.features())
        .map_err(|error| error.to_string())?
        .into_iter()
        .map(|prediction| {
            prediction
                .label()
                .map(f64::from)
                .ok_or("binary protocol produced a non-classification prediction".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let targets = normalized
        .targets()
        .iter()
        .map(|target| {
            (target.len() == 1)
                .then_some(target[0])
                .ok_or_else(|| "binary protocol target must contain one value".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    evaluate_binary_classification(&predictions, &targets).map_err(|error| error.to_string())
}

fn train_three_way(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seed = 42u64;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be a finite number, got {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            _ => return Err(format!("Unknown train-three-way option: {flag}")),
        }
        index += 2;
    }
    let input = input.ok_or("Missing --input")?;
    let dataset = PreparedDcgDataset::load(&input).map_err(|error| error.to_string())?;
    let readiness = dataset.training_readiness(
        TargetMode::ThreeWayCompatibility,
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?,
    );
    if !readiness.ready_for_training {
        return Err(format!(
            "Three-way dataset is not structurally ready: {:?}",
            readiness.reasons
        ));
    }
    let result = run_three_way_compatibility_pipeline(
        &dataset,
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?,
        ModelConfig::new(dataset.records()[0].features.len(), vec![12, 6], 0.5)
            .map_err(|error| error.to_string())?,
        TrainingConfig::new(epochs, batch_size).map_err(|error| error.to_string())?,
        Sgd::new(learning_rate).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "Three-way training complete: train={}, validation={}, test={}, evaluation={:?}",
        result.split.train().len(),
        result.split.validation().len(),
        result.split.test().len(),
        result.evaluation,
    );
    println!(
        "Cross-entropy: train_first={:?}, train_last={:?}, validation_first={:?}, validation_last={:?}",
        result.training_history.epoch_losses().first(),
        result.training_history.epoch_losses().last(),
        result.training_history.validation_losses().first(),
        result.training_history.validation_losses().last(),
    );
    Ok(())
}

fn evaluate_three_way_mutation(arguments: Vec<String>) -> Result<(), String> {
    let mut input = None;
    let mut mutation = None;
    let mut variant = None;
    let mut epochs = 100usize;
    let mut batch_size = 16usize;
    let mut learning_rate = 0.05f64;
    let mut seed = 42u64;
    let mut index = 0;
    while index < arguments.len() {
        let flag = &arguments[index];
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("Missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--mutation" => mutation = Some(value.clone()),
            "--variant" => variant = Some(value.clone()),
            "--epochs" => {
                epochs = value
                    .parse()
                    .map_err(|_| format!("--epochs must be a whole number, got {value}"))?
            }
            "--batch-size" => {
                batch_size = value
                    .parse()
                    .map_err(|_| format!("--batch-size must be a whole number, got {value}"))?
            }
            "--learning-rate" => {
                learning_rate = value
                    .parse()
                    .map_err(|_| format!("--learning-rate must be a finite number, got {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, got {value}"))?
            }
            _ => {
                return Err(format!(
                    "Unknown evaluate-three-way-mutation option: {flag}"
                ));
            }
        }
        index += 2;
    }
    let dataset = PreparedDcgDataset::load(&input.ok_or("Missing --input")?)
        .map_err(|error| error.to_string())?;
    let mutation = mutation.ok_or("Missing --mutation")?;
    let held_out_variant = variant.clone();
    let training = standard_protocol_training_set(&dataset, |record| {
        record.generation.as_ref().is_none_or(|generation| {
            generation.declared_mutation != mutation
                || held_out_variant.as_ref().is_some_and(|variant| {
                    structural_variant_key(generation).as_deref() != Some(variant)
                })
        })
    })?;
    let challenge = if let Some(variant) = &variant {
        PreparedDcgDataset::new(
            format!(
                "{}-challenge-{mutation}-{variant}",
                dataset.dataset_version()
            ),
            dataset
                .records()
                .iter()
                .filter(|record| {
                    record.dataset_role == DatasetRole::Challenge
                        && record.generation.as_ref().is_some_and(|generation| {
                            generation.declared_mutation == mutation
                                && structural_variant_key(generation).as_deref()
                                    == Some(variant.as_str())
                        })
                })
                .cloned()
                .collect(),
        )
        .map_err(|error| error.to_string())?
    } else {
        dataset
            .challenge_subset(&ChallengeProtocol::HeldOutMutation {
                mutation: mutation.clone(),
            })
            .map_err(|error| error.to_string())?
    };
    let labels = challenge
        .records()
        .iter()
        .filter_map(|record| {
            record
                .compatibility_label
                .map(|label| label.as_str().to_owned())
        })
        .collect::<BTreeSet<_>>();
    if labels.len() < 2 {
        return Err(format!(
            "held-out mutation `{mutation}` is traceability-only with labels={labels:?}"
        ));
    }
    let result = run_three_way_compatibility_pipeline(
        &training,
        DatasetSplitConfig::new(0.70, 0.15, 0.15, seed).map_err(|error| error.to_string())?,
        ModelConfig::new(training.records()[0].features.len(), vec![12, 6], 0.5)
            .map_err(|error| error.to_string())?,
        TrainingConfig::new(epochs, batch_size).map_err(|error| error.to_string())?,
        Sgd::new(learning_rate).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let challenge = challenge
        .to_target_dataset(TargetMode::ThreeWayCompatibility)
        .map_err(|error| error.to_string())?;
    let challenge = result
        .scaler
        .transform_dataset(&challenge)
        .map_err(|error| error.to_string())?;
    let predictions = challenge
        .features()
        .iter()
        .map(|features| result.model.predict(features))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    let evaluation =
        evaluate_three_way(&predictions, challenge.targets()).map_err(|error| error.to_string())?;
    println!(
        "three-way held-out-mutation:{mutation}: variant={variant:?}, training_records={}, challenge_records={}, labels={labels:?}, metrics={evaluation:?}",
        training.len(),
        challenge.len()
    );
    Ok(())
}
