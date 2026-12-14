//! Replays the frozen shadow-inference API v1 contract fixtures in
//! `contracts/shadow-inference/v1/` against the real in-process router.

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use dcgaimodel::api::{ShadowInferenceService, frozen_v9_router};
use dcgaimodel::utils::sha256_hex;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use tower::ServiceExt;

const SMOKE_MANIFEST: &str = "data/external/kubernetes-openapi-v1/scored-accepted-v1/kubernetes-accepted-external-manifest-v3.json";
const SMOKE_RECORD: &str =
    "kubernetes.prescreen.v1.21.0-to-v1.22.0.io.k8s.api.networking.v1.HTTPIngressPath";

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn contract_dir() -> PathBuf {
    project_root().join("contracts/shadow-inference/v1")
}

fn read(name: &str) -> Vec<u8> {
    let path = contract_dir().join(name);
    fs::read(&path).unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
}

fn read_json(name: &str) -> Value {
    serde_json::from_slice(&read(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn index() -> Value {
    read_json("index.json")
}

fn cases(index: &Value) -> &[Value] {
    index["cases"]
        .as_array()
        .expect("index.json has a cases array")
}

fn field<'a>(case: &'a Value, key: &str) -> &'a str {
    case[key]
        .as_str()
        .unwrap_or_else(|| panic!("case {case} has no string `{key}`"))
}

fn app() -> Router {
    frozen_v9_router(ShadowInferenceService::load_frozen_v9(project_root()).unwrap())
}

#[test]
fn index_describes_the_v1_predict_endpoint() {
    let index = index();
    assert_eq!(index["version"], "v1");
    assert_eq!(index["method"], "POST");
    assert_eq!(index["path"], "/v1/shadow/predict");
    assert_eq!(index["request_content_type"], "application/json");
    let names: Vec<&str> = cases(&index)
        .iter()
        .map(|case| field(case, "name"))
        .collect();
    assert_eq!(
        names,
        [
            "predict-ok",
            "invalid-schema",
            "unsupported-schema",
            "unknown-policy-pack",
            "malformed-json"
        ]
    );
}

#[test]
fn index_hashes_match_fixture_files() {
    let index = index();
    for case in cases(&index) {
        for (file_key, hash_key) in [
            ("request", "request_sha256"),
            ("response", "response_sha256"),
        ] {
            let file = field(case, file_key);
            assert_eq!(
                sha256_hex(read(file)),
                field(case, hash_key),
                "SHA-256 of {file} differs from index.json; v1 fixtures are frozen"
            );
        }
    }
}

#[test]
fn smoke_request_fixture_is_the_manifest_record() {
    let manifest: Value =
        serde_json::from_slice(&fs::read(project_root().join(SMOKE_MANIFEST)).unwrap()).unwrap();
    let transition = manifest["transitions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|transition| transition["record_id"] == SMOKE_RECORD)
        .unwrap();
    assert_eq!(
        read_json("request.json"),
        serde_json::json!({
            "base_schema": transition["base_schema"],
            "candidate_schema": transition["candidate_schema"],
            "policy_pack": transition["policy_pack"],
        })
    );
}

#[tokio::test]
async fn every_contract_case_matches_the_live_router() {
    let index = index();
    for case in cases(&index) {
        let name = field(case, "name");
        let expected_status = StatusCode::from_u16(
            u16::try_from(case["status"].as_u64().expect("numeric status")).unwrap(),
        )
        .unwrap();

        let response = app()
            .oneshot(
                Request::builder()
                    .method(field(&index, "method"))
                    .uri(field(&index, "path"))
                    .header(header::CONTENT_TYPE, field(&index, "request_content_type"))
                    .body(Body::from(read(field(case, "request"))))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), expected_status, "case {name}: status");
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "application/json",
            "case {name}: content type"
        );
        let actual: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        let expected = read_json(field(case, "response"));
        assert_eq!(actual, expected, "case {name}: response JSON");

        if expected_status.is_client_error() || expected_status.is_server_error() {
            let error = expected["error"].as_object().expect("error envelope");
            assert_eq!(
                error.len(),
                2,
                "case {name}: envelope has only code + message"
            );
            assert!(error["code"].is_string() && error["message"].is_string());
        }
    }
}

#[tokio::test]
async fn response_200_probabilities_are_bit_identical() {
    let response = app()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/shadow/predict")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(read("request.json")))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let actual: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    let expected = read_json("response-200.json");

    let actual = actual["predictions"].as_array().unwrap();
    let expected = expected["predictions"].as_array().unwrap();
    assert_eq!(
        expected
            .iter()
            .map(|prediction| prediction["seed"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["20260826", "20260827", "20260828"]
    );
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        let seed = expected["seed"].as_str().unwrap();
        assert_eq!(actual["seed"], expected["seed"]);
        assert_eq!(actual["label"], expected["label"], "seed {seed}: label");
        assert!(matches!(
            expected["label"].as_str().unwrap(),
            "SAFE" | "WARNING" | "BREAKING"
        ));
        let mut sum = 0.0;
        for class in ["safe", "warning", "breaking"] {
            let got = actual["probabilities"][class].as_f64().unwrap();
            let want = expected["probabilities"][class].as_f64().unwrap();
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "seed {seed} {class}: {got:e} != {want:e}"
            );
            assert!((0.0..=1.0).contains(&want));
            sum += want;
        }
        assert!((sum - 1.0_f64).abs() <= 1e-9, "seed {seed}: sum {sum}");
    }
}
