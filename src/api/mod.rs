//! Network boundaries for advisory DCG model inference.

mod healthcheck;
mod shadow_inference;

pub use healthcheck::{
    DEFAULT_HEALTHCHECK_TIMEOUT, DEFAULT_HEALTHCHECK_URL, healthcheck_exit_code, probe_http_status,
};

pub use shadow_inference::{
    ErrorBody, ErrorResponse, FROZEN_V9_POLICY_PACK_SHA256, InferenceRequest, ProbabilityResponse,
    SeedPredictionResponse, ShadowInferenceResponse, ShadowInferenceService, frozen_v9_router,
    serve_frozen_v9,
};
