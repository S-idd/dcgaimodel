# AI model system design

This diagram separates the official contract decision from the Rust model's
logging-only prediction. The Rust request carries the two raw schemas and the
policy-pack name; it does not carry a compatibility mode.

```mermaid
flowchart LR
    change["Old schema<br/>Proposed schema<br/>Policy pack"]

    subgraph spring["Spring Boot: official path"]
        direction TB
        engine["Compatibility rule engine<br/>checks requested mode and policy"]
        stored["Store official result<br/>status, breaking findings, warnings"]
        official["Official decision<br/>available to the caller"]
        dispatch["Bounded asynchronous<br/>shadow dispatch"]
        engine --> stored
        stored --> official
        stored -.-> dispatch
    end

    subgraph rust["Rust: AI shadow path"]
        direction TB
        request["POST /v1/shadow/predict<br/>raw schemas + policy name"]
        validate["Validate schemas<br/>and policy pack"]
        features["Extract 76 schema<br/>and policy features"]
        seed1["Seed 20260826<br/>frozen scaler + 76 → 12 → 6 → 3 model"]
        seed2["Seed 20260827<br/>frozen scaler + 76 → 12 → 6 → 3 model"]
        seed3["Seed 20260828<br/>frozen scaler + 76 → 12 → 6 → 3 model"]
        raw["Three separate labels<br/>and SAFE/WARNING/BREAKING probabilities"]
        request --> validate --> features
        features --> seed1
        features --> seed2
        features --> seed3
        seed1 --> raw
        seed2 --> raw
        seed3 --> raw
    end

    success["Structured shadow log<br/>official result + three raw predictions<br/>agreement only if all three match"]
    failure["Shadow failure log<br/>no change to official decision"]

    change --> engine
    dispatch -.-> request
    dispatch -- "queue full" --> failure
    request -- "unavailable or timeout" --> failure
    validate -- "invalid input" --> failure
    raw --> success
    stored -.-> success

    subgraph training["Offline training: frozen V9 artifacts"]
        direction LR
        labeled["68,820 generated examples<br/>labeled by the rule engine"]
        trainingFeatures["76 extracted features"]
        train["Train three seeds"]
        artifacts["Save each model's weights<br/>and scaler statistics"]
        labeled --> trainingFeatures --> train --> artifacts
    end

    artifacts -.-> seed1
    artifacts -.-> seed2
    artifacts -.-> seed3

    classDef input fill:#e8f2ff,stroke:#4577a6,color:#10243c,stroke-width:2px;
    classDef officialPath fill:#dff5f2,stroke:#238a87,color:#123b3a,stroke-width:2px;
    classDef shadowPath fill:#eee8ff,stroke:#7960b8,color:#302650,stroke-width:2px;
    classDef log fill:#fff2dc,stroke:#b98525,color:#513708,stroke-width:2px;
    classDef trainPath fill:#edf0f5,stroke:#76889e,color:#25354b,stroke-width:2px;
    class change input;
    class engine,stored,official,dispatch officialPath;
    class request,validate,features,seed1,seed2,seed3,raw shadowPath;
    class success,failure log;
    class labeled,trainingFeatures,train,artifacts trainPath;
```

Each seed model has 1,023 trainable parameters. The frozen V9 models were trained
for BACKWARD checks; their output for other modes has not been validated.
External generalization remains unproven because only two independent public
transitions were scoreable in the completed evaluation.
