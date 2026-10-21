CREATE TABLE correction_requests (
    request_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    source TEXT NOT NULL CHECK (source IN ('web', 'mobile', 'api')),
    input_text TEXT NOT NULL,
    corrected_text TEXT NOT NULL,
    was_corrected BOOLEAN NOT NULL,
    inference_ms DOUBLE PRECISION NOT NULL CHECK (inference_ms >= 0),
    CHECK (was_corrected = (input_text <> corrected_text))
);

CREATE INDEX correction_requests_created_at_idx ON correction_requests (created_at);

CREATE TABLE correction_rejections (
    request_id UUID PRIMARY KEY REFERENCES correction_requests (request_id),
    rejected_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE daily_feature_stats (
    day DATE NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('web', 'mobile', 'api')),
    metric_name TEXT NOT NULL,
    current_value DOUBLE PRECISION,
    reference_value DOUBLE PRECISION,
    drift_value DOUBLE PRECISION,
    sample_size INTEGER NOT NULL CHECK (sample_size >= 0),
    status TEXT NOT NULL CHECK (status IN ('ok', 'insufficient_data')),
    calculated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (day, source, metric_name)
);
