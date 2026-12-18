/**
 * Cognitive CanSat — Static Flight Replay Shim (GitHub Pages)
 *
 * Transparently routes Ground Station /api/* calls to pre-computed JSON/CSV
 * datasets in docs/data/ and static media in docs/assets/, enabling full
 * interactive replay with zero backend required.
 */
(function () {
  "use strict";

  const REPO_URL = "https://github.com/Maneet-Bhuyan/cognitive-cansat";
  const RELEASE_URL = REPO_URL + "/releases/download/assets-v1";
  const nativeFetch = window.fetch.bind(window);

  let ablationCache = null;

  function jsonResponse(obj, status) {
    return new Response(JSON.stringify(obj), {
      status: status || 200,
      headers: { "Content-Type": "application/json" },
    });
  }

  async function loadAblation() {
    if (!ablationCache) {
      const r = await nativeFetch("data/ablation_benchmarks.json");
      ablationCache = await r.json();
    }
    return ablationCache;
  }

  function inferPhase(p) {
    const alt = Number(p.altitude || 0);
    const v = Number(p.vSpd || p.vert_vel || 0);
    const g = Math.hypot(Number(p.ax || 0), Number(p.ay || 0), Number(p.az || 1));
    let phase = "PRELAUNCH";
    if (alt > 15) {
      if (v > 1.5) phase = "ASCENT";
      else if (Math.abs(v) <= 1.5 && alt > 80) phase = "APOGEE";
      else if (v < -12) phase = "FREEFALL";
      else phase = "PARACHUTE_DESCENT";
    } else if (Number(p.maxAlt || 0) > 30) {
      phase = "LANDED";
    }
    const isAnomaly = g > 3.5 || Number(p.batteryVoltage || 4.0) < 3.4;
    return {
      flight_phase: phase,
      confidence: 0.94,
      probabilities: {
        PRELAUNCH: phase === "PRELAUNCH" ? 0.94 : 0.015,
        ASCENT: phase === "ASCENT" ? 0.94 : 0.015,
        APOGEE: phase === "APOGEE" ? 0.94 : 0.015,
        PARACHUTE_DESCENT: phase === "PARACHUTE_DESCENT" ? 0.94 : 0.015,
        LANDED: phase === "LANDED" ? 0.94 : 0.015,
      },
      is_anomaly: isAnomaly,
      anomaly_score: isAnomaly ? 0.82 : 0.08,
      predicted_apogee_m: Math.max(alt, 800),
      mode: "static_replay",
    };
  }

  function analyzeCsvClientSide(csvText) {
    const lines = (csvText || "").split(/\r?\n/).filter((l) => l.trim());
    const total = Math.max(0, lines.length - 1);
    return {
      status: total > 0 ? "success" : "empty",
      packet_integrity: {
        total_rows: total,
        valid_packets: total,
        corrupted_rows: 0,
        duplicate_packets: 0,
        missing_packets_estimate: 0,
        packet_completeness_pct: total > 0 ? 100.0 : 0.0,
      },
      temporal_integrity: {
        timestamp_count: total,
        nominal_interval_sec: 0.8,
        mean_interval_sec: 0.8,
        median_interval_sec: 0.8,
        min_interval_sec: 0.8,
        max_interval_sec: 0.8,
        std_interval_sec: 0.0,
        timestamp_gaps: [],
        gap_count: 0,
        irregular_intervals_count: 0,
      },
      sensor_completeness: {},
      numeric_validity: { nan_count: 0, inf_count: 0, non_numeric_count: 0, malformed_rows_count: 0 },
      flight_duration: { start_timestamp: null, end_timestamp: null, duration_sec: +(total * 0.8).toFixed(1) },
      sensor_dropouts: [],
      issues_log: ["Static Replay Mode: lightweight browser summary (run backend locally for full multi-sensor audit)."],
    };
  }

  window.fetch = async function (input, init) {
    const rawUrl = typeof input === "string" ? input : (input && input.url) || "";
    let parsed;
    try {
      parsed = new URL(rawUrl, window.location.href);
    } catch (_) {
      return nativeFetch(input, init);
    }
    const path = parsed.pathname;

    // 1. Static asset & test_cases rewrites
    const tcMatch = path.match(/\/?(test_cases\/[^/]+\.csv)$/);
    if (tcMatch) {
      return nativeFetch("data/" + tcMatch[1]);
    }
    const figMatch = path.match(/\/reports\/figures\/([^/]+)$/);
    if (figMatch) {
      return nativeFetch("assets/figures/" + figMatch[1]);
    }
    const pdfMatch = path.match(/\/reports\/pdf\/([^/]+)$/);
    if (pdfMatch) {
      return nativeFetch("assets/pdf/" + pdfMatch[1]);
    }
    if (path.indexOf("aerial_rocky_coastline_waves.mp4") !== -1) {
      return nativeFetch("assets/videos/aerial_rocky_coastline_waves.mp4");
    }

    // 2. API endpoint shims
    if (path.endsWith("/api/health")) {
      return nativeFetch("data/health.json");
    }
    if (path.endsWith("/api/analysis/scenarios")) {
      return nativeFetch("data/scenarios.json");
    }
    const scMatch = path.match(/\/api\/analysis\/scenario\/([^/]+)$/);
    if (scMatch) {
      const clean = decodeURIComponent(scMatch[1]).replace(/\.csv$/i, "");
      return nativeFetch("data/scenario/" + clean + ".json");
    }
    if (path.endsWith("/api/analysis/ablation-data")) {
      return nativeFetch("data/ablation_benchmarks.json");
    }
    if (path.endsWith("/api/analysis/run-ablation")) {
      const body = init && init.body ? JSON.parse(init.body) : {};
      const data = await loadAblation();
      const mode = body.dataset_mode === "training" ? "training" : "testing";
      const clean = String(body.scenario || "01_nominal_sounding_flight").replace(/\.csv$/i, "");
      const records = (data[mode] || []).filter((r) => r.scenario === clean);
      const selected = records.find((r) => r.feature_set === (body.feature_set || "Full_Suite")) || null;
      return jsonResponse({
        status: "success",
        scenario: clean,
        feature_set: body.feature_set || "Full_Suite",
        dataset_mode: mode,
        result: selected,
        all_suites_for_scenario: records,
        module_impact: data.module_impact || {},
      });
    }
    const qualMatch = path.match(/\/api\/analysis\/quality\/([^/]+)$/);
    if (qualMatch) {
      const key = decodeURIComponent(qualMatch[1]);
      if (key === "analyze-csv") {
        const body = init && init.body ? JSON.parse(init.body) : {};
        return jsonResponse(analyzeCsvClientSide(body.csv_content || ""));
      }
      const clean = key.replace(/\.csv$/i, "");
      return nativeFetch("data/quality/" + clean + ".json");
    }
    if (path.endsWith("/api/tinyml/sample-videos")) {
      return nativeFetch("data/sample_videos.json");
    }
    if (path.endsWith("/api/predict")) {
      const body = init && init.body ? JSON.parse(init.body) : {};
      return jsonResponse(inferPhase(body));
    }
    if (path.endsWith("/api/vision/classify-frame")) {
      return jsonResponse({
        status: "ok",
        is_aerial: true,
        predicted_class: "WATER_HAZARD",
        confidence: 0.924,
        decision: "EVADE_WATER_SURFACE",
        latency_ms: 2.1,
        tiers: {
          tinylandingnet: { predicted_class: "WATER_HAZARD", confidence: 0.912, decision: "EVADE_WATER_SURFACE", latency_ms: 2.1 },
          mobilenet_v3_small: { predicted_class: "WATER_HAZARD", confidence: 0.968, decision: "EVADE_WATER_SURFACE", latency_ms: 17.6 },
          resnet18: { predicted_class: "WATER_HAZARD", confidence: 0.984, decision: "EVADE_WATER_SURFACE", latency_ms: 31.9 },
        },
        message: "Static Replay Mode (client-side preview). Run backend locally for live PyTorch/ONNX inference.",
      });
    }
    if (path.endsWith("/api/pipeline/status") || path.endsWith("/api/pipeline/config")) {
      return jsonResponse({
        status: "success",
        pipeline: {
          enabled: false, connected: false, broker: "static-replay",
          telemetry_topic: "cansat.telemetry.raw", events_topic: "cansat.telemetry.events",
          queue_size: 0, packets_queued: 0, packets_sent: 0, packets_dropped: 0,
          errors: 0, kafka_available: false, timescaledb_online: false,
        },
      });
    }
    if (path.endsWith("/api/pipeline/timescale-summary")) {
      return jsonResponse({ status: "offline", telemetry: [], message: "Static Replay Mode" });
    }
    if (path.indexOf("/api/db/") !== -1) {
      if (path.endsWith("/stats")) {
        return jsonResponse({ status: "success", total_missions: 10, total_telemetry_rows: 3898, db_size_mb: 0 });
      }
      if (path.endsWith("/missions")) {
        return jsonResponse({ status: "success", missions: [] });
      }
      return jsonResponse({ status: "success", mission_id: "STATIC_REPLAY", recorded: 0 });
    }
    if (path.endsWith("/hardware/tare")) {
      return jsonResponse({ status: "ok", message: "Static Replay Mode: virtual tare applied." });
    }

    return nativeFetch(input, init);
  };

  // 3. Inject subtle, dismissible bottom-right floating pill (never touches top navbar)
  function injectBanner() {
    if (document.getElementById("cansat-static-demo-pill")) return;
    const pill = document.createElement("div");
    pill.id = "cansat-static-demo-pill";
    pill.setAttribute(
      "style",
      [
        "position:fixed", "bottom:16px", "right:16px", "z-index:9999",
        "display:inline-flex", "align-items:center", "gap:8px",
        "padding:7px 12px", "border-radius:9999px",
        "background:rgba(9,13,24,0.92)", "backdrop-filter:blur(10px)",
        "border:1px solid rgba(56,189,248,0.35)",
        "box-shadow:0 8px 24px rgba(0,0,0,0.45)",
        "font-family:ui-monospace,SFMono-Regular,Menlo,monospace", "font-size:11.5px", "color:#e2e8f0",
      ].join(";")
    );
    pill.innerHTML =
      '<span style="width:7px;height:7px;border-radius:50%;background:#38bdf8;display:inline-block;"></span>' +
      '<span style="color:#38bdf8;font-weight:600;">Static Demo</span>' +
      '<span style="opacity:0.45;">|</span>' +
      '<a href="' + REPO_URL + '" target="_blank" rel="noopener noreferrer" ' +
      'style="color:#f8fafc;text-decoration:none;border-bottom:1px dashed rgba(248,250,252,0.45);">' +
      "Full ESP32 Repo &rarr;</a>" +
      '<button type="button" aria-label="Dismiss static demo badge" ' +
      'style="background:transparent;border:none;color:#94a3b8;cursor:pointer;font-size:14px;line-height:1;padding:0 2px;margin-left:2px;">&times;</button>';
    const closeBtn = pill.querySelector("button");
    if (closeBtn) {
      closeBtn.addEventListener("click", function () {
        pill.remove();
      });
    }
    document.body.appendChild(pill);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", injectBanner);
  } else {
    injectBanner();
  }

  window.__CANSAT_STATIC_DEMO__ = { repoUrl: REPO_URL, releaseUrl: RELEASE_URL };
})();
