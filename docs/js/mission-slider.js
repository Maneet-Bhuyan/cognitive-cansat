/**
 * Cognitive CanSat - Interactive Mission Timeline Scrubber
 * Simulates the 6 flight phases with synchronized telemetry, camera views,
 * and onboard event logs.
 * Zero emojis.
 */

(function () {
  'use strict';

  const PHASES = [
    {
      id: 'boost',
      name: 'Pre-Launch & Ascent',
      time: 0,
      alt: 0,
      vspd: 32.5,
      accel: 4.8,
      packetType: 'CALIBRATION & ASCENT TELEMETRY (CSV @ 9600)',
      cameraState: 'LAUNCH_PAD',
      cameraDesc: 'Camera initialized on pad. Sensors calibrated and armed for sounding ascent.',
      eventLog: 'T+ 00:00.0 - Ground pad baseline established (1013.25 hPa). Flight ascent initiated.'
    },
    {
      id: 'apogee',
      name: 'Apex & Apogee Burst',
      time: 45,
      alt: 1200,
      vspd: 0.2,
      accel: 0.12,
      packetType: 'APOGEE_EVENT_TELEMETRY (CSV @ 9600)',
      cameraState: 'APOGEE_CLOUDS',
      cameraDesc: 'Upper atmospheric high-altitude horizon. Horizon detection confirms nadir orientation.',
      eventLog: 'T+ 00:45.0 - Vertical velocity zero-crossing. Peak apogee registered at 1200.4m AGL.'
    },
    {
      id: 'separation',
      name: 'Apogee Separation & Chute Deploy',
      time: 50,
      alt: 1150,
      vspd: -4.2,
      accel: 3.6,
      packetType: 'EJECTION_SHOCK_TELEMETRY (CSV @ 9600)',
      cameraState: 'TUMBLE_HORIZON',
      cameraDesc: 'Rapid angular rotation during separation. IMU complementary filter damping attitude tumble.',
      eventLog: 'T+ 00:50.0 - Ejection shock transient (3.6G). Recovery parachute deployed.'
    },
    {
      id: 'descent',
      name: 'Steady Terminal Descent',
      time: 70,
      alt: 950,
      vspd: -5.2,
      accel: 1.02,
      packetType: 'NOMINAL_ATMOSPHERIC_SOUNDING (CSV @ 9600)',
      cameraState: 'DISTANT_TERRAIN',
      cameraDesc: 'Descent stabilizes at 5.2 m/s. High-altitude landscape visible below.',
      eventLog: 'T+ 01:10.0 - Terminal velocity reached. Atmospheric sounding engine logging temperature lapse rate.'
    },
    {
      id: 'tinyml_window',
      name: 'TinyML Vision & Evasion Window',
      time: 120,
      alt: 320,
      vspd: -5.0,
      accel: 1.01,
      packetType: 'DUAL-LINK: LoRa Telemetry + ESP-NOW 3x3 Hazard Vector',
      cameraState: 'TINYML_ACTIVE_GRID',
      cameraDesc: 'OV3660 captures QVGA (320x240) frames at 10 FPS; each sector tile is cropped and resized to 64x64 for TinyLandingNet. Classifies 3x3 sectors: Center=HAZARD, downlinks EVADE 090 advisory vector.',
      eventLog: 'T+ 02:00.0 - Altitude < 500m. Edge TinyML active. Obstacle detected in center nadir sector. Evasion vector calculated.'
    },
    {
      id: 'touchdown',
      name: 'Touchdown & Recovery Beacon',
      time: 180,
      alt: 0,
      vspd: 0.0,
      accel: 1.0,
      packetType: 'RECOVERY_BEACON (GPS Lat/Lon @ 9600)',
      cameraState: 'GROUND_TOUCHDOWN',
      cameraDesc: 'CanSat rests safely in open grass field. Camera confirms zero motion.',
      eventLog: 'T+ 03:00.0 - Touchdown confirmed. GPS coordinates locked: 22.5727 N, 88.3655 E. Acoustic beacon active.'
    }
  ];

  let slider, altDisplay, vspdDisplay, timeDisplay, phaseBadge, packetBadge, eventLogDisplay, cameraCanvas;
  let ctx;

  function initMissionSlider() {
    slider = document.getElementById('mission-scrubber');
    altDisplay = document.getElementById('scrubber-alt');
    vspdDisplay = document.getElementById('scrubber-vspd');
    timeDisplay = document.getElementById('scrubber-time');
    phaseBadge = document.getElementById('scrubber-phase-badge');
    packetBadge = document.getElementById('scrubber-packet-badge');
    eventLogDisplay = document.getElementById('scrubber-event-log');
    cameraCanvas = document.getElementById('scrubber-camera-canvas');

    if (!slider || !cameraCanvas) return;

    ctx = cameraCanvas.getContext('2d');

    slider.addEventListener('input', () => {
      updateTimeline(parseInt(slider.value, 10));
    });

    // Preset buttons
    document.querySelectorAll('[data-scrubber-phase]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetIndex = parseInt(btn.getAttribute('data-scrubber-phase'), 10);
        slider.value = targetIndex;
        updateTimeline(targetIndex);
      });
    });

    // Initial draw
    updateTimeline(0);
  }

  function updateTimeline(phaseIndex) {
    const phase = PHASES[phaseIndex] || PHASES[0];

    // Update text readouts
    if (altDisplay) altDisplay.textContent = phase.alt + ' m';
    if (vspdDisplay) vspdDisplay.textContent = (phase.vspd > 0 ? '+' : '') + phase.vspd.toFixed(1) + ' m/s';
    if (timeDisplay) {
      const mins = Math.floor(phase.time / 60);
      const secs = phase.time % 60;
      timeDisplay.textContent = 'T+ ' + String(mins).padStart(2, '0') + ':' + String(secs).padStart(2, '0');
    }
    if (phaseBadge) phaseBadge.textContent = phase.name;
    if (packetBadge) packetBadge.textContent = phase.packetType;
    if (eventLogDisplay) eventLogDisplay.textContent = phase.eventLog;

    // Update phase button states
    document.querySelectorAll('[data-scrubber-phase]').forEach((btn, idx) => {
      btn.classList.toggle('active', idx === phaseIndex);
    });

    // Render Simulated Camera View
    renderSimulatedCamera(phase);
  }

  const IS_STATIC_DEMO = Boolean(window.__CANSAT_STATIC_DEMO__);
  const SAMPLE_DIR = IS_STATIC_DEMO ? 'assets/samples/' : '/js/samples/';

  // Preload real aerial sample frames for static/animated phases
  const phaseImages = {};
  ['grass_1.jpg', 'grass_2.jpg', 'water_1.jpg', 'boulders_2.jpg', 'urban_1.jpg'].forEach((fname) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (currentPhase) renderSimulatedCamera(currentPhase);
    };
    img.src = SAMPLE_DIR + fname;
    phaseImages[fname] = img;
  });

  // Preload real looping aerial videos for Descent (Phase 4) and TinyML (Phase 5)
  const phaseVideos = {};
  let currentPhase = null;
  let nadirRafId = null;

  function makeLoopVideo(src) {
    const v = document.createElement('video');
    v.src = src;
    v.muted = true;
    v.loop = true;
    v.playsInline = true;
    v.setAttribute('playsinline', '');
    v.setAttribute('muted', '');
    v.addEventListener('loadeddata', () => {
      v.play().catch(() => {});
      if (currentPhase) renderSimulatedCamera(currentPhase);
    });
    v.load();
    return v;
  }

  function initNadirVideos() {
    if (phaseVideos.descent) return;
    const descentSrc = IS_STATIC_DEMO
      ? 'assets/videos/aerial_rocky_coastline_waves.mp4'
      : '/tinyml_test_videos/03_water_hazards_and_canopy/aerial_rocky_coastline_waves.mp4';
    const tinymlSrc = IS_STATIC_DEMO
      ? 'assets/videos/aerial_village_roads_and_rooftops.mp4'
      : '/tinyml_test_videos/03_water_hazards_and_canopy/aerial_rocky_coastline_waves.mp4';
    phaseVideos.descent = makeLoopVideo(descentSrc);
    phaseVideos.tinyml = makeLoopVideo(tinymlSrc);
  }

  function drawCover(source, w, h, zoom, rotRad) {
    const sw = source.videoWidth || source.naturalWidth || w;
    const sh = source.videoHeight || source.naturalHeight || h;
    const scale = Math.max(w / sw, h / sh) * (zoom || 1);
    const dw = sw * scale;
    const dh = sh * scale;
    ctx.save();
    ctx.translate(w / 2, h / 2);
    if (rotRad) ctx.rotate(rotRad);
    ctx.drawImage(source, -dw / 2, -dh / 2, dw, dh);
    ctx.restore();
  }

  function drawBottomHudBar(w, h, text, color) {
    ctx.fillStyle = 'rgba(7, 10, 19, 0.78)';
    ctx.fillRect(0, h - 24, w, 24);
    ctx.fillStyle = color || '#e2e8f0';
    ctx.font = 'bold 10px "JetBrains Mono", monospace';
    ctx.fillText(text, 10, h - 8);
  }

  function startNadirAnimLoop() {
    if (nadirRafId) return;
    function tick() {
      const st = currentPhase && currentPhase.cameraState;
      if (st === 'TUMBLE_HORIZON' || st === 'DISTANT_TERRAIN' || st === 'TINYML_ACTIVE_GRID' || st === 'GROUND_TOUCHDOWN') {
        renderSimulatedCamera(currentPhase);
        nadirRafId = requestAnimationFrame(tick);
      } else {
        nadirRafId = null;
      }
    }
    nadirRafId = requestAnimationFrame(tick);
  }

  function renderSimulatedCamera(phase) {
    if (!ctx) return;
    currentPhase = phase;
    initNadirVideos();

    const w = cameraCanvas.width;
    const h = cameraCanvas.height;
    const nowSec = performance.now() / 1000;

    ctx.clearRect(0, 0, w, h);

    if (phase.cameraState === 'LAUNCH_PAD') {
      // 01 Pad/Ascent: real low-altitude ground frame + standby crosshair HUD
      const img = phaseImages['grass_1.jpg'];
      if (img && img.complete && img.naturalWidth) {
        drawCover(img, w, h, 1.05, 0);
        ctx.fillStyle = 'rgba(2, 6, 23, 0.52)';
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = '#090d16';
        ctx.fillRect(0, 0, w, h);
      }

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.lineWidth = 1;
      for (let x = 40; x < w; x += 40) {
        ctx.beginPath(); ctx.moveTo(x, 22); ctx.lineTo(x, h - 24); ctx.stroke();
      }
      for (let y = 42; y < h - 24; y += 40) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(w / 2, h / 2, 38, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(w / 2 - 54, h / 2); ctx.lineTo(w / 2 + 54, h / 2);
      ctx.moveTo(w / 2, h / 2 - 54); ctx.lineTo(w / 2, h / 2 + 54);
      ctx.stroke();

      drawBottomHudBar(w, h, 'PAD STANDBY // OV3660 READY | BARO TARE: 0.0m | IMU LOCK: OK', '#38bdf8');
    } else if (phase.cameraState === 'APOGEE_CLOUDS') {
      // 02 Apogee: wide high-altitude aerial frame with subtle atmospheric haze
      const img = phaseImages['water_1.jpg'];
      if (img && img.complete && img.naturalWidth) {
        drawCover(img, w, h, 1.0, 0);
        const haze = ctx.createLinearGradient(0, 0, 0, h);
        haze.addColorStop(0, 'rgba(14, 165, 233, 0.36)');
        haze.addColorStop(0.6, 'rgba(186, 230, 253, 0.22)');
        haze.addColorStop(1, 'rgba(15, 23, 42, 0.35)');
        ctx.fillStyle = haze;
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = '#0c4a6e';
        ctx.fillRect(0, 0, w, h);
      }

      // Horizon pitch ladder
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(w * 0.22, h * 0.5); ctx.lineTo(w * 0.42, h * 0.5);
      ctx.moveTo(w * 0.58, h * 0.5); ctx.lineTo(w * 0.78, h * 0.5);
      ctx.moveTo(w * 0.34, h * 0.38); ctx.lineTo(w * 0.66, h * 0.38);
      ctx.moveTo(w * 0.34, h * 0.62); ctx.lineTo(w * 0.66, h * 0.62);
      ctx.stroke();

      drawBottomHudBar(w, h, 'APOGEE HORIZON // 800m AGL | WIDE NADIR LOCK', '#bae6fd');
    } else if (phase.cameraState === 'TUMBLE_HORIZON') {
      // 03 Separation: live rotating real aerial frame simulating aerodynamic tumble
      const img = phaseImages['boulders_2.jpg'];
      const angle = Math.sin(nowSec * 2.2) * 0.42 + 0.28;
      if (img && img.complete && img.naturalWidth) {
        drawCover(img, w, h, 1.48, angle);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.22)';
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = '#1e293b';
        ctx.fillRect(0, 0, w, h);
      }
      ctx.save();
      ctx.translate(w / 2, h / 2);
      ctx.rotate(angle);
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(-w * 0.45, 0); ctx.lineTo(w * 0.45, 0); ctx.stroke();
      ctx.restore();

      drawBottomHudBar(w, h, 'SEPARATION TUMBLE // GYRO > 180 deg/s | ROLL ATTITUDE UNSTABLE', '#fbbf24');
      startNadirAnimLoop();
    } else if (phase.cameraState === 'DISTANT_TERRAIN') {
      const vid = phaseVideos.descent;
      if (vid && vid.readyState >= 2) {
        ctx.drawImage(vid, 0, 0, w, h);
        ctx.fillStyle = 'rgba(2, 6, 23, 0.22)';
        ctx.fillRect(0, 0, w, h);
        startNadirAnimLoop();
      } else {
        ctx.fillStyle = '#14331d';
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = '#1f5130';
        ctx.fillRect(w * 0.15, h * 0.2, w * 0.65, h * 0.55);
        ctx.fillStyle = '#475569';
        ctx.fillRect(w * 0.52, h * 0.1, 16, h * 0.85);
      }
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(w * 0.35, h * 0.3, w * 0.3, h * 0.4);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = 'bold 10px "JetBrains Mono", monospace';
      ctx.fillText('NADIR LOCK // CHUTE STABILIZED', 14, h - 14);
    } else if (phase.cameraState === 'TINYML_ACTIVE_GRID') {
      // 05 TinyML: live looping urban aerial video + 3x3 spatial hazard grid overlay
      const vid = phaseVideos.tinyml;
      const fallback = phaseImages['urban_1.jpg'];
      if (vid && vid.readyState >= 2) {
        drawCover(vid, w, h, 1.0, 0);
      } else if (fallback && fallback.complete && fallback.naturalWidth) {
        drawCover(fallback, w, h, 1.0, 0);
      }

      const cellW = w / 3;
      const cellH = h / 3;
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.65)';
      ctx.lineWidth = 1;
      for (let i = 1; i < 3; i++) {
        ctx.beginPath(); ctx.moveTo(i * cellW, 22); ctx.lineTo(i * cellW, h - 24); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(0, i * cellH); ctx.lineTo(w, i * cellH); ctx.stroke();
      }

      ctx.fillStyle = 'rgba(239, 68, 68, 0.44)';
      ctx.fillRect(cellW, cellH, cellW, cellH);
      ctx.fillStyle = '#fecaca';
      ctx.font = 'bold 10px "JetBrains Mono", monospace';
      ctx.fillText('HAZARD', cellW + 15, cellH + 34);

      ctx.fillStyle = 'rgba(16, 185, 129, 0.38)';
      ctx.fillRect(cellW * 2, cellH, cellW, cellH);
      ctx.fillStyle = '#a7f3d0';
      ctx.fillText('SAFE LZ', cellW * 2 + 15, cellH + 34);

      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(w / 2, h / 2);
      ctx.lineTo(w * 0.8, h / 2);
      ctx.lineTo(w * 0.75, h / 2 - 8);
      ctx.moveTo(w * 0.8, h / 2);
      ctx.lineTo(w * 0.75, h / 2 + 8);
      ctx.stroke();

      ctx.fillStyle = '#00e5ff';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText('EVADE 090 deg', w * 0.54, h * 0.42);

      drawBottomHudBar(w, h, 'TINYLANDINGNET INT8 ACTIVE // 3x3 HAZARD GRID | EVADE 090 DEG', '#00e5ff');
      startNadirAnimLoop();
    } else if (phase.cameraState === 'GROUND_TOUCHDOWN') {
      // 06 Touchdown: zoomed-in real grassland frame + pulsing beacon ring
      const img = phaseImages['grass_2.jpg'];
      if (img && img.complete && img.naturalWidth) {
        drawCover(img, w, h, 1.65, 0);
        ctx.fillStyle = 'rgba(6, 78, 59, 0.22)';
        ctx.fillRect(0, 0, w, h);
      } else {
        ctx.fillStyle = '#14532d';
        ctx.fillRect(0, 0, w, h);
      }
      const pulse = 22 + Math.sin(nowSec * 4) * 8;
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(w / 2, h / 2, pulse, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#10b981';
      ctx.beginPath(); ctx.arc(w / 2, h / 2, 4, 0, Math.PI * 2); ctx.fill();

      drawBottomHudBar(w, h, 'TOUCHDOWN CONFIRMED // SAFE LZ // BEACON TX', '#86efac');
      startNadirAnimLoop();
    }

    // Top HUD bar on camera
    ctx.fillStyle = 'rgba(7, 10, 19, 0.75)';
    ctx.fillRect(0, 0, w, 22);
    ctx.fillStyle = '#38bdf8';
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.fillText('ALT: ' + phase.alt + 'm | VSPD: ' + phase.vspd + 'm/s | CAM: ' + phase.cameraState, 8, 15);
  }

  window.addEventListener('DOMContentLoaded', initMissionSlider);
})();
