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

  let nadirVideo = null;
  let nadirVideoReady = false;
  let currentPhase = null;
  let nadirRafId = null;

  function initNadirVideo() {
    if (nadirVideo) return;
    const isStaticDemo = Boolean(window.__CANSAT_STATIC_DEMO__);
    const src = isStaticDemo
      ? 'assets/videos/aerial_rocky_coastline_waves.mp4'
      : '/tinyml_test_videos/03_water_hazards_and_canopy/aerial_rocky_coastline_waves.mp4';
    nadirVideo = document.createElement('video');
    nadirVideo.src = src;
    nadirVideo.muted = true;
    nadirVideo.loop = true;
    nadirVideo.playsInline = true;
    nadirVideo.setAttribute('playsinline', '');
    nadirVideo.setAttribute('muted', '');
    nadirVideo.addEventListener('loadeddata', () => {
      nadirVideoReady = true;
      nadirVideo.play().catch(() => {});
      if (currentPhase) renderSimulatedCamera(currentPhase);
    });
    nadirVideo.load();
  }

  function startVideoRedrawLoop() {
    if (nadirRafId) return;
    function tick() {
      if (currentPhase && (currentPhase.cameraState === 'DISTANT_TERRAIN' || currentPhase.cameraState === 'TINYML_ACTIVE_GRID')) {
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
    initNadirVideo();

    const w = cameraCanvas.width;
    const h = cameraCanvas.height;

    ctx.clearRect(0, 0, w, h);

    if (phase.cameraState === 'LAUNCH_PAD') {
      // High-contrast avionics pre-flight diagnostic reticle
      const grad = ctx.createRadialGradient(w / 2, h / 2, 10, w / 2, h / 2, w * 0.65);
      grad.addColorStop(0, '#0f172a');
      grad.addColorStop(1, '#020617');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
      ctx.lineWidth = 1;
      for (let x = 40; x < w; x += 40) {
        ctx.beginPath(); ctx.moveTo(x, 22); ctx.lineTo(x, h); ctx.stroke();
      }
      for (let y = 42; y < h; y += 40) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
      }
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(w / 2, h / 2 + 8, 42, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(w / 2 - 58, h / 2 + 8); ctx.lineTo(w / 2 + 58, h / 2 + 8);
      ctx.moveTo(w / 2, h / 2 - 48); ctx.lineTo(w / 2, h / 2 + 64);
      ctx.stroke();

      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText('PAD STANDBY // OV3660 READY', 14, h - 32);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.fillText('BARO TARE: 0.0m | IMU LOCK: OK | TINYML: ARMED', 14, h - 14);
    } else if (phase.cameraState === 'APOGEE_CLOUDS') {
      // High altitude sky & clouds
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, '#082f49');
      grad.addColorStop(0.55, '#0284c7');
      grad.addColorStop(1, '#bae6fd');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      ctx.fillStyle = 'rgba(255, 255, 255, 0.72)';
      ctx.beginPath();
      ctx.arc(w * 0.25, h * 0.76, 44, 0, Math.PI * 2);
      ctx.arc(w * 0.48, h * 0.80, 60, 0, Math.PI * 2);
      ctx.arc(w * 0.72, h * 0.74, 48, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = 'rgba(255,255,255,0.6)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(w * 0.2, h * 0.48); ctx.lineTo(w * 0.8, h * 0.48); ctx.stroke();
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 10px "JetBrains Mono", monospace';
      ctx.fillText('APOGEE HORIZON // 800m AGL', 14, h - 14);
    } else if (phase.cameraState === 'TUMBLE_HORIZON') {
      // Tumbled horizon with roll indicator
      ctx.save();
      ctx.translate(w / 2, h / 2);
      ctx.rotate(0.45);
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(-w, 0, w * 2, h);
      ctx.fillStyle = '#0ea5e9';
      ctx.fillRect(-w, -h, w * 2, h);
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(-w, 0); ctx.lineTo(w, 0); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText('SEPARATION TUMBLE // GYRO > 180 deg/s', 14, h - 14);
    } else if (phase.cameraState === 'DISTANT_TERRAIN') {
      if (nadirVideoReady && nadirVideo && nadirVideo.readyState >= 2) {
        ctx.drawImage(nadirVideo, 0, 0, w, h);
        ctx.fillStyle = 'rgba(2, 6, 23, 0.22)';
        ctx.fillRect(0, 0, w, h);
        startVideoRedrawLoop();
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
      if (nadirVideoReady && nadirVideo && nadirVideo.readyState >= 2) {
        ctx.drawImage(nadirVideo, 0, 0, w, h);
        startVideoRedrawLoop();
      } else {
        ctx.fillStyle = '#166534';
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = '#334155';
        ctx.fillRect(w * 0.3, h * 0.25, w * 0.4, h * 0.5);
        ctx.fillStyle = '#475569';
        ctx.fillRect(w * 0.35, h * 0.3, w * 0.3, h * 0.4);
      }

      // Overlay 3x3 Spatial Hazard Grid
      const cellW = w / 3;
      const cellH = h / 3;
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.55)';
      ctx.lineWidth = 1;

      for (let i = 1; i < 3; i++) {
        ctx.beginPath();
        ctx.moveTo(i * cellW, 0);
        ctx.lineTo(i * cellW, h);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(0, i * cellH);
        ctx.lineTo(w, i * cellH);
        ctx.stroke();
      }

      // Highlight Center Sector [1,1] as CRITICAL_HAZARD
      ctx.fillStyle = 'rgba(239, 68, 68, 0.45)';
      ctx.fillRect(cellW, cellH, cellW, cellH);
      ctx.fillStyle = '#fecaca';
      ctx.font = 'bold 10px "JetBrains Mono", monospace';
      ctx.fillText('HAZARD', cellW + 15, cellH + 35);

      // Highlight Right Sector [1,2] as SAFE_LZ
      ctx.fillStyle = 'rgba(16, 185, 129, 0.38)';
      ctx.fillRect(cellW * 2, cellH, cellW, cellH);
      ctx.fillStyle = '#a7f3d0';
      ctx.fillText('SAFE LZ', cellW * 2 + 15, cellH + 35);

      // Evasion Arrow pointing right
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
      ctx.fillText('EVADE 090 deg', w * 0.55, h * 0.4);
    } else if (phase.cameraState === 'GROUND_TOUCHDOWN') {
      ctx.fillStyle = '#14532d';
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = '#166534';
      for (let i = 0; i < 40; i++) {
        const x = (i * 23) % w;
        const y = 24 + ((i * 31) % (h - 30));
        ctx.fillRect(x, y, 8, 14);
      }
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(w / 2, h / 2 + 8, 28, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#86efac';
      ctx.font = 'bold 11px "JetBrains Mono", monospace';
      ctx.fillText('TOUCHDOWN CONFIRMED // SAFE LZ // BEACON TX', 14, h - 14);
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
