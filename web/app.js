const gameCanvas = document.getElementById("gameCanvas");
const gctx = gameCanvas.getContext("2d");
const overlay = document.getElementById("overlay");
const overlayTitle = document.getElementById("overlayTitle");
const overlayText = document.getElementById("overlayText");
const connBadge = document.getElementById("connBadge");

const btnStart = document.getElementById("btnStart");
const btnPause = document.getElementById("btnPause");
const btnAutopilot = document.getElementById("btnAutopilot");
const btnPath = document.getElementById("btnPath");
const btnMode = document.getElementById("btnMode");
const btnCalibrate = document.getElementById("btnCalibrate");
const selDiff = document.getElementById("selDiff");
const btnOverlayStart = document.getElementById("btnOverlayStart");
const btnOverlayAI = document.getElementById("btnOverlayAI");
const btnWebcam = document.getElementById("btnWebcam");

const camVideo = document.getElementById("camVideo");
const camOverlay = document.getElementById("camOverlay");
const cctx = camOverlay.getContext("2d");
const camStatus = document.getElementById("camStatus");

const stScore = document.getElementById("stScore");
const stCombo = document.getElementById("stCombo");
const stTps = document.getElementById("stTps");
const stPose = document.getElementById("stPose");
const stAcc = document.getElementById("stAcc");
const stRej = document.getElementById("stRej");
const stVec = document.getElementById("stVec");
const bonusBar = document.getElementById("bonusBar");
const benchList = document.getElementById("benchList");

let ws = null;
let state = null;
let camStream = null;
let handLandmarker = null;
let camRunning = false;
let lastVideoTime = -1;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function sendMsg(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/game`);
  ws.onopen = () => {
    connBadge.textContent = "Backend Connected";
    connBadge.className = "pill pill-live";
  };
  ws.onclose = () => {
    connBadge.textContent = "Reconnecting...";
    connBadge.className = "pill pill-muted";
    setTimeout(connectWs, 1200);
  };
  ws.onmessage = (ev) => {
    state = JSON.parse(ev.data);
    updateHud();
  };
}

function updateHud() {
  if (!state) return;
  stScore.textContent = String(state.score);
  stCombo.textContent = `${state.combo}x`;
  stTps.textContent = `${state.tps.toFixed(1)} TPS`;
  stPose.textContent = state.gesture?.pose_label ?? "NONE";
  stAcc.textContent = String(state.gesture?.turns_accepted ?? 0);
  stRej.textContent = String(state.gesture?.noise_rejected_total ?? 0);
  const vec = state.gesture?.vector ?? [0, 0];
  stVec.textContent = `vec (${vec[0].toFixed(2)}, ${vec[1].toFixed(2)})`;
  bonusBar.style.width = `${Math.round((state.bonus_ratio ?? 0) * 100)}%`;

  btnAutopilot.classList.toggle("btn-active", Boolean(state.autopilot));
  btnAutopilot.textContent = state.autopilot ? "Safe A*: ON (P)" : "Safe A* Autopilot (P)";
  btnPath.classList.toggle("btn-active", Boolean(state.show_path));
  btnMode.textContent = `Mode: ${state.mode} (G)`;
  selDiff.value = state.difficulty;
  if (state.calibrating) {
    camStatus.textContent = `Calibrating neutral pose... ${Math.round((state.calibration_progress ?? 0) * 100)}%`;
  } else if (camRunning) {
    camStatus.textContent = "Tracking locally (landmarks only)";
  }

  if (!state.started) {
    overlay.classList.remove("hidden");
    overlayTitle.textContent = "Gesture-Controlled Snake";
    overlayText.textContent = "Enable Webcam for local hand steering, use WASD / Arrows, or watch Safe A* Autopilot.";
  } else if (!state.alive) {
    overlay.classList.remove("hidden");
    overlayTitle.textContent = state.victory ? "Victory!" : `Game Over (${state.death_reason})`;
    overlayText.textContent = `Final score ${state.score} · Max combo ${state.max_combo}x · ${state.ticks} ticks`;
  } else if (state.paused) {
    overlay.classList.remove("hidden");
    overlayTitle.textContent = "Paused";
    overlayText.textContent = "Press Space or show an Open Palm to resume.";
  } else {
    overlay.classList.add("hidden");
  }
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}

function renderGame() {
  const w = gameCanvas.width;
  const h = gameCanvas.height;
  gctx.fillStyle = "#05110d";
  gctx.fillRect(0, 0, w, h);

  if (state) {
    const gw = state.grid_width;
    const gh = state.grid_height;
    const cw = w / gw;
    const ch = h / gh;

    // Fine baize grid lines
    gctx.strokeStyle = state.wrap_walls ? "rgba(212, 180, 117, 0.16)" : "rgba(44, 72, 61, 0.42)";
    gctx.lineWidth = 1;
    for (let x = 0; x <= gw; x++) {
      gctx.beginPath();
      gctx.moveTo(x * cw, 0);
      gctx.lineTo(x * cw, h);
      gctx.stroke();
    }
    for (let y = 0; y <= gh; y++) {
      gctx.beginPath();
      gctx.moveTo(0, y * ch);
      gctx.lineTo(w, y * ch);
      gctx.stroke();
    }

    // Carved slate-emerald obstacles
    gctx.fillStyle = "#1c332b";
    gctx.strokeStyle = "rgba(212, 180, 117, 0.24)";
    gctx.lineWidth = 1;
    for (const [ox, oy] of state.obstacles) {
      drawRoundedRect(gctx, ox * cw + 3, oy * ch + 3, cw - 6, ch - 6, 5);
      gctx.strokeRect(ox * cw + 3.5, oy * ch + 3.5, cw - 7, ch - 7);
    }

    // Safe A* planned path overlay
    if (state.show_path && Array.isArray(state.planned_path) && state.planned_path.length > 0 && state.snake.length > 0) {
      gctx.save();
      gctx.strokeStyle = "rgba(212, 180, 117, 0.45)";
      gctx.lineWidth = 2;
      gctx.setLineDash([5, 5]);
      gctx.beginPath();
      gctx.moveTo(state.snake[0][0] * cw + cw / 2, state.snake[0][1] * ch + ch / 2);
      for (const [px, py] of state.planned_path) {
        gctx.lineTo(px * cw + cw / 2, py * ch + ch / 2);
      }
      gctx.stroke();
      gctx.restore();
    }

    // Ruby food jewel
    if (state.food) {
      const [fx, fy] = state.food;
      gctx.save();
      gctx.shadowColor = "rgba(200, 75, 91, 0.55)";
      gctx.shadowBlur = 12;
      gctx.fillStyle = "#c84b5b";
      gctx.beginPath();
      gctx.arc(fx * cw + cw / 2, fy * ch + ch / 2, Math.min(cw, ch) * 0.34, 0, Math.PI * 2);
      gctx.fill();
      gctx.fillStyle = "#f2b8c0";
      gctx.beginPath();
      gctx.arc(fx * cw + cw * 0.42, fy * ch + ch * 0.4, Math.min(cw, ch) * 0.1, 0, Math.PI * 2);
      gctx.fill();
      gctx.restore();
    }

    // Sovereign gold bonus jewel
    if (state.bonus_food) {
      const [bx, by] = state.bonus_food;
      gctx.save();
      gctx.shadowColor = "rgba(232, 197, 108, 0.65)";
      gctx.shadowBlur = 16;
      gctx.fillStyle = "#e8c56c";
      gctx.beginPath();
      gctx.arc(bx * cw + cw / 2, by * ch + ch / 2, Math.min(cw, ch) * 0.37, 0, Math.PI * 2);
      gctx.fill();
      gctx.restore();
    }

    // Imperial jade serpent with champagne head
    const len = state.snake.length;
    for (let i = len - 1; i >= 0; i--) {
      const [sx, sy] = state.snake[i];
      const t = len > 1 ? 1 - i / (len - 1) : 1;
      if (i === 0) {
        gctx.save();
        gctx.shadowColor = "rgba(212, 180, 117, 0.45)";
        gctx.shadowBlur = 12;
        gctx.fillStyle = "#d4b475";
        drawRoundedRect(gctx, sx * cw + 2, sy * ch + 2, cw - 4, ch - 4, 6);
        gctx.restore();
      } else {
        const r = Math.round(28 + t * 44);
        const g = Math.round(92 + t * 76);
        const b = Math.round(69 + t * 56);
        gctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        drawRoundedRect(gctx, sx * cw + 3, sy * ch + 3, cw - 6, ch - 6, 5);
      }
    }

    // Wrap border hairline in Endless mode
    if (state.wrap_walls) {
      gctx.strokeStyle = "rgba(212, 180, 117, 0.58)";
      gctx.lineWidth = 3;
      gctx.strokeRect(1.5, 1.5, w - 3, h - 3);
    }
  }

  requestAnimationFrame(renderGame);
}

async function loadBenchmarks() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    const items = [];
    if (data.evaluation?.classification) {
      const c = data.evaluation.classification;
      items.push([
        "Gesture Acc / F1",
        `${(c.accuracy * 100).toFixed(2)}% / ${c.macro_f1.toFixed(3)}`,
      ]);
    }
    if (Array.isArray(data.evaluation?.filter_ablation)) {
      const raw = data.evaluation.filter_ablation.find((r) => r.filter === "Raw");
      const oe = data.evaluation.filter_ablation.find((r) => String(r.filter).startsWith("One-Euro"));
      if (raw?.jitter_mae && oe?.jitter_mae) {
        const pct = ((1 - oe.jitter_mae / raw.jitter_mae) * 100).toFixed(1);
        items.push(["One-Euro Jitter Cut", `−${pct}% MAE`]);
      }
    }
    if (data.autopilot?.agents?.["Safe A*"]) {
      const safe = data.autopilot.agents["Safe A*"];
      const greedy = data.autopilot.agents["Greedy A*"];
      const label = greedy ? `${safe.avg_score.toFixed(1)} (vs ${greedy.avg_score.toFixed(1)})` : `${safe.avg_score.toFixed(1)}`;
      items.push(["Safe A* Avg Score", label]);
    }
    if (data.benchmark?.gesture_classifier?.classifier_p50_us) {
      items.push(["Classifier p50", `${data.benchmark.gesture_classifier.classifier_p50_us.toFixed(1)} µs`]);
    }
    if (items.length) {
      benchList.innerHTML = items.map(([k, v]) => `<li><span>${k}</span><strong>${v}</strong></li>`).join("");
    }
  } catch {
    // Keep defaults
  }
}

async function toggleWebcam() {
  if (camRunning) {
    camRunning = false;
    camStream?.getTracks().forEach((t) => t.stop());
    camStream = null;
    cctx.clearRect(0, 0, camOverlay.width, camOverlay.height);
    camStatus.textContent = "Camera off · 100% local in browser";
    btnWebcam.textContent = "Enable Webcam";
    return;
  }

  btnWebcam.disabled = true;
  camStatus.textContent = "Loading local MediaPipe WASM...";
  try {
    if (!handLandmarker) {
      const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18");
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
      );
      handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 1,
      });
    }
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240, facingMode: "user" } });
    camVideo.srcObject = camStream;
    await camVideo.play();
    camRunning = true;
    btnWebcam.textContent = "Stop Webcam";
    camStatus.textContent = "Tracking locally (landmarks only)";
    requestAnimationFrame(processCamFrame);
  } catch (err) {
    camStatus.textContent = `Camera unavailable (${err?.message ?? "denied"})`;
  } finally {
    btnWebcam.disabled = false;
  }
}

function processCamFrame() {
  if (!camRunning || !handLandmarker) return;
  if (camVideo.readyState >= 2 && camVideo.currentTime !== lastVideoTime) {
    lastVideoTime = camVideo.currentTime;
    const nowMs = performance.now();
    const res = handLandmarker.detectForVideo(camVideo, nowMs);

    cctx.save();
    cctx.scale(-1, 1);
    cctx.drawImage(camVideo, -camOverlay.width, 0, camOverlay.width, camOverlay.height);
    cctx.restore();

    if (res.landmarks && res.landmarks.length > 0) {
      // Mirror x so steering matches the user's mirrored preview naturally.
      const mirrored = res.landmarks[0].map((lm) => [1 - lm.x, lm.y, lm.z]);
      sendMsg({ type: "landmarks", points: mirrored, ts: nowMs / 1000 });

      cctx.strokeStyle = "#d4b475";
      cctx.lineWidth = 2;
      for (const [a, b] of HAND_CONNECTIONS) {
        cctx.beginPath();
        cctx.moveTo(mirrored[a][0] * camOverlay.width, mirrored[a][1] * camOverlay.height);
        cctx.lineTo(mirrored[b][0] * camOverlay.width, mirrored[b][1] * camOverlay.height);
        cctx.stroke();
      }
      cctx.fillStyle = "#5ec299";
      for (const lm of mirrored) {
        cctx.beginPath();
        cctx.arc(lm[0] * camOverlay.width, lm[1] * camOverlay.height, 2.5, 0, Math.PI * 2);
        cctx.fill();
      }
    } else {
      sendMsg({ type: "landmarks", points: [], ts: nowMs / 1000 });
    }
  }
  requestAnimationFrame(processCamFrame);
}

btnStart.onclick = () => sendMsg({ type: "action", name: "restart" });
btnOverlayStart.onclick = () => sendMsg({ type: "action", name: "start" });
btnOverlayAI.onclick = () => sendMsg({ type: "action", name: "toggle_autopilot" });
btnPause.onclick = () => sendMsg({ type: "action", name: "pause" });
btnAutopilot.onclick = () => sendMsg({ type: "action", name: "toggle_autopilot" });
btnPath.onclick = () => sendMsg({ type: "action", name: "toggle_path" });
btnCalibrate.onclick = () => sendMsg({ type: "action", name: "calibrate" });
btnMode.onclick = () => sendMsg({ type: "action", name: "toggle_mode" });
selDiff.onchange = () => sendMsg({ type: "action", name: "set_difficulty", value: selDiff.value });
btnWebcam.onclick = () => void toggleWebcam();

window.addEventListener("keydown", (e) => {
  const key = e.key.toLowerCase();
  if (["arrowup", "w"].includes(key)) { e.preventDefault(); sendMsg({ type: "key", direction: "UP" }); }
  if (["arrowdown", "s"].includes(key)) { e.preventDefault(); sendMsg({ type: "key", direction: "DOWN" }); }
  if (["arrowleft", "a"].includes(key)) { e.preventDefault(); sendMsg({ type: "key", direction: "LEFT" }); }
  if (["arrowright", "d"].includes(key)) { e.preventDefault(); sendMsg({ type: "key", direction: "RIGHT" }); }
  if (key === " ") { e.preventDefault(); sendMsg({ type: "action", name: "pause" }); }
  if (key === "enter") sendMsg({ type: "action", name: "start" });
  if (key === "p") sendMsg({ type: "action", name: "toggle_autopilot" });
  if (key === "g") sendMsg({ type: "action", name: "toggle_mode" });
  if (key === "k") sendMsg({ type: "action", name: "calibrate" });
});

connectWs();
void loadBenchmarks();
requestAnimationFrame(renderGame);
