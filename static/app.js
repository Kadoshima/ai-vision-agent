(() => {
  "use strict";

  function createSessionId() {
    const values = new Uint32Array(4);
    if (globalThis.crypto?.getRandomValues) {
      globalThis.crypto.getRandomValues(values);
      return `browser-${Array.from(values, (value) => value.toString(16).padStart(8, "0")).join("")}`;
    }
    return `browser-${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
  }

  const elements = {};
  const state = {
    config: null,
    stream: null,
    agentRunning: false,
    inFlight: false,
    timer: null,
    lastFrame: null,
    lastObservedAt: 0,
    sessionId: createSessionId(),
    audioContext: null,
    analyser: null,
    audioSource: null,
    lipSyncFrame: null,
    abortController: null,
  };

  document.addEventListener("DOMContentLoaded", initialize);

  async function initialize() {
    for (const id of [
      "runtime-status", "runtime-status-text", "camera-button", "agent-button", "observe-button",
      "stop-button", "camera", "camera-state", "capture-canvas", "difference-canvas", "activity",
      "agent-state", "model-name", "live2d-state", "trace-id", "latency", "observation-summary",
      "confidence", "event-list", "observation-json", "action-speech", "reason-code", "action-tags",
      "action-json", "warning-card", "warning-list", "character-stage", "avatar-mouth",
      "speech-bubble", "voice-player",
    ]) {
      elements[id] = document.getElementById(id);
    }

    elements["camera-button"].addEventListener("click", startCamera);
    elements["agent-button"].addEventListener("click", startAgent);
    elements["observe-button"].addEventListener("click", () => runCycle(true));
    elements["stop-button"].addEventListener("click", stopAll);
    document.addEventListener("ai-vision-live2d-ready", updateLive2DStatus);
    document.addEventListener("ai-vision-live2d-error", handleLive2DError);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && state.agentRunning) {
        scheduleNext(2_000);
      }
    });

    updateLive2DStatus();
    await loadConfigAndStatus();
  }

  async function loadConfigAndStatus() {
    try {
      const [configResponse, statusResponse] = await Promise.all([
        fetch("/api/config", {cache: "no-store"}),
        fetch("/api/status", {cache: "no-store"}),
      ]);
      state.config = await configResponse.json();
      const status = await statusResponse.json();
      elements["model-name"].textContent = state.config.model || "unknown";
      elements["runtime-status"].dataset.state = status.ok ? "ok" : "error";
      elements["runtime-status-text"].textContent = status.ok ? "Runtime ready" : "Runtime degraded";
      if (!status.ok) {
        showWarnings([status.ollama?.error || "Ollama model or VOICEVOX is not ready"]);
      }
    } catch (error) {
      elements["runtime-status"].dataset.state = "error";
      elements["runtime-status-text"].textContent = "Runtime unavailable";
      showWarnings([String(error)]);
    }
  }

  async function startCamera() {
    if (state.stream) {
      return;
    }
    try {
      setActivity("カメラの許可を待っています…");
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: {ideal: 1280},
          height: {ideal: 720},
          facingMode: "user",
        },
        audio: false,
      });
      elements.camera.srcObject = state.stream;
      await elements.camera.play();
      elements["camera-state"].textContent = "CAMERA ON";
      elements["camera-button"].disabled = true;
      elements["agent-button"].disabled = false;
      elements["observe-button"].disabled = false;
      elements["stop-button"].disabled = false;
      setActivity("カメラ準備完了。画像はブラウザから直接Runtimeへ送信されます。");
    } catch (error) {
      state.stream = null;
      setActivity(`カメラを開始できません: ${error}`);
      showWarnings(["カメラ権限とHTTPS接続を確認してください。"]);
    }
  }

  async function startAgent() {
    if (!state.stream || state.agentRunning) {
      return;
    }
    await ensureAudioContext();
    state.agentRunning = true;
    elements["agent-button"].disabled = true;
    elements["agent-state"].textContent = "OBSERVING";
    elements["stop-button"].disabled = false;
    setActivity("自律観測を開始しました。");
    await runCycle(true);
  }

  function stopAll() {
    state.agentRunning = false;
    state.abortController?.abort();
    state.abortController = null;
    state.inFlight = false;
    clearTimeout(state.timer);
    state.timer = null;
    stopLipSync();
    elements["voice-player"].pause();
    elements["voice-player"].removeAttribute("src");
    if (state.stream) {
      for (const track of state.stream.getTracks()) {
        track.stop();
      }
    }
    state.stream = null;
    elements.camera.srcObject = null;
    elements["camera-state"].textContent = "CAMERA OFF";
    elements["camera-button"].disabled = false;
    elements["agent-button"].disabled = true;
    elements["observe-button"].disabled = true;
    elements["stop-button"].disabled = true;
    elements["agent-state"].textContent = "STOPPED";
    elements["speech-bubble"].hidden = true;
    setActivity("停止しました。カメラも切断されています。");
  }

  async function runCycle(force = false) {
    if (!state.stream || state.inFlight) {
      return;
    }
    if (document.hidden && !force) {
      scheduleNext(2_000);
      return;
    }

    const frame = captureFrame();
    const now = Date.now();
    const maxSilent = state.config?.maximum_silent_observation_ms || 15_000;
    const threshold = state.config?.recommended_scene_threshold || 0.08;
    if (!force && frame.difference < threshold && now - state.lastObservedAt < maxSilent) {
      setActivity(`変化待ち (${(frame.difference * 100).toFixed(1)}%)`);
      scheduleNext(1_000);
      return;
    }

    state.inFlight = true;
    const abortController = new AbortController();
    state.abortController = abortController;
    state.lastObservedAt = now;
    elements["agent-state"].textContent = "DECIDING";
    setActivity("VLMで状況を観測しています…");
    try {
      const response = await fetch("/api/cycle", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        signal: abortController.signal,
        body: JSON.stringify({
          session_id: state.sessionId,
          mime_type: "image/jpeg",
          image_base64: frame.imageBase64,
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail || result.error || `HTTP ${response.status}`);
      }
      renderResult(result);
      await performAction(result.action, result.audio_url);
      showWarnings(result.warnings || []);
      if (state.agentRunning) {
        scheduleNext(result.action.next_observation_ms);
      }
    } catch (error) {
      if (error.name === "AbortError") {
        return;
      }
      elements["agent-state"].textContent = "DEGRADED";
      setActivity(`観測に失敗しました: ${error}`);
      showWarnings([String(error)]);
      if (state.agentRunning) {
        scheduleNext(5_000);
      }
    } finally {
      if (state.abortController === abortController) {
        state.abortController = null;
      }
      state.inFlight = false;
    }
  }

  function captureFrame() {
    const canvas = elements["capture-canvas"];
    const context = canvas.getContext("2d", {alpha: false});
    const video = elements.camera;
    const sourceWidth = video.videoWidth || 640;
    const sourceHeight = video.videoHeight || 360;
    const ratio = Math.min(640 / sourceWidth, 360 / sourceHeight);
    canvas.width = Math.max(1, Math.round(sourceWidth * ratio));
    canvas.height = Math.max(1, Math.round(sourceHeight * ratio));
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const differenceCanvas = elements["difference-canvas"];
    const differenceContext = differenceCanvas.getContext("2d", {alpha: false, willReadFrequently: true});
    differenceContext.drawImage(canvas, 0, 0, differenceCanvas.width, differenceCanvas.height);
    const pixels = differenceContext.getImageData(0, 0, differenceCanvas.width, differenceCanvas.height).data;
    let difference = 1;
    if (state.lastFrame && state.lastFrame.length === pixels.length) {
      let sum = 0;
      for (let index = 0; index < pixels.length; index += 4) {
        sum += Math.abs(pixels[index] - state.lastFrame[index]);
        sum += Math.abs(pixels[index + 1] - state.lastFrame[index + 1]);
        sum += Math.abs(pixels[index + 2] - state.lastFrame[index + 2]);
      }
      difference = sum / ((pixels.length / 4) * 3 * 255);
    }
    state.lastFrame = new Uint8ClampedArray(pixels);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.76);
    return {imageBase64: dataUrl.split(",", 2)[1], difference};
  }

  function renderResult(result) {
    const observation = result.observation;
    const action = result.action;
    elements["trace-id"].textContent = result.trace_id.slice(0, 12);
    elements.latency.textContent = `${result.timings_ms.total} ms`;
    elements["observation-summary"].textContent = observation.summary;
    elements.confidence.textContent = `${Math.round(observation.confidence * 100)}%`;
    elements["observation-json"].textContent = JSON.stringify(observation, null, 2);
    renderTags(elements["event-list"], [...observation.events, ...observation.visible_objects]);
    elements["action-speech"].textContent = action.speech || "発話なし";
    elements["reason-code"].textContent = action.reason_code;
    elements["action-json"].textContent = JSON.stringify(action, null, 2);
    renderTags(elements["action-tags"], [action.emotion, action.motion, action.gaze]);
    setActivity(
      `観測 ${result.timings_ms.observation}ms / 判断 ${result.timings_ms.decision}ms / 音声 ${result.timings_ms.tts}ms`,
    );
  }

  function renderTags(container, values) {
    container.replaceChildren();
    for (const value of values) {
      const tag = document.createElement("span");
      tag.textContent = value;
      container.append(tag);
    }
  }

  async function performAction(action, audioUrl) {
    elements["agent-state"].textContent = action.speech ? "SPEAKING" : "ACTING";
    elements["character-stage"].dataset.emotion = action.emotion;
    elements["character-stage"].dataset.motion = "idle";
    requestAnimationFrame(() => {
      elements["character-stage"].dataset.motion = action.motion;
    });
    await window.AIVisionLive2D?.applyAction(action);

    if (action.speech) {
      elements["speech-bubble"].textContent = action.speech;
      elements["speech-bubble"].hidden = false;
    } else {
      elements["speech-bubble"].hidden = true;
    }

    if (audioUrl) {
      await playAudio(audioUrl);
    }
    elements["agent-state"].textContent = state.agentRunning ? "COOLDOWN" : "IDLE";
  }

  async function ensureAudioContext() {
    if (!state.audioContext) {
      state.audioContext = new AudioContext();
      state.analyser = state.audioContext.createAnalyser();
      state.analyser.fftSize = 256;
      state.audioSource = state.audioContext.createMediaElementSource(elements["voice-player"]);
      state.audioSource.connect(state.analyser);
      state.analyser.connect(state.audioContext.destination);
    }
    if (state.audioContext.state === "suspended") {
      await state.audioContext.resume();
    }
  }

  async function playAudio(url) {
    await ensureAudioContext();
    const player = elements["voice-player"];
    player.src = `${url}?t=${Date.now()}`;
    startLipSync();
    try {
      await player.play();
      await new Promise((resolve) => {
        player.addEventListener("ended", resolve, {once: true});
        player.addEventListener("error", resolve, {once: true});
        player.addEventListener("pause", resolve, {once: true});
      });
    } finally {
      stopLipSync();
    }
  }

  function startLipSync() {
    stopLipSync();
    const values = new Uint8Array(state.analyser.frequencyBinCount);
    const update = () => {
      state.analyser.getByteFrequencyData(values);
      let sum = 0;
      for (let index = 2; index < Math.min(values.length, 30); index += 1) {
        sum += values[index];
      }
      const openness = Math.min(1, sum / (28 * 120));
      elements["avatar-mouth"].dataset.speaking = "true";
      elements["avatar-mouth"].style.setProperty("--mouth-open", `${8 + openness * 24}px`);
      window.AIVisionLive2D?.setMouthOpen(openness);
      state.lipSyncFrame = requestAnimationFrame(update);
    };
    update();
  }

  function stopLipSync() {
    if (state.lipSyncFrame) {
      cancelAnimationFrame(state.lipSyncFrame);
      state.lipSyncFrame = null;
    }
    if (elements["avatar-mouth"]) {
      elements["avatar-mouth"].dataset.speaking = "false";
    }
    window.AIVisionLive2D?.setMouthOpen(0);
  }

  function scheduleNext(milliseconds) {
    clearTimeout(state.timer);
    if (!state.agentRunning) {
      return;
    }
    const minimum = state.config?.minimum_observation_ms || 2_000;
    const maximum = state.config?.maximum_observation_ms || 60_000;
    const delay = Math.max(minimum, Math.min(maximum, Number(milliseconds) || 5_000));
    state.timer = setTimeout(() => runCycle(false), delay);
  }

  function showWarnings(warnings) {
    const list = elements["warning-list"];
    list.replaceChildren();
    elements["warning-card"].hidden = warnings.length === 0;
    for (const warning of warnings) {
      const item = document.createElement("li");
      item.textContent = warning;
      list.append(item);
    }
  }

  function updateLive2DStatus() {
    if (!elements["live2d-state"]) {
      return;
    }
    elements["live2d-state"].textContent = window.AIVisionLive2D?.isReady() ? "ready" : "fallback";
  }

  function handleLive2DError(event) {
    if (elements["live2d-state"]) {
      elements["live2d-state"].textContent = "load error";
    }
    showWarnings([`Live2Dを読み込めませんでした: ${event.detail || "unknown error"}`]);
  }

  function setActivity(message) {
    elements.activity.textContent = message;
  }
})();
