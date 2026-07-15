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
    micStream: null,
    micContext: null,
    micSource: null,
    micAnalyser: null,
    micProcessor: null,
    micFrame: null,
    micChunks: [],
    micPreRoll: [],
    utteranceActive: false,
    utteranceStartedAt: 0,
    lastVoiceAt: 0,
    voiceCandidateAt: 0,
    micNoiseFloor: 0.004,
    micSuppressedUntil: 0,
    assistantSpeaking: false,
    conversationInFlight: false,
    conversationAbortController: null,
    audioChunkQueue: Promise.resolve(),
    audioPlaybackQueue: Promise.resolve(),
    audioPlaybackGeneration: 0,
    turnCommitTimer: null,
    pendingTranscript: "",
    pendingUserElement: null,
    streamingAssistantElement: null,
    lastBackchannelAt: 0,
    activeResponse: null,
    activePlayback: null,
    pendingInterruption: null,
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
      "conversation-button", "mic-led", "mic-state", "conversation-route", "conversation-log",
      "conversation-form", "conversation-input", "fast-model-name",
    ]) {
      elements[id] = document.getElementById(id);
    }

    elements["camera-button"].addEventListener("click", startCamera);
    elements["agent-button"].addEventListener("click", startAgent);
    elements["observe-button"].addEventListener("click", () => runCycle(true));
    elements["stop-button"].addEventListener("click", stopAll);
    elements["conversation-button"].addEventListener("click", toggleConversation);
    elements["conversation-form"].addEventListener("submit", handleConversationSubmit);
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
      elements["fast-model-name"].textContent = state.config.fast_model || "unknown";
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

  async function toggleConversation() {
    if (state.micStream) {
      stopConversation();
      return;
    }
    if (!state.config?.stt_enabled) {
      showWarnings(["サーバー側の音声認識が無効です。テキスト入力は利用できます。"]);
      return;
    }
    try {
      await ensureAudioContext();
      state.micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
        video: false,
      });
      state.micContext = new AudioContext();
      state.micSource = state.micContext.createMediaStreamSource(state.micStream);
      state.micAnalyser = state.micContext.createAnalyser();
      state.micAnalyser.fftSize = 1024;
      state.micAnalyser.smoothingTimeConstant = 0.2;
      state.micProcessor = state.micContext.createScriptProcessor(4096, 1, 1);
      state.micProcessor.addEventListener("audioprocess", handleMicPcm);
      state.micSource.connect(state.micAnalyser);
      state.micSource.connect(state.micProcessor);
      state.micProcessor.connect(state.micContext.destination);
      state.micNoiseFloor = 0.004;
      state.micSuppressedUntil = performance.now() + 800;
      elements["conversation-button"].textContent = "マイク会話を停止";
      elements["stop-button"].disabled = false;
      setMicState("listening", "LISTENING");
      elements["conversation-route"].textContent = "周囲の音を調整しています…";
      monitorMicrophone();
    } catch (error) {
      stopConversation();
      showWarnings([`マイクを開始できません: ${error}`]);
    }
  }

  function handleMicPcm(event) {
    const output = event.outputBuffer.getChannelData(0);
    output.fill(0);
    const input = event.inputBuffer.getChannelData(0);
    if (!input.length) {
      return;
    }
    if (performance.now() < state.micSuppressedUntil) {
      state.utteranceActive = false;
      state.micChunks = [];
      state.micPreRoll = [];
      return;
    }
    const chunk = new Float32Array(input);
    if (state.utteranceActive) {
      state.micChunks.push(chunk);
    } else {
      state.micPreRoll.push(chunk);
      const maximumChunks = Math.max(
        2,
        Math.ceil(
          (state.micContext.sampleRate * (state.assistantSpeaking ? 0.28 : 0.65))
          / chunk.length,
        ),
      );
      state.micPreRoll = state.micPreRoll.slice(-maximumChunks);
    }
  }

  function monitorMicrophone() {
    cancelAnimationFrame(state.micFrame);
    if (!state.micAnalyser) {
      return;
    }
    const samples = new Float32Array(state.micAnalyser.fftSize);
    const tick = () => {
      if (!state.micAnalyser) {
        return;
      }
      state.micAnalyser.getFloatTimeDomainData(samples);
      let energy = 0;
      for (const value of samples) {
        energy += value * value;
      }
      const rms = Math.sqrt(energy / samples.length);
      const now = performance.now();
      const blocked = now < state.micSuppressedUntil;
      if (blocked) {
        state.voiceCandidateAt = 0;
        state.micPreRoll = [];
        state.micFrame = requestAnimationFrame(tick);
        return;
      }

      const ordinaryThreshold = Math.min(0.04, Math.max(0.01, state.micNoiseFloor * 3.2));
      const outputRms = assistantOutputRms();
      const startThreshold = state.assistantSpeaking
        ? Math.min(0.085, Math.max(0.018, ordinaryThreshold, outputRms * 0.32))
        : ordinaryThreshold;
      const endThreshold = Math.max(0.006, startThreshold * 0.55);
      const voiced = rms >= (state.utteranceActive ? endThreshold : startThreshold);
      if (
        !state.utteranceActive
        && rms < Math.max(0.012, state.micNoiseFloor * 1.8)
      ) {
        state.micNoiseFloor = Math.min(
          0.02,
          Math.max(0.0015, state.micNoiseFloor * 0.97 + rms * 0.03),
        );
      }

      if (!state.utteranceActive && voiced) {
        state.voiceCandidateAt ||= now;
        const candidateMs = state.assistantSpeaking || state.conversationInFlight ? 260 : 160;
        if (now - state.voiceCandidateAt >= candidateMs) {
          beginUtterance(now);
        }
      } else if (!voiced) {
        state.voiceCandidateAt = 0;
      }

      if (state.utteranceActive) {
        if (voiced) {
          state.lastVoiceAt = now;
        }
        const chunkSilence = state.config?.stt_chunk_silence_ms || 550;
        const longEnough = now - state.utteranceStartedAt >= 350;
        const ended = longEnough && now - state.lastVoiceAt >= chunkSilence;
        const tooLong = now - state.utteranceStartedAt >= 6_000;
        if (ended || tooLong) {
          finishUtterance();
        }
      }
      state.micFrame = requestAnimationFrame(tick);
    };
    tick();
  }

  function assistantOutputRms() {
    if (!state.assistantSpeaking || !state.analyser) {
      return 0;
    }
    const output = new Uint8Array(state.analyser.fftSize);
    state.analyser.getByteTimeDomainData(output);
    let energy = 0;
    for (const value of output) {
      const normalized = (value - 128) / 128;
      energy += normalized * normalized;
    }
    return Math.sqrt(energy / output.length);
  }

  function beginUtterance(now) {
    clearTimeout(state.turnCommitTimer);
    state.turnCommitTimer = null;
    if (state.assistantSpeaking || state.conversationInFlight) {
      interruptAssistant();
    }
    state.utteranceActive = true;
    state.utteranceStartedAt = now;
    state.lastVoiceAt = now;
    state.micChunks = state.micPreRoll.splice(0);
    state.voiceCandidateAt = 0;
    setMicState("speaking", "HEARING YOU");
    elements["conversation-route"].textContent = "音声を短い区間で認識しています…";
  }

  function finishUtterance() {
    if (!state.utteranceActive) {
      return;
    }
    const chunks = state.micChunks.splice(0);
    state.utteranceActive = false;
    state.micPreRoll = [];
    setMicState("listening", "LISTENING");
    if (!chunks.length || !state.micContext) {
      return;
    }
    queueAudioChunk(encodePcmWav(chunks, state.micContext.sampleRate));
    const chunkSilence = state.config?.stt_chunk_silence_ms || 550;
    const commitSilence = state.config?.turn_commit_silence_ms || 1_300;
    scheduleTurnCommit(Math.max(250, commitSilence - chunkSilence));
  }

  function encodePcmWav(chunks, inputSampleRate) {
    const totalSamples = chunks.reduce((total, chunk) => total + chunk.length, 0);
    const pcm = new Float32Array(totalSamples);
    let offset = 0;
    for (const chunk of chunks) {
      pcm.set(chunk, offset);
      offset += chunk.length;
    }

    const sampleRate = Math.min(16_000, inputSampleRate);
    const ratio = inputSampleRate / sampleRate;
    const outputSamples = Math.max(1, Math.floor(pcm.length / ratio));
    const wav = new ArrayBuffer(44 + outputSamples * 2);
    const view = new DataView(wav);
    writeAscii(view, 0, "RIFF");
    view.setUint32(4, 36 + outputSamples * 2, true);
    writeAscii(view, 8, "WAVE");
    writeAscii(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeAscii(view, 36, "data");
    view.setUint32(40, outputSamples * 2, true);

    for (let index = 0; index < outputSamples; index += 1) {
      const start = Math.floor(index * ratio);
      const end = Math.max(start + 1, Math.min(pcm.length, Math.floor((index + 1) * ratio)));
      let sum = 0;
      for (let sourceIndex = start; sourceIndex < end; sourceIndex += 1) {
        sum += pcm[sourceIndex];
      }
      const sample = Math.max(-1, Math.min(1, sum / (end - start)));
      view.setInt16(44 + index * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    return new Blob([wav], {type: "audio/wav"});
  }

  function writeAscii(view, offset, value) {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  }

  function interruptAssistant() {
    captureInterruptedPlayback();
    const response = state.activeResponse;
    if (response?.inputText) {
      const spoken = response.spokenText.trim();
      state.pendingInterruption = {
        user_text: response.inputText,
        assistant_spoken: spoken,
      };
      if (response.element?.isConnected) {
        response.element.textContent = spoken || "…";
        response.element.classList.remove("streaming");
        response.element.classList.add("interrupted");
      }
    }
    state.audioPlaybackGeneration += 1;
    state.audioPlaybackQueue = Promise.resolve();
    const player = elements["voice-player"];
    if (!player.paused) {
      player.pause();
      player.currentTime = 0;
      stopLipSync();
    }
    if (state.conversationInFlight) {
      state.conversationAbortController?.abort();
      state.conversationInFlight = false;
    }
    state.activeResponse = null;
    state.activePlayback = null;
    state.streamingAssistantElement = null;
  }

  function captureInterruptedPlayback() {
    const playback = state.activePlayback;
    if (!playback || playback.committed || !playback.text) {
      return;
    }
    const player = elements["voice-player"];
    const ratio = Number.isFinite(player.duration) && player.duration > 0
      ? Math.max(0, Math.min(1, player.currentTime / player.duration))
      : 0;
    const length = ratio > 0 ? Math.max(1, Math.floor(playback.text.length * ratio)) : 0;
    commitPlaybackText(playback, playback.text.slice(0, length));
  }

  function commitPlaybackText(playback, text) {
    if (playback.committed) {
      return;
    }
    playback.committed = true;
    if (text && playback.response) {
      playback.response.spokenText += text;
    }
  }

  function queueAudioChunk(blob) {
    state.audioChunkQueue = state.audioChunkQueue
      .then(() => sendAudioChunk(blob))
      .catch((error) => {
        showWarnings([`音声断片の認識に失敗しました: ${error}`]);
      });
  }

  async function sendAudioChunk(blob) {
    elements["conversation-route"].textContent = "音声断片を認識しています…";
    const query = new URLSearchParams({session_id: state.sessionId});
    const response = await fetch(`/api/conversation/audio/chunk?${query}`, {
      method: "POST",
      headers: {"Content-Type": blob.type || "audio/wav"},
      body: blob,
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || result.error || `HTTP ${response.status}`);
    }
    if (result.ignored) {
      elements["conversation-route"].textContent = "次の発話を待っています…";
      return;
    }
    state.pendingTranscript = result.accumulated_text || result.input_text;
    upsertPendingUserMessage(state.pendingTranscript);
    elements["conversation-route"].textContent =
      `逐次STT ${result.timings_ms?.stt ?? "-"}ms / 相槌 ${result.model}`;
    const backchannel = result.backchannel;
    if (backchannel?.text && !state.utteranceActive) {
      showBackchannel(backchannel);
    }
  }

  function scheduleTurnCommit(delayMs) {
    clearTimeout(state.turnCommitTimer);
    state.turnCommitTimer = setTimeout(async () => {
      state.turnCommitTimer = null;
      await state.audioChunkQueue;
      if (!state.utteranceActive && state.pendingTranscript && !state.conversationInFlight) {
        await streamConversation({use_pending_audio: true});
      }
    }, delayMs);
  }

  function showBackchannel(backchannel) {
    state.lastBackchannelAt = performance.now();
    elements["speech-bubble"].textContent = backchannel.text;
    elements["speech-bubble"].hidden = false;
    window.AIVisionLive2D?.applyAction({
      speech: backchannel.text,
      emotion: "neutral",
      motion: "nod",
      gaze: "camera",
    });
    if (backchannel.audio_url) {
      queueAudioPlayback(backchannel.audio_url, false);
    }
  }

  async function handleConversationSubmit(event) {
    event.preventDefault();
    const text = elements["conversation-input"].value.trim();
    if (!text) {
      return;
    }
    elements["conversation-input"].value = "";
    appendConversationMessage("user", text);
    interruptAssistant();
    await streamConversation({text});
  }

  async function streamConversation(input) {
    const abortController = new AbortController();
    const submittedInterruption = state.pendingInterruption;
    const responseContext = {
      inputText: input.text || (input.use_pending_audio ? state.pendingTranscript : ""),
      receivedText: "",
      spokenText: "",
      element: null,
    };
    state.conversationAbortController = abortController;
    state.conversationInFlight = true;
    state.streamingAssistantElement = null;
    state.activeResponse = responseContext;
    elements["conversation-route"].textContent = "9Bモデルが返答を生成しています…";
    setMicState("processing", "THINKING");
    try {
      const response = await fetch("/api/conversation/stream", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          session_id: state.sessionId,
          ...input,
          ...(submittedInterruption ? {interrupted_turn: submittedInterruption} : {}),
        }),
        signal: abortController.signal,
      });
      if (!response.ok) {
        const result = await response.json();
        throw new Error(result.detail || result.error || `HTTP ${response.status}`);
      }
      if (!response.body) {
        throw new Error("streaming response body is unavailable");
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalResult = null;
      while (true) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }
          const event = JSON.parse(line);
          if (event.type === "error") {
            throw new Error(event.detail || "stream failed");
          }
          if (event.type === "start") {
            responseContext.inputText = event.input_text || responseContext.inputText;
            state.pendingTranscript = "";
            state.pendingUserElement?.classList.remove("pending");
            state.pendingUserElement = null;
            if (state.pendingInterruption === submittedInterruption) {
              state.pendingInterruption = null;
            }
            if (
              event.backchannel?.text
              && performance.now() - state.lastBackchannelAt >= 1_500
            ) {
              showBackchannel(event.backchannel);
            }
            elements["trace-id"].textContent = event.trace_id.slice(0, 12);
          } else if (event.type === "text_delta") {
            responseContext.receivedText += event.text;
            appendStreamingAssistantText(event.text);
          } else if (event.type === "audio") {
            queueAudioPlayback(event.audio_url, true, {
              text: event.text,
              response: responseContext,
            });
          } else if (event.type === "done") {
            finalResult = event;
          }
        }
        if (done) {
          break;
        }
      }
      if (finalResult) {
        finalizeStreamingAssistant(finalResult.action.speech);
        renderConversationResult(finalResult, false);
        await performAction(finalResult.action, null);
      }
      await state.audioPlaybackQueue;
    } catch (error) {
      if (error.name !== "AbortError") {
        showWarnings([`会話に失敗しました: ${error}`]);
        elements["conversation-route"].textContent = "会話ストリームに失敗しました";
      }
    } finally {
      if (state.conversationAbortController === abortController) {
        state.conversationAbortController = null;
        state.conversationInFlight = false;
      }
      if (state.activeResponse === responseContext) {
        state.activeResponse = null;
      }
      if (state.micStream && elements["voice-player"].paused) {
        setMicState("listening", "LISTENING");
      }
    }
  }

  function renderConversationResult(result, appendMessage = true) {
    if (appendMessage) {
      appendConversationMessage("assistant", result.action.speech);
    }
    const firstToken = result.timings_ms.first_token;
    const firstAudio = result.timings_ms.first_audio;
    elements["conversation-route"].textContent = [
      `会話 ${result.model}`,
      firstToken == null ? null : `初字 ${firstToken}ms`,
      firstAudio == null ? null : `初音声 ${firstAudio}ms`,
      `完了 ${result.timings_ms.total}ms`,
    ].filter(Boolean).join(" / ");
    elements["trace-id"].textContent = result.trace_id.slice(0, 12);
    elements.latency.textContent = `${result.timings_ms.total} ms`;
    elements["action-speech"].textContent = result.action.speech;
    elements["reason-code"].textContent = result.action.reason_code;
    elements["action-json"].textContent = JSON.stringify(result.action, null, 2);
    renderTags(elements["action-tags"], [result.action.emotion, result.action.motion, result.action.gaze]);
    showWarnings(result.warnings || []);
  }

  function appendConversationMessage(role, text) {
    elements["conversation-log"].querySelector(".conversation-empty")?.remove();
    const message = document.createElement("p");
    message.className = `conversation-message ${role}`;
    message.textContent = text;
    elements["conversation-log"].append(message);
    while (elements["conversation-log"].children.length > 12) {
      elements["conversation-log"].firstElementChild.remove();
    }
    elements["conversation-log"].scrollTop = elements["conversation-log"].scrollHeight;
  }

  function upsertPendingUserMessage(text) {
    if (!state.pendingUserElement?.isConnected) {
      elements["conversation-log"].querySelector(".conversation-empty")?.remove();
      state.pendingUserElement = document.createElement("p");
      state.pendingUserElement.className = "conversation-message user pending";
      elements["conversation-log"].append(state.pendingUserElement);
    }
    state.pendingUserElement.textContent = text;
    elements["conversation-log"].scrollTop = elements["conversation-log"].scrollHeight;
  }

  function appendStreamingAssistantText(text) {
    if (!state.streamingAssistantElement?.isConnected) {
      elements["conversation-log"].querySelector(".conversation-empty")?.remove();
      state.streamingAssistantElement = document.createElement("p");
      state.streamingAssistantElement.className = "conversation-message assistant streaming";
      elements["conversation-log"].append(state.streamingAssistantElement);
    }
    if (state.activeResponse) {
      state.activeResponse.element = state.streamingAssistantElement;
    }
    state.streamingAssistantElement.textContent += text;
    elements["speech-bubble"].textContent = state.streamingAssistantElement.textContent;
    elements["speech-bubble"].hidden = false;
    elements["conversation-log"].scrollTop = elements["conversation-log"].scrollHeight;
  }

  function finalizeStreamingAssistant(text) {
    if (!state.streamingAssistantElement?.isConnected) {
      appendConversationMessage("assistant", text);
      return;
    }
    state.streamingAssistantElement.textContent = text;
    state.streamingAssistantElement.classList.remove("streaming");
    state.streamingAssistantElement = null;
  }

  function setMicState(stateName, label) {
    elements["mic-led"].dataset.state = stateName;
    elements["mic-state"].textContent = label;
  }

  function stopConversation() {
    clearTimeout(state.turnCommitTimer);
    state.turnCommitTimer = null;
    cancelAnimationFrame(state.micFrame);
    state.micFrame = null;
    state.micProcessor?.removeEventListener("audioprocess", handleMicPcm);
    state.micProcessor?.disconnect();
    state.micSource?.disconnect();
    state.micAnalyser?.disconnect();
    state.micProcessor = null;
    state.micSource = null;
    for (const track of state.micStream?.getTracks() || []) {
      track.stop();
    }
    state.micStream = null;
    state.micAnalyser = null;
    state.micContext?.close();
    state.micContext = null;
    state.micChunks = [];
    state.micPreRoll = [];
    state.utteranceActive = false;
    state.assistantSpeaking = false;
    state.micSuppressedUntil = 0;
    state.voiceCandidateAt = 0;
    state.pendingTranscript = "";
    state.pendingUserElement = null;
    state.activeResponse = null;
    state.activePlayback = null;
    state.pendingInterruption = null;
    state.audioPlaybackGeneration += 1;
    state.audioPlaybackQueue = Promise.resolve();
    if (elements["conversation-button"]) {
      elements["conversation-button"].textContent = "マイク会話を開始";
      setMicState("off", "MIC OFF");
    }
  }

  function stopAll() {
    state.agentRunning = false;
    state.abortController?.abort();
    state.abortController = null;
    state.conversationAbortController?.abort();
    state.conversationAbortController = null;
    stopConversation();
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
    if (
      state.conversationInFlight
      || state.utteranceActive
      || state.assistantSpeaking
      || !elements["voice-player"].paused
    ) {
      if (state.agentRunning) {
        scheduleNext(1_500);
      }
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
    elements["agent-state"].textContent = "OBSERVING";
    setActivity("VLMで会話用の視覚コンテキストを更新しています…");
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
    return playAudioWithOptions(url, {gateMic: true});
  }

  function queueAudioPlayback(url, gateMic, metadata = null) {
    const generation = state.audioPlaybackGeneration;
    state.audioPlaybackQueue = state.audioPlaybackQueue
      .then(() => {
        if (generation !== state.audioPlaybackGeneration) {
          return undefined;
        }
        return playAudioWithOptions(url, {gateMic, metadata});
      })
      .catch((error) => showWarnings([`音声再生に失敗しました: ${error}`]));
    return state.audioPlaybackQueue;
  }

  async function playAudioWithOptions(url, {gateMic, metadata = null}) {
    await ensureAudioContext();
    const player = elements["voice-player"];
    player.src = `${url}?t=${Date.now()}`;
    state.assistantSpeaking = Boolean(gateMic);
    const playback = gateMic && metadata
      ? {text: metadata.text || "", response: metadata.response || null, committed: false}
      : null;
    if (playback) {
      state.activePlayback = playback;
    }
    if (state.micStream && gateMic) {
      setMicState("assistant", "AI SPEAKING");
    }
    startLipSync();
    let playbackReason = "error";
    try {
      await player.play();
      playbackReason = await new Promise((resolve) => {
        player.addEventListener("ended", () => resolve("ended"), {once: true});
        player.addEventListener("error", () => resolve("error"), {once: true});
        player.addEventListener("pause", () => resolve("pause"), {once: true});
      });
      if (playbackReason === "ended" && playback) {
        commitPlaybackText(playback, playback.text);
      }
    } finally {
      stopLipSync();
      state.assistantSpeaking = false;
      if (gateMic && playbackReason === "ended" && !state.utteranceActive) {
        state.micSuppressedUntil = performance.now() + 160;
      }
      if (state.micStream && gateMic) {
        setMicState("listening", "LISTENING");
      }
      if (state.activePlayback === playback) {
        state.activePlayback = null;
      }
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
