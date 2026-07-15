# Full-duplex voice roadmap

Updated: 2026-07-15

## Target experience

GPT-Live is the reference experience, not an API dependency. Its two important
architectural ideas are:

1. the conversational model continuously decides whether to listen, speak,
   pause, interrupt, or invoke a tool while audio input and output continue;
2. deeper search and reasoning are delegated to a separate frontier model while
   the conversational model keeps the social interaction alive.

OpenAI describes this as continuous full-duplex dialogue rather than a series
of silence-delimited turns. See [Introducing GPT-Live](https://openai.com/ja-JP/index/introducing-gpt-live/).

## Runtime 0.5.0: interruptible cascade preview

The current browser, faster-whisper, Qwen, and VOICEVOX stack remains a cascade,
but it no longer has to behave as strict half-duplex:

```text
microphone --continuous PCM + adaptive VAD----------+
                                                     |
assistant audio --> browser echo cancellation -------+--> barge-in detector
                                                     |
                                                     +--> stop audio + abort Ollama
                                                              |
latest STT fragments + latest VLM context + spoken prefix -----+
                                                              |
                                              restart Qwen 9B stream
```

- microphone PCM continues to be inspected while Qwen or VOICEVOX is active;
- outgoing audio level raises the barge-in threshold to reduce self-interrupts;
- about 260 ms of probable user speech stops playback and cancels the active
  HTTP/Ollama stream;
- only the approximate phrase prefix already played is committed as assistant
  history; generated-but-unheard text is discarded;
- the next request contains the interrupted user turn, spoken prefix, new STT
  text, dialogue history, and latest cached VLM observation;
- Qwen is explicitly told to continue without repeating or contradicting what
  the user already heard.

This is intentionally a testable approximation. Headphones are recommended.
Browser acoustic echo cancellation is useful but does not provide a clean echo
reference or speaker separation, so loud speakers can still trigger false
barge-ins.

## Native full-duplex candidates

### Recommended first experiment: LLM-jp-Moshi-v1

[LLM-jp-Moshi-v1](https://huggingface.co/llm-jp/llm-jp-moshi-v1) is the best
fit for a local Japanese experiment:

- native Japanese simultaneous input and output based on the Moshi architecture;
- approximately 7B parameters and released under Apache-2.0;
- trained for Japanese conversational continuation, turn-taking, overlaps, and
  backchannels;
- runs through the upstream Moshi streaming web server;
- requires a Linux GPU with at least 24 GB VRAM.

NII reports that it is commercially usable and outperforms the earlier J-Moshi
on naturalness and semantic appropriateness. See the
[NII release](https://www.nii.ac.jp/news/release/2026/0225.html) and
[official repository](https://github.com/llm-jp/llm-jp-moshi).

The host has two RTX A5000 cards with 24 GB each. One is assigned to Ollama and
one to faster-whisper. The Moshi requirement therefore fits only as a mutually
exclusive GPU profile at first: scale down faster-whisper, run Moshi on that
GPU, and use Moshi instead of STT/VOICEVOX for the live conversation path.

### Other useful references

- [Moshi](https://github.com/kyutai-labs/moshi) is the upstream full-duplex
  framework. Its paper reports 160 ms theoretical and 200 ms practical latency,
  but the public base conversation is not Japanese-specialized.
- [PersonaPlex](https://github.com/NVIDIA/personaplex) adds text persona and
  audio voice conditioning to Moshi. It is attractive for character control,
  but its released conversational training is English-centric and the weights
  use the NVIDIA Open Model License.
- [MiniCPM-o 4.5](https://github.com/OpenBMB/MiniCPM-V) can listen, see, and
  speak concurrently in a 9B end-to-end model. Its real-time speech conversation
  is officially bilingual English/Chinese, so it is not the first Japanese
  choice despite its strong camera integration.
- [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) supports Japanese speech
  input/output and native audio/video generation, but the published 30B-A3B
  model requires roughly 79 GB minimum BF16 memory even for the documented
  15-second-video case. It does not fit one RTX A5000.

## Target hybrid architecture

```text
browser WebRTC audio <--> Japanese full-duplex conversation model
                              |        |
                              |        +--> speech/audio --> Live2D lip sync
                              |
                              +--> dialogue/event side channel
                                         |
                   +---------------------+--------------------+
                   |                                          |
          lightweight floor manager                    deep task router
      pause/backchannel/barge-in policy       --> Qwen/VLM/tools in background
                   |                                          |
                   +------------- result event <--------------+
```

The open models solve simultaneous speech generation, but not GPT-Live-style
delegation by themselves. The remaining engineering boundary is a floor manager
that can:

1. obtain reliable partial user intent while the speech model is active;
2. decide when to delegate without turning every utterance into a task;
3. keep listening and use short native backchannels during the task;
4. insert the deep result at a natural pause without changing voice or repeating
   earlier speech.

For the first native experiment, LLM-jp-Moshi should own casual speech and
turn-taking. Qwen remains responsible for VLM observations and deep tasks. A
separate low-cost transcript/event side channel will be needed because arbitrary
Qwen text cannot simply be appended to Moshi's already-running audio generation.

## Trial sequence

1. Evaluate Runtime 0.5.0 with headphones: interrupt before audio, during the
   first phrase, and between phrases; record false-interrupt and recovery rates.
2. Run the stock LLM-jp-Moshi web UI on the second GPU with faster-whisper
   temporarily disabled. Judge only timing, overlap, backchannels, and Japanese
   naturalness.
3. If the interaction is better, connect the Moshi WebSocket audio stream to the
   existing Live2D page and expose its output level to lip sync.
4. Add the transcript/event side channel and Qwen task delegation.
5. Only then decide whether to retire the cascade path or keep both as selectable
   conversation modes.
