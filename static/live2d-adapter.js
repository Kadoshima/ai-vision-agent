(() => {
  "use strict";

  const defaultMappings = {
    expressions: {
      neutral: "neutral",
      happy: "happy",
      surprised: "surprised",
      concerned: "concerned",
      thinking: "thinking",
    },
    motions: {
      idle: ["Idle", 0],
      nod: ["Nod", 0],
      small_wave: ["Wave", 0],
      look_around: ["LookAround", 0],
      thinking: ["Thinking", 0],
    },
  };

  const gazeCoordinates = {
    camera: [0, 0],
    neutral: [0, 0],
    left: [-0.65, 0],
    right: [0.65, 0],
    down: [0, -0.55],
  };

  const state = {
    model: null,
    mappings: defaultMappings,
  };

  function mergeMappings(custom = {}) {
    return {
      expressions: {...defaultMappings.expressions, ...(custom.expressions || {})},
      motions: {...defaultMappings.motions, ...(custom.motions || {})},
    };
  }

  async function applyAction(action) {
    if (!state.model || !action) {
      return false;
    }
    const model = state.model;
    try {
      const expression = state.mappings.expressions[action.emotion];
      if (expression && typeof model.expression === "function") {
        await model.expression(expression);
      }

      const motion = state.mappings.motions[action.motion];
      if (motion && typeof model.motion === "function") {
        await model.motion(motion[0], motion[1] || 0, 3);
      }

      const gaze = gazeCoordinates[action.gaze] || gazeCoordinates.neutral;
      if (typeof model.focus === "function") {
        model.focus(gaze[0], gaze[1], true);
      }
      return true;
    } catch (error) {
      console.warn("Live2D action failed", error);
      return false;
    }
  }

  function setMouthOpen(value) {
    if (!state.model) {
      return false;
    }
    const coreModel = state.model.internalModel?.coreModel;
    if (!coreModel || typeof coreModel.setParameterValueById !== "function") {
      return false;
    }
    coreModel.setParameterValueById("ParamMouthOpenY", Math.max(0, Math.min(1, value)));
    return true;
  }

  function registerModel(model, mappings = {}) {
    if (!model) {
      throw new Error("Live2D model is required");
    }
    state.model = model;
    state.mappings = mergeMappings(mappings);
    document.getElementById("character-stage")?.classList.add("live2d-ready");
    document.dispatchEvent(new CustomEvent("ai-vision-live2d-ready"));
  }

  window.AIVisionLive2D = {
    registerModel,
    applyAction,
    setMouthOpen,
    isReady: () => Boolean(state.model),
  };
})();
