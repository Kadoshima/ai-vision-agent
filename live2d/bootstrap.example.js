/*
 * Copy this file to bootstrap.js in the mounted /live2d directory.
 * Also place licensed Cubism Core, PIXI, pixi-live2d-display, and model files
 * under that directory. These files are intentionally not distributed here.
 */
(async () => {
  "use strict";

  const loadScript = (source) => new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = source;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`Failed to load ${source}`));
    document.head.append(script);
  });

  await loadScript("/live2d/pixi.min.js");
  await loadScript("/live2d/live2dcubismcore.min.js");
  await loadScript("/live2d/cubism4.min.js");

  const container = document.getElementById("live2d-container");
  const app = new PIXI.Application({
    resizeTo: container,
    backgroundAlpha: 0,
    antialias: true,
  });
  container.appendChild(app.view);

  const model = await PIXI.live2d.Live2DModel.from("/live2d/model/model3.json");
  model.anchor.set(0.5, 0.5);
  model.position.set(app.renderer.width / 2, app.renderer.height / 2);
  model.scale.set(Math.min(app.renderer.width / model.width, app.renderer.height / model.height) * 0.9);
  app.stage.addChild(model);

  AIVisionLive2D.registerModel(model, {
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
  });
})();
