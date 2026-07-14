/*
 * Mark-kun integration for the Live2D sample model.
 *
 * Runtime files expected in /live2d:
 *   pixi.min.js                 (PixiJS 6.5.10, MIT)
 *   unsafe-eval.min.js          (@pixi/unsafe-eval 6.5.10, MIT)
 *   cubism4.min.js              (pixi-live2d-display 0.4.0, MIT)
 *   live2dcubismcore.min.js     (Cubism SDK for Web Core)
 *   model/mark_free_t04.model3.json and referenced model assets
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

  try {
    await loadScript("/live2d/pixi.min.js");
    await loadScript("/live2d/unsafe-eval.min.js");
    await loadScript("/live2d/live2dcubismcore.min.js");

    // pixi-live2d-display 0.4.0 predates the Core 6 API rename. Restore the
    // previous method name before its Cubism 4 adapter captures the Core API.
    const CoreModel = window.Live2DCubismCore?.Model;
    if (CoreModel?.prototype?.getRenderOrders && !CoreModel.__aiVisionCompat) {
      const fromMoc = CoreModel.fromMoc;
      CoreModel.fromMoc = function compatibleFromMoc(moc) {
        const model = fromMoc.call(this, moc);
        if (model?.drawables && !model.drawables.renderOrders) {
          model.drawables.renderOrders = model.getRenderOrders().subarray(0, model.drawables.count);
        }
        return model;
      };
      CoreModel.__aiVisionCompat = true;
    }

    await loadScript("/live2d/cubism4.min.js");

    const container = document.getElementById("live2d-container");
    if (!container || !window.PIXI?.live2d?.Live2DModel) {
      throw new Error("Live2D runtime did not initialize");
    }

    const app = new PIXI.Application({
      resizeTo: container,
      backgroundAlpha: 0,
      antialias: true,
      autoDensity: true,
      resolution: Math.min(window.devicePixelRatio || 1, 2),
    });
    container.appendChild(app.view);

    const model = await PIXI.live2d.Live2DModel.from(
      "/live2d/model/mark_free_t04.model3.json",
      {autoInteract: false},
    );
    model.anchor.set(0.5, 0.5);
    app.stage.addChild(model);

    const fitModel = () => {
      model.scale.set(1);
      const scale = Math.min(
        app.renderer.width / Math.max(model.width, 1),
        app.renderer.height / Math.max(model.height, 1),
      ) * 0.9;
      model.scale.set(scale);
      model.position.set(app.renderer.width / 2, app.renderer.height / 2);
    };
    fitModel();
    new ResizeObserver(() => requestAnimationFrame(fitModel)).observe(container);

    AIVisionLive2D.registerModel(model, {
      expressions: {
        neutral: null,
        happy: null,
        surprised: null,
        concerned: null,
        thinking: null,
      },
      motions: {
        idle: ["Idle", 0],
        nod: ["Tap", 0],
        small_wave: ["Tap", 2],
        look_around: ["FlickDown", 0],
        thinking: ["Tap", 1],
      },
    });
    document.getElementById("live2d-credit")?.removeAttribute("hidden");
  } catch (error) {
    console.error("Live2D bootstrap failed", error);
    document.dispatchEvent(new CustomEvent("ai-vision-live2d-error", {
      detail: String(error),
    }));
  }
})();
