/*
 * GSR workspace controller.
 *
 * Handles: file upload / drag-drop, sample selection, camera-captured images,
 * settings collection, calling the /api/process endpoints, and rendering the
 * full results dashboard (summary, images, chart, table, DIP stages, exports).
 */
(function () {
  "use strict";

  const GSR = window.GSR || {};

  // ------------------------------------------------------------------ state
  const state = {
    source: null,        // 'file' | 'camera' | 'sample'
    file: null,          // File object for uploads
    dataUrl: null,       // preview data URL
    sampleName: null,
    lastResult: null
  };

  // -------------------------------------------------------------- elements
  const el = (id) => document.getElementById(id);
  const dropzone = el("dropzone");
  const fileInput = el("fileInput");
  const selectionPanel = el("selectionPanel");
  const selectionPreview = el("selectionPreview");
  const selectionName = el("selectionName");
  const selectionMeta = el("selectionMeta");
  const runBtn = el("runBtn");
  const runHint = el("runHint");
  const alertBox = el("alertBox");
  const loading = el("loading");
  const results = el("results");

  const STAGE_INFO = {
    original: { label: "Original", caption: "Resized input image (aspect ratio preserved)." },
    grayscale: { label: "Grayscale", caption: "Colour information collapsed to luminance." },
    blurred: { label: "Blurred", caption: "Gaussian blur reduces noise and fine texture." },
    threshold: { label: "Binary", caption: "Thresholding separates shapes from the background." },
    morphology: { label: "Morphology", caption: "Opening/closing cleans the binary mask." },
    canny: { label: "Canny edges", caption: "Gradient-based edge map." },
    contours: { label: "Contours", caption: "External contours found on the mask." },
    annotated: { label: "Annotated", caption: "Detections drawn with labels and boxes." }
  };
  const STAGE_ORDER = ["original", "grayscale", "blurred", "threshold",
                       "morphology", "canny", "contours", "annotated"];

  const CLASS_COLORS = {
    "Circle": "#e74c3c", "Ellipse": "#2874c0", "Triangle": "#28c828",
    "Square": "#ffa500", "Rectangle": "#ff69b4", "Pentagon": "#1e90ff",
    "Hexagon": "#800080", "Heptagon": "#008080", "Octagon": "#b8a000",
    "Star": "#ffb300", "Rhombus": "#ff0080", "Trapezoid": "#8b4513",
    "Parallelogram": "#00aaaa", "Irregular Polygon": "#969696", "Unknown": "#787878"
  };

  // ------------------------------------------------------------- settings
  function num(id) { return parseFloat(el(id).value); }
  function bool(id) { return el(id).checked; }

  function collectSettings() {
    const params = {
      threshold_method: el("thresholdMethod").value,
      manual_threshold: num("manualThreshold"),
      threshold_invert: bool("thresholdInvert"),
      auto_invert: bool("autoInvert"),
      blur_kernel: num("blurKernel"),
      morph_kernel: num("morphKernel"),
      morph_open: bool("morphOpen"),
      morph_close: bool("morphClose"),
      canny_low: num("cannyLow"),
      canny_high: num("cannyHigh"),
      min_area: num("minArea"),
      approx_epsilon: num("approxEpsilon"),
      separate_touching: bool("separateTouching"),
      use_edge_detection: bool("useEdgeDetection"),
      segmentation: el("segmentationMode").value,
      color_sat_min: num("colorSatMin"),
      color_val_min: num("colorValMin")
    };
    const tolerances = {
      circularity_circle: num("circularityCircle"),
      ellipse_axis_ratio: num("ellipseAxisRatio"),
      square_aspect_tol: num("squareAspectTol"),
      star_solidity_max: num("starSolidityMax"),
      min_confidence: num("minConfidence")
    };
    return { params, tolerances };
  }

  // Live slider value labels.
  const sliderLabels = [
    ["manualThreshold", "manualThresholdVal"], ["blurKernel", "blurKernelVal"],
    ["cannyLow", "cannyLowVal"], ["cannyHigh", "cannyHighVal"],
    ["morphKernel", "morphKernelVal"], ["minArea", "minAreaVal"],
    ["approxEpsilon", "approxEpsilonVal"], ["circularityCircle", "circularityCircleVal"],
    ["ellipseAxisRatio", "ellipseAxisRatioVal"], ["squareAspectTol", "squareAspectTolVal"],
    ["starSolidityMax", "starSolidityMaxVal"], ["minConfidence", "minConfidenceVal"],
    ["colorSatMin", "colorSatMinVal"], ["colorValMin", "colorValMinVal"]
  ];
  sliderLabels.forEach(function (pair) {
    const input = el(pair[0]), out = el(pair[1]);
    if (!input || !out) return;
    const sync = function () { out.textContent = input.value; };
    input.addEventListener("input", sync);
    sync();
  });

  el("resetSettings").addEventListener("click", function () {
    const d = GSR.defaults, t = GSR.tolerances;
    el("thresholdMethod").value = d.threshold_method;
    el("manualThreshold").value = d.manual_threshold;
    el("autoInvert").checked = d.auto_invert;
    el("thresholdInvert").checked = d.threshold_invert;
    el("segmentationMode").value = d.segmentation;
    el("colorSatMin").value = d.color_sat_min;
    el("colorValMin").value = d.color_val_min;
    el("blurKernel").value = d.blur_kernel;
    el("morphKernel").value = d.morph_kernel;
    el("morphOpen").checked = d.morph_open;
    el("morphClose").checked = d.morph_close;
    el("cannyLow").value = d.canny_low;
    el("cannyHigh").value = d.canny_high;
    el("minArea").value = d.min_area;
    el("approxEpsilon").value = d.approx_epsilon;
    el("separateTouching").checked = d.separate_touching;
    el("useEdgeDetection").checked = d.use_edge_detection;
    el("circularityCircle").value = t.circularity_circle;
    el("ellipseAxisRatio").value = t.ellipse_axis_ratio;
    el("squareAspectTol").value = t.square_aspect_tol;
    el("starSolidityMax").value = t.star_solidity_max;
    el("minConfidence").value = t.min_confidence;
    syncSegmentationControls();
    sliderLabels.forEach(function (p) { const o = el(p[1]); if (o) o.textContent = el(p[0]).value; });
  });

  // Show the colour-specific sliders only when colour segmentation is active.
  const colorControls = el("colorControls");
  function syncSegmentationControls() {
    if (!colorControls) return;
    const colorMode = el("segmentationMode").value === "color";
    colorControls.classList.toggle("d-none", !colorMode);
  }
  el("segmentationMode").addEventListener("change", syncSegmentationControls);
  syncSegmentationControls();

  // --------------------------------------------------------------- alerts
  function showAlert(message, kind) {
    alertBox.className = "alert alert-" + (kind || "danger");
    alertBox.innerHTML = message;
    alertBox.classList.remove("d-none");
    alertBox.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  function clearAlert() { alertBox.classList.add("d-none"); }

  function showLoading(on) {
    loading.classList.toggle("d-none", !on);
    runBtn.disabled = on || !state.source;
    if (on) runBtn.innerHTML = "<span class='spinner-border spinner-border-sm me-2'></span>Processing…";
    else runBtn.innerHTML = "<i class='bi bi-magic me-2'></i>Run Detection";
  }

  // ------------------------------------------------------- selection logic
  function setSelection(source, opts) {
    state.source = source;
    state.file = opts.file || null;
    state.dataUrl = opts.dataUrl || null;
    state.sampleName = opts.sampleName || null;

    selectionPreview.src = opts.dataUrl;
    selectionName.textContent = opts.name;
    selectionMeta.textContent = opts.meta || "";
    selectionPanel.classList.remove("d-none");
    runBtn.disabled = false;
    runHint.textContent = "Detect shapes: " + opts.name;
    clearAlert();
  }

  function clearSelection() {
    state.source = null; state.file = null; state.dataUrl = null; state.sampleName = null;
    selectionPanel.classList.add("d-none");
    runBtn.disabled = true;
    runHint.textContent = "Select an image to enable detection.";
    fileInput.value = "";
  }
  el("clearSelection").addEventListener("click", clearSelection);

  // --------------------------------------------------------- file upload
  function validateFile(file) {
    const ok = /\.(jpe?g|png|bmp|webp)$/i.test(file.name);
    if (!ok) return "Unsupported file type. Please use JPG, JPEG, PNG, BMP or WEBP.";
    const maxMb = GSR.maxUploadMb || 16;
    if (file.size > maxMb * 1024 * 1024) return "File is too large. Maximum size is " + maxMb + " MB.";
    if (file.size === 0) return "The selected file is empty.";
    return null;
  }

  function handleFile(file) {
    if (!file) return;
    const error = validateFile(file);
    if (error) { showAlert("<i class='bi bi-exclamation-triangle me-1'></i>" + error, "danger"); return; }
    const reader = new FileReader();
    reader.onload = function (e) {
      const sizeKb = (file.size / 1024).toFixed(0);
      setSelection("file", {
        file: file, dataUrl: e.target.result,
        name: file.name, meta: sizeKb + " KB · " + file.type
      });
    };
    reader.onerror = function () { showAlert("Could not read the selected file.", "danger"); };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", function () { fileInput.click(); });
  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", function () { handleFile(fileInput.files[0]); });
  ["dragenter", "dragover"].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.add("gsr-dropzone-active"); });
  });
  ["dragleave", "drop"].forEach(function (ev) {
    dropzone.addEventListener(ev, function (e) { e.preventDefault(); dropzone.classList.remove("gsr-dropzone-active"); });
  });
  dropzone.addEventListener("drop", function (e) {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) handleFile(files[0]);
  });

  // ------------------------------------------------------------ samples
  document.querySelectorAll(".gsr-sample-thumb").forEach(function (btn) {
    btn.addEventListener("click", function () {
      loadSample(btn.getAttribute("data-sample"), true);
    });
  });

  function loadSample(name, runNow) {
    const sample = (GSR.samples || []).find(function (s) { return s.name === name; });
    if (!sample) return;
    setSelection("sample", {
      dataUrl: sample.url, name: sample.description,
      sampleName: sample.name, meta: "Built-in sample"
    });
    if (runNow) runDetection();
  }

  // ------------------------------------------------------------- camera
  document.addEventListener("gsr:captured", function (e) {
    setSelection("camera", {
      dataUrl: e.detail.dataUrl, name: "Captured photo",
      meta: "Webcam capture (PNG)"
    });
  });

  // ------------------------------------------------------ run detection
  runBtn.addEventListener("click", runDetection);

  async function runDetection() {
    if (!state.source) return;
    clearAlert();
    showLoading(true);
    const { params, tolerances } = collectSettings();

    try {
      let response;
      if (state.source === "sample") {
        response = await fetch("/api/process-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: state.sampleName, params: params, tolerances: tolerances })
        });
      } else {
        const form = new FormData();
        if (state.source === "file" && state.file) {
          form.append("image", state.file);
        } else if (state.source === "camera" && state.dataUrl) {
          form.append("image_base64", state.dataUrl);
        }
        form.append("params", JSON.stringify(params));
        form.append("tolerances", JSON.stringify(tolerances));
        response = await fetch("/api/process", { method: "POST", body: form });
      }

      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(data.error || "Processing failed.");
      }
      renderResults(data);
    } catch (err) {
      showAlert("<i class='bi bi-x-octagon me-1'></i>" + (err.message || "Unexpected error."), "danger");
    } finally {
      showLoading(false);
    }
  }

  // ----------------------------------------------------------- rendering
  function renderResults(data) {
    state.lastResult = data;
    const s = data.summary;

    el("metricTotal").textContent = s.total;
    el("metricTime").innerHTML = Math.round(s.processing_time_ms) + "<small>ms</small>";
    el("metricDims").textContent = s.original_size[0] + "×" + s.original_size[1];
    el("metricConf").innerHTML = Math.round((s.mean_confidence || 0) * 100) + "<small>%</small>";

    el("imgOriginal").src = data.stages.original;
    el("imgAnnotated").src = data.stages.annotated;
    el("compareBefore").src = data.stages.original;
    el("compareAfter").src = data.stages.annotated;

    const dl = data.downloads;
    el("dlAnnotated").href = dl.annotated;
    el("dlMask").href = dl.mask;
    el("dlOriginal").href = dl.original;
    el("dlCsv").href = dl.csv;
    el("dlJson").href = dl.json;

    renderCategoryChart(s.by_class);
    renderTable(data.detections);
    renderStages(data.stages);
    renderMetadata(data);

    results.classList.remove("d-none");
    results.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderCategoryChart(byClass) {
    const container = el("categoryChart");
    container.innerHTML = "";
    const entries = Object.entries(byClass).sort(function (a, b) { return b[1] - a[1]; });
    if (!entries.length) {
      container.innerHTML = "<p class='text-muted small mb-0'>No shapes were detected in this image.</p>";
      return;
    }
    const max = Math.max.apply(null, entries.map(function (e) { return e[1]; }));
    entries.forEach(function (entry) {
      const label = entry[0], count = entry[1];
      const row = document.createElement("div");
      row.className = "gsr-chart-row";
      row.innerHTML =
        "<span class='gsr-chart-label'>" + label + "</span>" +
        "<span class='gsr-chart-bar-wrap'><span class='gsr-chart-bar' style='width:" +
        Math.round((count / max) * 100) + "%;background:" + (CLASS_COLORS[label] || "#888") + "'></span></span>" +
        "<span class='gsr-chart-count'>" + count + "</span>";
      container.appendChild(row);
    });
  }

  function renderTable(detections) {
    const tbody = document.querySelector("#detectionTable tbody");
    tbody.innerHTML = "";
    if (!detections.length) {
      tbody.innerHTML = "<tr><td colspan='6' class='text-muted text-center py-3'>No shapes detected. Try adjusting the settings.</td></tr>";
      return;
    }
    detections.forEach(function (d) {
      const tr = document.createElement("tr");
      const color = CLASS_COLORS[d.label] || "#888";
      tr.title = d.reason || "";
      tr.innerHTML =
        "<td>" + d.id + "</td>" +
        "<td><span class='gsr-dot' style='background:" + color + "'></span>" + d.display_label + "</td>" +
        "<td>" + Math.round(d.confidence * 100) + "%</td>" +
        "<td>" + Math.round(d.area) + "</td>" +
        "<td>" + d.width + "×" + d.height + "</td>" +
        "<td>" + d.vertices + "</td>";
      tbody.appendChild(tr);
    });
  }

  function renderStages(stages) {
    const tabBar = el("stageTabs");
    tabBar.innerHTML = "";
    const image = el("stageImage");
    const caption = el("stageCaption");
    const available = STAGE_ORDER.filter(function (k) { return stages[k]; });

    function select(key) {
      image.src = stages[key];
      const info = STAGE_INFO[key] || { label: key, caption: "" };
      caption.textContent = info.label + " — " + info.caption;
      tabBar.querySelectorAll("button").forEach(function (b) {
        b.classList.toggle("active", b.dataset.key === key);
      });
    }

    available.forEach(function (key, i) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "gsr-stage-tab" + (i === 0 ? " active" : "");
      btn.dataset.key = key;
      btn.textContent = (STAGE_INFO[key] || { label: key }).label;
      btn.addEventListener("click", function () { select(key); });
      tabBar.appendChild(btn);
    });
    if (available.length) select(available[0]);
  }

  function renderMetadata(data) {
    const s = data.summary;
    const p = s.parameters || {};
    const c = s.contours || {};
    const rows = [
      ["Original size", s.original_size[0] + " × " + s.original_size[1] + " px"],
      ["Processed size", s.processed_size[0] + " × " + s.processed_size[1] + " px"],
      ["Resize scale", s.scale],
      ["Processing time", s.processing_time_ms + " ms"],
      ["Shapes detected", s.total],
      ["Mean confidence", Math.round((s.mean_confidence || 0) * 100) + "%"],
      ["Segmentation", s.segmentation || p.segmentation],
      ["Foreground", Math.round((s.foreground_fraction || 0) * 100) + "%"],
      ["Contours found", c.found],
      ["After min area", c.above_min_area],
      ["Frame remnants dropped", c.frame_removed],
      ["Labels / specks dropped", c.labels_removed],
      ["Final after dedup", c.after_dedup],
      ["Threshold method", p.threshold_method],
      ["Blur kernel", p.blur_kernel],
      ["Morphology kernel", p.morph_kernel],
      ["Canny thresholds", p.canny_low + " / " + p.canny_high],
      ["Min contour area", p.min_area],
      ["Polygon epsilon", p.approx_epsilon + "%"],
      ["Separate touching", p.separate_touching ? "yes" : "no"],
      ["Edge-based mask", p.use_edge_detection ? "yes" : "no"]
    ];
    const grid = el("metaGrid");
    grid.innerHTML = rows.map(function (r) {
      return "<div class='col-6 col-md-4 mb-2'><div class='text-muted'>" + r[0] +
        "</div><div class='fw-semibold'>" + r[1] + "</div></div>";
    }).join("");
  }

  // ------------------------------------------------- comparison slider
  (function () {
    const slider = el("compareSlider");
    const overlay = el("compareOverlay");
    const handle = el("compareHandle");
    if (!slider) return;
    let dragging = false;

    function setPosition(clientX) {
      const rect = slider.getBoundingClientRect();
      let pct = ((clientX - rect.left) / rect.width) * 100;
      pct = Math.max(0, Math.min(100, pct));
      overlay.style.width = pct + "%";
      handle.style.left = pct + "%";
    }
    handle.addEventListener("mousedown", function () { dragging = true; });
    window.addEventListener("mouseup", function () { dragging = false; });
    slider.addEventListener("mousemove", function (e) { if (dragging) setPosition(e.clientX); });
    handle.addEventListener("touchstart", function () { dragging = true; });
    slider.addEventListener("touchmove", function (e) {
      if (dragging) { setPosition(e.touches[0].clientX); e.preventDefault(); }
    });
    window.addEventListener("touchend", function () { dragging = false; });
    setPosition(slider.getBoundingClientRect().left + slider.getBoundingClientRect().width / 2);
  })();

  // ------------------------------------------------------------- startup
  if (GSR.initialSample) loadSample(GSR.initialSample, true);
})();
