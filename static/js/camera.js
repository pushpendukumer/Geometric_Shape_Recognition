/*
 * Webcam capture for the GSR workspace.
 *
 * Uses navigator.mediaDevices.getUserMedia, which requires a secure context:
 * either http://localhost / http://127.0.0.1 or an https:// page. Camera
 * tracks are always stopped when the camera is no longer needed.
 */
(function () {
  "use strict";

  const video = document.getElementById("cameraVideo");
  const status = document.getElementById("cameraStatus");
  const startBtn = document.getElementById("startCamBtn");
  const captureBtn = document.getElementById("captureBtn");
  const retakeBtn = document.getElementById("retakeBtn");
  const stopBtn = document.getElementById("stopCamBtn");
  const canvas = document.getElementById("captureCanvas");

  if (!video) return;

  let stream = null;
  let capturedDataUrl = null;

  function setStatus(message, kind) {
    const cls = kind === "error" ? "alert-danger"
      : kind === "warn" ? "alert-warning"
      : kind === "ok" ? "alert-success" : "alert-secondary";
    status.className = "alert mt-3 mb-0 small " + cls;
    status.innerHTML = message;
  }

  function secureContextOk() {
    return window.isSecureContext ||
      ["localhost", "127.0.0.1", "::1"].includes(window.location.hostname);
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("<i class='bi bi-x-octagon me-1'></i>Your browser does not support camera access.", "error");
      return;
    }
    if (!secureContextOk()) {
      setStatus("<i class='bi bi-shield-lock me-1'></i>Camera access needs HTTPS or localhost. " +
        "Open the app at <strong>http://127.0.0.1:5000</strong>.", "error");
      return;
    }
    setStatus("<i class='bi bi-hourglass-split me-1'></i>Requesting camera permission…", "warn");
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      video.srcObject = stream;
      await video.play().catch(function () {});
      capturedDataUrl = null;
      startBtn.disabled = true;
      captureBtn.disabled = false;
      stopBtn.disabled = false;
      retakeBtn.disabled = true;
      setStatus("<i class='bi bi-check-circle me-1'></i>Camera is live. Frame a shape and capture.", "ok");
    } catch (err) {
      let msg = "Could not access the camera.";
      if (err && err.name === "NotAllowedError") msg = "Camera permission was denied. Allow it in the browser address bar and try again.";
      else if (err && err.name === "NotFoundError") msg = "No camera device was found.";
      else if (err && err.name === "NotReadableError") msg = "The camera is already in use by another application.";
      setStatus("<i class='bi bi-x-octagon me-1'></i>" + msg, "error");
      stopCamera();
    }
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
    }
    video.srcObject = null;
    startBtn.disabled = false;
    captureBtn.disabled = true;
    stopBtn.disabled = true;
    retakeBtn.disabled = !!capturedDataUrl ? false : true;
  }

  function capture() {
    if (!stream) return;
    const w = video.videoWidth || 1280;
    const h = video.videoHeight || 720;
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(video, 0, 0, w, h);
    capturedDataUrl = canvas.toDataURL("image/png");
    setStatus("<i class='bi bi-check-circle me-1'></i>Image captured. Click <strong>Run Detection</strong> to use it.", "ok");
    retakeBtn.disabled = false;
    captureBtn.disabled = true;
    stopCamera();
    // Publish the captured image to the workspace.
    document.dispatchEvent(new CustomEvent("gsr:captured", { detail: { dataUrl: capturedDataUrl } }));
  }

  function retake() {
    capturedDataUrl = null;
    setStatus("<i class='bi bi-info-circle me-1'></i>Cleared. Start the camera again to retake.", "secondary");
    retakeBtn.disabled = true;
    startCamera();
  }

  startBtn && startBtn.addEventListener("click", startCamera);
  captureBtn && captureBtn.addEventListener("click", capture);
  retakeBtn && retakeBtn.addEventListener("click", retake);
  stopBtn && stopBtn.addEventListener("click", stopCamera);

  // Release the camera when leaving the page or hiding the tab.
  window.addEventListener("pagehide", stopCamera);
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) stopCamera();
  });

  window.GSRCamera = {
    getCaptured: function () { return capturedDataUrl; },
    stop: stopCamera
  };
})();
