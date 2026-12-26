(() => {
  const CLASS_ORDER = ["Unripe", "Half-ripe", "Ripe", "Overripe"];
  const CLASS_SHORT_VI = {
    Unripe: "Chuối xanh",
    "Half-ripe": "Đang chín",
    Ripe: "Chuối chín",
    Overripe: "Quá chín",
  };
  const CLASS_COLORS = {
    Unripe: "#4F9D69",
    "Half-ripe": "#8EA84C",
    Ripe: "#C98A2E",
    Overripe: "#8B5A2B",
  };

  // DOM references
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const fpsValue = document.getElementById("fpsValue");
  const latencyValue = document.getElementById("latencyValue");
  const devicePill = document.getElementById("devicePill");
  const lightingPill = document.getElementById("lightingPill");
  const backendPill = document.getElementById("backendPill");

  const tabButtons = document.querySelectorAll(".tab-btn");
  const controlsBrowser = document.getElementById("controlsBrowser");
  const controlsVideo = document.getElementById("controlsVideo");
  const controlsLocal = document.getElementById("controlsLocal");
  const controlsUpload = document.getElementById("controlsUpload");

  const videoFileInput = document.getElementById("videoFileInput");
  const btnVideoPlayPause = document.getElementById("btnVideoPlayPause");
  const btnVideoRestart = document.getElementById("btnVideoRestart");
  const btnVideoStop = document.getElementById("btnVideoStop");
  const selVideoSpeed = document.getElementById("selVideoSpeed");
  const chkVideoLoop = document.getElementById("chkVideoLoop");
  const uploadedVideo = document.getElementById("uploadedVideo");
  const videoTimelineBar = document.getElementById("videoTimelineBar");
  const videoTimeLabel = document.getElementById("videoTimeLabel");
  const rngVideoSeek = document.getElementById("rngVideoSeek");
  const videoEngineBadge = document.getElementById("videoEngineBadge");
  const detectModeBar = document.getElementById("detectModeBar");
  const btnModeAuto = document.getElementById("btnModeAuto");
  const btnModeFocus = document.getElementById("btnModeFocus");
  const focusSizeWrap = document.getElementById("focusSizeWrap");
  const rngFocusRatio = document.getElementById("rngFocusRatio");
  const valFocusRatio = document.getElementById("valFocusRatio");

  const browserCameraSelect = document.getElementById("browserCameraSelect");
  const btnStartBrowser = document.getElementById("btnStartBrowser");
  const btnStopBrowser = document.getElementById("btnStopBrowser");
  const chkMirror = document.getElementById("chkMirror");

  const localSourceInput = document.getElementById("localSourceInput");
  const btnProbeCams = document.getElementById("btnProbeCams");
  const btnStartLocal = document.getElementById("btnStartLocal");
  const btnStopLocal = document.getElementById("btnStopLocal");

  const imageFileInput = document.getElementById("imageFileInput");
  const btnAnalyzeUpload = document.getElementById("btnAnalyzeUpload");

  const viewportWrapper = document.getElementById("viewportWrapper");
  const browserVideo = document.getElementById("browserVideo");
  const streamImage = document.getElementById("streamImage");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const overlayCtx = overlayCanvas.getContext("2d");
  const viewportPlaceholder = document.getElementById("viewportPlaceholder");

  const btnCaptureSample = document.getElementById("btnCaptureSample");
  const sampleLabelSelect = document.getElementById("sampleLabelSelect");
  const btnResetTracking = document.getElementById("btnResetTracking");
  const toastMessage = document.getElementById("toastMessage");

  const totalCountBadge = document.getElementById("totalCountBadge");
  const cntUnripe = document.getElementById("cntUnripe");
  const cntHalfripe = document.getElementById("cntHalfripe");
  const cntRipe = document.getElementById("cntRipe");
  const cntOverripe = document.getElementById("cntOverripe");
  const avgScoreText = document.getElementById("avgScoreText");
  const avgScoreMarker = document.getElementById("avgScoreMarker");
  const detectionHint = document.getElementById("detectionHint");
  const detectionsList = document.getElementById("detectionsList");

  const selDetectorProfile = document.getElementById("selDetectorProfile");
  const chkColorCalib = document.getElementById("chkColorCalib");
  const chkUseTta = document.getElementById("chkUseTta");
  const chkEnhanceLight = document.getElementById("chkEnhanceLight");
  const rngDetConf = document.getElementById("rngDetConf");
  const valDetConf = document.getElementById("valDetConf");
  const rngHoldSec = document.getElementById("rngHoldSec");
  const valHoldSec = document.getElementById("valHoldSec");
  const rngEmaAlpha = document.getElementById("rngEmaAlpha");
  const valEmaAlpha = document.getElementById("valEmaAlpha");
  const chkMaskBg = document.getElementById("chkMaskBg");
  const chkAutoOrient = document.getElementById("chkAutoOrient");
  const chkShowMasks = document.getElementById("chkShowMasks");

  let currentDetectionMode = "auto";

  // Offscreen canvas for compact JPEG frame extraction
  const sendCanvas = document.createElement("canvas");
  const sendCtx = sendCanvas.getContext("2d");

  // Runtime state
  let activeMode = "browser";
  let browserStream = null;
  let browserWs = null;
  let browserRunning = false;
  let waitingServerReply = false;
  let lastSentWidth = 640;
  let lastSentHeight = 480;
  let latestBrowserMeta = null;
  let browserRafId = null;

  let localWs = null;
  let localRunning = false;
  let toastTimer = null;

  // Uploaded Video Real-Time state (hybrid: browser <video> primary + server OpenCV fallback)
  let videoEngine = null; // "browser" | "server" | null
  let videoObjectUrl = null;
  let videoWs = null;
  let videoWaitingReply = false;
  let videoLastSentW = 640;
  let videoLastSentH = 480;
  let videoLatestMeta = null;
  let videoRafId = null;
  let videoSeeking = false;
  let videoServerPaused = false;
  let videoActiveFile = null;

  function showToast(msg, isError = false) {
    toastMessage.textContent = msg;
    toastMessage.className = "toast show" + (isError ? " error" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastMessage.classList.remove("show");
    }, 4500);
  }

  function setStatus(text, state = "idle") {
    statusText.textContent = text;
    statusDot.className = "dot" + (state === "live" ? " live" : state === "warn" ? " warn" : "");
  }

  function wsUrl(path) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${path}`;
  }

  // Load initial backend & model info
  async function loadSystemInfo() {
    try {
      const resp = await fetch("/api/system");
      if (!resp.ok) throw new Error("Server chưa sẵn sàng");
      const data = await resp.json();
      backendPill.innerHTML = `AI: <strong>${data.detector_backend}</strong> + <strong>${data.classifier_backend}</strong>`;
      if (data.gpu) {
        if (data.gpu.active) {
          const shortName = (data.gpu.device_name || "GPU").replace("NVIDIA GeForce ", "");
          devicePill.innerHTML = `GPU: <strong>${shortName}</strong>`;
          devicePill.className = "pill light-good";
        } else {
          devicePill.innerHTML = `Thiết bị: <strong>CPU</strong>`;
          devicePill.className = "pill";
        }
      }

      if (data.settings) {
        selDetectorProfile.value = data.settings.detector_profile || "accurate";
        chkColorCalib.checked = data.settings.color_calibration !== false;
        chkUseTta.checked = data.settings.use_tta !== false;
        chkEnhanceLight.checked = Boolean(data.settings.enhance_lighting);
        rngDetConf.value = data.settings.det_conf;
        valDetConf.textContent = Number(data.settings.det_conf).toFixed(2);
        rngHoldSec.value = data.settings.hold_missing_seconds ?? 0.45;
        valHoldSec.textContent = `${Number(rngHoldSec.value).toFixed(2)}s`;
        rngEmaAlpha.value = data.settings.ema_alpha;
        valEmaAlpha.textContent = Number(data.settings.ema_alpha).toFixed(2);
        chkMaskBg.checked = Boolean(data.settings.mask_background);
        chkAutoOrient.checked = Boolean(data.settings.auto_orient_horizontal);
        chkShowMasks.checked = Boolean(data.settings.show_masks);
        rngFocusRatio.value = data.settings.focus_box_ratio ?? 0.58;
        valFocusRatio.textContent = `${Math.round(Number(rngFocusRatio.value) * 100)}%`;
        applyDetectionModeUI(data.settings.detection_mode || "auto", false);
      }
    } catch (err) {
      backendPill.textContent = "Đang kết nối máy chủ AI...";
      setTimeout(loadSystemInfo, 2000);
    }
  }

  async function refreshBrowserCameras() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === "videoinput");
      const currentVal = browserCameraSelect.value;
      browserCameraSelect.innerHTML = "";
      if (videoInputs.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Không tìm thấy webcam trình duyệt";
        browserCameraSelect.appendChild(opt);
        return;
      }
      videoInputs.forEach((dev, i) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Webcam #${i + 1}`;
        browserCameraSelect.appendChild(opt);
      });
      if ([...browserCameraSelect.options].some((o) => o.value === currentVal)) {
        browserCameraSelect.value = currentVal;
      }
    } catch (_) {
      // Ignore permission errors before first getUserMedia
    }
  }

  // Mode Switching
  function switchMode(newMode) {
    if (newMode === activeMode) return;
    stopBrowserCamera();
    stopUploadedVideo();
    stopLocalCamera();
    activeMode = newMode;

    tabButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === newMode));
    controlsBrowser.classList.toggle("hidden", newMode !== "browser");
    controlsVideo.classList.toggle("hidden", newMode !== "video");
    controlsLocal.classList.toggle("hidden", newMode !== "local");
    controlsUpload.classList.toggle("hidden", newMode !== "upload");
    detectModeBar.classList.toggle("hidden-el", newMode === "upload");

    browserVideo.classList.add("hidden-el");
    uploadedVideo.classList.add("hidden-el");
    videoTimelineBar.classList.add("hidden-el");
    streamImage.classList.add("hidden-el");
    clearOverlayCanvas();
    viewportPlaceholder.classList.remove("hidden");

    if (newMode === "upload") {
      viewportPlaceholder.querySelector("h3").textContent = "Chưa chọn ảnh tải lên";
      viewportPlaceholder.querySelector("p").innerHTML =
        "Chọn một ảnh quả chuối (JPG, PNG, WEBP) rồi nhấn <strong>Phân tích ảnh</strong>.";
    } else if (newMode === "video") {
      viewportPlaceholder.querySelector("h3").textContent = "Chưa chọn file video";
      viewportPlaceholder.querySelector("p").innerHTML =
        "Chọn file video (<strong>MP4, MOV, WEBM, AVI, MKV</strong>) quay quả hoặc nải chuối. Video sẽ chạy theo thời gian thực giống hệt camera trực tiếp!";
    } else if (newMode === "local") {
      viewportPlaceholder.querySelector("h3").textContent = "Chưa kết nối Camera OpenCV / IP Cam";
      viewportPlaceholder.querySelector("p").innerHTML =
        "Nhập <code>0</code> cho webcam laptop, <code>1</code> cho camera USB, hoặc dán URL ứng dụng <strong>IP Webcam</strong> trên điện thoại rồi nhấn <strong>Kết nối Camera</strong>.";
    } else {
      viewportPlaceholder.querySelector("h3").textContent = "Chưa bật webcam trình duyệt";
      viewportPlaceholder.querySelector("p").innerHTML =
        "Nhấn <strong>Bật Camera</strong> để nhận diện theo thời gian thực trực tiếp trên trình duyệt (60 FPS).";
    }
    renderEmptyResults();
    setStatus("Sẵn sàng", "idle");
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.mode));
  });

  // =========================================================================
  // MODE 1: BROWSER CAMERA (getUserMedia + WebSocket + HTML5 Canvas Overlay)
  // =========================================================================
  async function startBrowserCamera() {
    if (browserRunning) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Trình duyệt không hỗ trợ mở camera. Hãy chuyển sang tab Camera OpenCV.", true);
      return;
    }

    try {
      setStatus("Đang mở webcam...", "warn");
      const deviceId = browserCameraSelect.value;
      const constraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 600 } }
          : { width: { ideal: 960 }, height: { ideal: 600 }, facingMode: "environment" },
        audio: false,
      };

      browserStream = await navigator.mediaDevices.getUserMedia(constraints);
      browserVideo.srcObject = browserStream;
      await browserVideo.play();
      await refreshBrowserCameras();

      browserVideo.classList.remove("hidden-el");
      browserVideo.classList.toggle("mirrored", chkMirror.checked);
      streamImage.classList.add("hidden-el");
      viewportPlaceholder.classList.add("hidden");

      browserRunning = true;
      waitingServerReply = false;
      latestBrowserMeta = null;
      btnStartBrowser.disabled = true;
      btnStopBrowser.disabled = false;

      browserWs = new WebSocket(wsUrl("/ws/browser_camera"));
      browserWs.onopen = () => {
        setStatus("Đang nhận diện trực tiếp", "live");
        sendNextBrowserFrame();
      };
      browserWs.onmessage = (event) => {
        waitingServerReply = false;
        try {
          const payload = JSON.parse(event.data);
          if (payload.meta) {
            latestBrowserMeta = payload.meta;
            updateDashboard(payload.meta);
          }
        } catch (_) {}
        if (browserRunning) {
          // Immediately pipeline the next frame for maximum FPS
          setTimeout(sendNextBrowserFrame, 5);
        }
      };
      browserWs.onerror = () => {
        showToast("Lỗi kết nối WebSocket đến máy chủ AI.", true);
      };
      browserWs.onclose = () => {
        if (browserRunning) {
          setStatus("Mất kết nối AI", "warn");
        }
      };

      // Smooth 60 FPS overlay drawing loop
      const renderLoop = () => {
        if (!browserRunning) return;
        drawBrowserOverlay();
        browserRafId = requestAnimationFrame(renderLoop);
      };
      browserRafId = requestAnimationFrame(renderLoop);
    } catch (err) {
      stopBrowserCamera();
      showToast(`Không thể mở webcam trình duyệt: ${err.message || err}`, true);
      setStatus("Lỗi camera", "warn");
    }
  }

  function sendNextBrowserFrame() {
    if (!browserRunning || waitingServerReply) return;
    if (!browserWs || browserWs.readyState !== WebSocket.OPEN) return;
    if (browserVideo.readyState < 2 || browserVideo.videoWidth === 0) {
      setTimeout(sendNextBrowserFrame, 60);
      return;
    }

    const vw = browserVideo.videoWidth;
    const vh = browserVideo.videoHeight;
    const maxW = 640;
    const scale = vw > maxW ? maxW / vw : 1.0;
    lastSentWidth = Math.round(vw * scale);
    lastSentHeight = Math.round(vh * scale);

    sendCanvas.width = lastSentWidth;
    sendCanvas.height = lastSentHeight;
    sendCtx.drawImage(browserVideo, 0, 0, lastSentWidth, lastSentHeight);

    waitingServerReply = true;
    sendCanvas.toBlob(
      (blob) => {
        if (blob && browserWs && browserWs.readyState === WebSocket.OPEN && browserRunning) {
          browserWs.send(blob);
        } else {
          waitingServerReply = false;
        }
      },
      "image/jpeg",
      0.80
    );
  }

  function stopBrowserCamera() {
    browserRunning = false;
    waitingServerReply = false;
    latestBrowserMeta = null;

    if (browserRafId) {
      cancelAnimationFrame(browserRafId);
      browserRafId = null;
    }
    if (browserWs) {
      try {
        browserWs.close();
      } catch (_) {}
      browserWs = null;
    }
    if (browserStream) {
      browserStream.getTracks().forEach((t) => t.stop());
      browserStream = null;
    }
    browserVideo.srcObject = null;
    browserVideo.classList.add("hidden-el");
    clearOverlayCanvas();
    btnStartBrowser.disabled = false;
    btnStopBrowser.disabled = true;
    if (activeMode === "browser") {
      viewportPlaceholder.classList.remove("hidden");
      setStatus("Đã dừng camera", "idle");
    }
  }

  function clearOverlayCanvas() {
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  function drawOverlayForVideo(videoEl, meta, fallbackW, fallbackH, mirrored) {
    const rect = viewportWrapper.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (overlayCanvas.width !== cw || overlayCanvas.height !== ch) {
      overlayCanvas.width = cw;
      overlayCanvas.height = ch;
    }

    overlayCtx.clearRect(0, 0, cw, ch);
    if (!meta || !videoEl.videoWidth) return;

    const srcW = meta.frame_size ? meta.frame_size[0] : fallbackW;
    const srcH = meta.frame_size ? meta.frame_size[1] : fallbackH;
    if (!srcW || !srcH) return;

    // Compute exact letterboxed display rect for object-fit: contain
    const containerRatio = cw / ch;
    const videoRatio = srcW / srcH;
    let drawW, drawH, offsetX, offsetY;
    if (videoRatio > containerRatio) {
      drawW = cw;
      drawH = cw / videoRatio;
      offsetX = 0;
      offsetY = (ch - drawH) / 2;
    } else {
      drawH = ch;
      drawW = ch * videoRatio;
      offsetX = (cw - drawW) / 2;
      offsetY = 0;
    }

    const scaleX = drawW / srcW;
    const scaleY = drawH / srcH;
    const detections = meta.detections || [];
    const isFocusMode = meta.detection_mode === "focus" && meta.focus_box;

    overlayCtx.save();
    overlayCtx.font = '600 13px "Segoe UI", system-ui, sans-serif';

    // Dim outer region around Focus Box viewfinder
    if (isFocusMode) {
      const [fx1, fy1, fx2, fy2] = meta.focus_box;
      const dfx = offsetX + fx1 * scaleX;
      const dfy = offsetY + fy1 * scaleY;
      const dfw = (fx2 - fx1) * scaleX;
      const dfh = (fy2 - fy1) * scaleY;

      overlayCtx.fillStyle = "rgba(2, 6, 23, 0.42)";
      overlayCtx.fillRect(offsetX, offsetY, drawW, dfy - offsetY);
      overlayCtx.fillRect(offsetX, dfy + dfh, drawW, offsetY + drawH - (dfy + dfh));
      overlayCtx.fillRect(offsetX, dfy, dfx - offsetX, dfh);
      overlayCtx.fillRect(dfx + dfw, dfy, offsetX + drawW - (dfx + dfw), dfh);

      const hint = "Đưa quả hoặc nải chuối vào khung ngắm";
      const hm = overlayCtx.measureText(hint);
      const hx = Math.max(offsetX + 8, dfx + (dfw - hm.width) / 2);
      const hy = Math.min(offsetY + drawH - 12, dfy + dfh + 20);
      overlayCtx.fillStyle = "rgba(15, 17, 21, 0.85)";
      roundRect(overlayCtx, hx - 8, hy - 14, hm.width + 16, 20, 5);
      overlayCtx.fill();
      overlayCtx.fillStyle = "#E5E7EB";
      overlayCtx.fillText(hint, hx, hy);
    }

    for (const det of detections) {
      let [x1, y1, x2, y2] = det.bbox;
      let rx1 = offsetX + x1 * scaleX;
      let ry1 = offsetY + y1 * scaleY;
      let rx2 = offsetX + x2 * scaleX;
      let ry2 = offsetY + y2 * scaleY;

      if (mirrored && !det.focus_mode) {
        const m1 = offsetX + drawW - (x2 * scaleX);
        const m2 = offsetX + drawW - (x1 * scaleX);
        rx1 = m1;
        rx2 = m2;
      }

      const bw = Math.max(4, rx2 - rx1);
      const bh = Math.max(4, ry2 - ry1);
      const color = det.uncertain ? "#94A3B8" : det.color_hex || "#F59E0B";

      // Optional crisp segmentation polygon outline on Canvas
      if (chkShowMasks.checked && !det.focus_mode && Array.isArray(det.contour) && det.contour.length >= 3) {
        overlayCtx.save();
        overlayCtx.beginPath();
        det.contour.forEach(([px, py], i) => {
          const cx = mirrored ? offsetX + drawW - px * scaleX : offsetX + px * scaleX;
          const cy = offsetY + py * scaleY;
          if (i === 0) overlayCtx.moveTo(cx, cy);
          else overlayCtx.lineTo(cx, cy);
        });
        overlayCtx.closePath();
        overlayCtx.fillStyle = color + "26";
        overlayCtx.fill();
        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = 1.6;
        overlayCtx.stroke();
        overlayCtx.restore();
      }

      // Box outline (dashed subtle border when temporarily held during flicker)
      overlayCtx.save();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = det.focus_mode ? 2.5 : 3;
      if (det.held) {
        overlayCtx.setLineDash([7, 5]);
        overlayCtx.globalAlpha = 0.78;
      }
      overlayCtx.strokeRect(rx1, ry1, bw, bh);
      overlayCtx.restore();

      // Subtle viewfinder corner brackets in Focus mode
      if (det.focus_mode) {
        const cl = Math.max(18, Math.min(34, bw / 6));
        overlayCtx.strokeStyle = "#E5E7EB";
        overlayCtx.lineWidth = 3;
        const corners = [
          [rx1, ry1, 1, 1],
          [rx2, ry1, -1, 1],
          [rx1, ry2, 1, -1],
          [rx2, ry2, -1, -1],
        ];
        for (const [cx, cy, dx, dy] of corners) {
          overlayCtx.beginPath();
          overlayCtx.moveTo(cx + dx * cl, cy);
          overlayCtx.lineTo(cx, cy);
          overlayCtx.lineTo(cx, cy + dy * cl);
          overlayCtx.stroke();
        }
      } else if (!det.contour) {
        overlayCtx.fillStyle = color + "18";
        overlayCtx.fillRect(rx1, ry1, bw, bh);
      }

      // Vietnamese label pill
      const prefix = det.focus_mode ? "Khung ngắm • " : det.track_id ? `#${det.track_id} ` : "";
      const title = det.uncertain
        ? `${prefix}Đang nhận diện (${det.label_vi}? ${Math.round(det.confidence)}%)`
        : `${prefix}${det.label_vi} • ${Math.round(det.confidence)}% | Chín ${Math.round(det.ripeness_score)}%`;

      const textMetrics = overlayCtx.measureText(title);
      const padX = 9;
      const pillW = textMetrics.width + padX * 2;
      const pillH = 24;
      let px = Math.max(4, Math.min(rx1, cw - pillW - 4));
      let py = ry1 - pillH - 4;
      if (py < 4) py = Math.min(ch - pillH - 4, ry1 + 4);

      overlayCtx.fillStyle = "rgba(15, 23, 42, 0.88)";
      roundRect(overlayCtx, px, py, pillW, pillH, 6);
      overlayCtx.fill();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 1.6;
      overlayCtx.stroke();

      overlayCtx.fillStyle = "#F8FAFC";
      overlayCtx.fillText(title, px + padX, py + 16);

      // Mini ripeness progress bar along bottom edge of box
      if (bw > 32) {
        const barX = rx1 + 5;
        const barY = Math.max(ry1 + 4, ry2 - 11);
        const barW = bw - 10;
        const fillW = Math.max(4, (barW * Math.min(100, Math.max(0, det.ripeness_score))) / 100);
        overlayCtx.fillStyle = "rgba(15, 23, 42, 0.78)";
        roundRect(overlayCtx, barX, barY, barW, 6, 3);
        overlayCtx.fill();
        overlayCtx.fillStyle = color;
        roundRect(overlayCtx, barX, barY, fillW, 6, 3);
        overlayCtx.fill();
      }
    }

    overlayCtx.restore();
  }

  function drawBrowserOverlay() {
    drawOverlayForVideo(browserVideo, latestBrowserMeta, lastSentWidth, lastSentHeight, chkMirror.checked);
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  chkMirror.addEventListener("change", () => {
    browserVideo.classList.toggle("mirrored", chkMirror.checked);
  });
  btnStartBrowser.addEventListener("click", startBrowserCamera);
  btnStopBrowser.addEventListener("click", stopBrowserCamera);

  // =========================================================================
  // MODE 1.5: UPLOADED VIDEO REAL-TIME SIMULATION (Browser <video> + OpenCV Fallback)
  // =========================================================================
  function formatSeconds(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function updateVideoControlButtons(enabled, isPlaying) {
    btnVideoPlayPause.disabled = !enabled;
    btnVideoRestart.disabled = !enabled;
    btnVideoStop.disabled = !enabled;
    btnVideoPlayPause.textContent = isPlaying ? "Tạm dừng" : "Phát";
  }

  async function startUploadedVideo(file) {
    if (!file) return;
    stopUploadedVideo();
    videoActiveFile = file;
    setStatus("Đang mở video...", "warn");

    const ext = (file.name.split(".").pop() || "").toLowerCase();
    // Formats that Chrome/Edge rarely decode natively -> go straight to OpenCV server engine
    const forceServerExts = new Set(["avi", "mkv", "wmv"]);
    if (forceServerExts.has(ext)) {
      await startServerVideoFallback(file);
      return;
    }

    // Try fast instant browser playback first (zero upload delay, 60 FPS video)
    videoEngine = "browser";
    videoObjectUrl = URL.createObjectURL(file);
    uploadedVideo.src = videoObjectUrl;
    uploadedVideo.loop = chkVideoLoop.checked;
    uploadedVideo.playbackRate = parseFloat(selVideoSpeed.value) || 1.0;

    let handled = false;
    const onLoaded = async () => {
      if (handled || videoEngine !== "browser") return;
      if (uploadedVideo.videoWidth === 0 || uploadedVideo.videoHeight === 0) {
        handled = true;
        cleanupListeners();
        await startServerVideoFallback(file);
        return;
      }
      handled = true;
      cleanupListeners();

      browserVideo.classList.add("hidden-el");
      streamImage.classList.add("hidden-el");
      uploadedVideo.classList.remove("hidden-el");
      viewportPlaceholder.classList.add("hidden");
      videoTimelineBar.classList.remove("hidden-el");
      videoEngineBadge.textContent = "Trình duyệt 60 FPS";

      try {
        await uploadedVideo.play();
      } catch (err) {
        showToast("Nhấn Phát nếu trình duyệt chặn tự phát video.");
      }

      updateVideoControlButtons(true, !uploadedVideo.paused);
      videoWaitingReply = false;
      videoLatestMeta = null;

      videoWs = new WebSocket(wsUrl("/ws/browser_camera"));
      videoWs.onopen = () => {
        setStatus(`Đang chạy video real-time (${file.name})`, "live");
        sendNextUploadedVideoFrame();
      };
      videoWs.onmessage = (event) => {
        videoWaitingReply = false;
        try {
          const payload = JSON.parse(event.data);
          if (payload.meta) {
            videoLatestMeta = payload.meta;
            updateDashboard(payload.meta);
          }
        } catch (_) {}
        if (videoEngine === "browser") {
          setTimeout(sendNextUploadedVideoFrame, 5);
        }
      };
      videoWs.onerror = () => showToast("Lỗi kết nối WebSocket cho video.", true);

      const videoRenderLoop = () => {
        if (videoEngine !== "browser") return;
        drawOverlayForVideo(uploadedVideo, videoLatestMeta, videoLastSentW, videoLastSentH, false);
        if (!videoSeeking && uploadedVideo.duration > 0) {
          const ratio = uploadedVideo.currentTime / uploadedVideo.duration;
          rngVideoSeek.value = String(Math.round(ratio * 1000));
          videoTimeLabel.textContent = `${formatSeconds(uploadedVideo.currentTime)} / ${formatSeconds(uploadedVideo.duration)}`;
        }
        videoRafId = requestAnimationFrame(videoRenderLoop);
      };
      videoRafId = requestAnimationFrame(videoRenderLoop);
    };

    const onError = async () => {
      if (handled) return;
      handled = true;
      cleanupListeners();
      showToast("Trình duyệt không hỗ trợ codec video này — đang tự động chuyển sang bộ giải mã OpenCV...");
      await startServerVideoFallback(file);
    };

    const cleanupListeners = () => {
      uploadedVideo.removeEventListener("loadeddata", onLoaded);
      uploadedVideo.removeEventListener("error", onError);
    };

    uploadedVideo.addEventListener("loadeddata", onLoaded);
    uploadedVideo.addEventListener("error", onError);
    uploadedVideo.load();
  }

  function sendNextUploadedVideoFrame() {
    if (videoEngine !== "browser" || videoWaitingReply) return;
    if (!videoWs || videoWs.readyState !== WebSocket.OPEN) return;
    if (uploadedVideo.readyState < 2 || uploadedVideo.videoWidth === 0) {
      setTimeout(sendNextUploadedVideoFrame, 60);
      return;
    }
    if (uploadedVideo.paused || uploadedVideo.ended) {
      setTimeout(sendNextUploadedVideoFrame, 120);
      return;
    }

    const vw = uploadedVideo.videoWidth;
    const vh = uploadedVideo.videoHeight;
    const maxW = 640;
    const scale = vw > maxW ? maxW / vw : 1.0;
    videoLastSentW = Math.round(vw * scale);
    videoLastSentH = Math.round(vh * scale);

    sendCanvas.width = videoLastSentW;
    sendCanvas.height = videoLastSentH;
    sendCtx.drawImage(uploadedVideo, 0, 0, videoLastSentW, videoLastSentH);

    videoWaitingReply = true;
    sendCanvas.toBlob(
      (blob) => {
        if (blob && videoWs && videoWs.readyState === WebSocket.OPEN && videoEngine === "browser") {
          videoWs.send(blob);
        } else {
          videoWaitingReply = false;
        }
      },
      "image/jpeg",
      0.80
    );
  }

  async function startServerVideoFallback(file) {
    if (videoObjectUrl) {
      URL.revokeObjectURL(videoObjectUrl);
      videoObjectUrl = null;
    }
    uploadedVideo.removeAttribute("src");
    uploadedVideo.classList.add("hidden-el");

    videoEngine = "server";
    videoServerPaused = false;
    setStatus("Đang tải video lên máy chủ OpenCV...", "warn");

    try {
      const form = new FormData();
      form.append("file", file);
      const speed = parseFloat(selVideoSpeed.value) || 1.0;
      const loop = chkVideoLoop.checked;
      const resp = await fetch(`/api/video/upload?loop=${loop}&speed=${speed}`, {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok || !data.running) {
        throw new Error(data.error || data.detail || "Không thể phát file video này");
      }

      browserVideo.classList.add("hidden-el");
      streamImage.classList.remove("hidden-el");
      viewportPlaceholder.classList.add("hidden");
      videoTimelineBar.classList.remove("hidden-el");
      videoEngineBadge.textContent = "Máy chủ OpenCV";
      clearOverlayCanvas();
      updateVideoControlButtons(true, true);

      videoWs = new WebSocket(wsUrl("/ws/local_camera"));
      videoWs.onopen = () => setStatus(`Đang chạy video OpenCV (${file.name})`, "live");
      videoWs.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.type === "frame") {
            streamImage.src = payload.image;
            if (payload.meta) updateDashboard(payload.meta);
            if (payload.camera && payload.camera.video) {
              const v = payload.camera.video;
              videoServerPaused = Boolean(v.paused);
              updateVideoControlButtons(true, !videoServerPaused);
              if (!videoSeeking) {
                rngVideoSeek.value = String(Math.round((v.progress || 0) * 1000));
                videoTimeLabel.textContent = `${formatSeconds(v.current_time)} / ${formatSeconds(v.duration)}`;
              }
            }
          }
        } catch (_) {}
      };
    } catch (err) {
      stopUploadedVideo();
      showToast(err.message, true);
      setStatus("Lỗi phát video", "warn");
    }
  }

  function stopUploadedVideo() {
    const prevEngine = videoEngine;
    videoEngine = null;
    videoWaitingReply = false;
    videoLatestMeta = null;
    videoServerPaused = false;

    if (videoRafId) {
      cancelAnimationFrame(videoRafId);
      videoRafId = null;
    }
    if (videoWs) {
      try {
        videoWs.close();
      } catch (_) {}
      videoWs = null;
    }
    try {
      uploadedVideo.pause();
      uploadedVideo.removeAttribute("src");
      uploadedVideo.load();
    } catch (_) {}
    if (videoObjectUrl) {
      URL.revokeObjectURL(videoObjectUrl);
      videoObjectUrl = null;
    }
    if (prevEngine === "server") {
      fetch("/api/video/stop", { method: "POST" }).catch(() => {});
    }

    uploadedVideo.classList.add("hidden-el");
    videoTimelineBar.classList.add("hidden-el");
    clearOverlayCanvas();
    updateVideoControlButtons(false, false);

    if (activeMode === "video") {
      streamImage.classList.add("hidden-el");
      viewportPlaceholder.classList.remove("hidden");
      setStatus("Đã dừng video", "idle");
    }
    videoFileInput.value = "";
  }

  videoFileInput.addEventListener("change", () => {
    const file = videoFileInput.files && videoFileInput.files[0];
    if (file) startUploadedVideo(file);
  });

  btnVideoPlayPause.addEventListener("click", async () => {
    if (videoEngine === "browser") {
      if (uploadedVideo.paused) {
        if (uploadedVideo.ended) {
          uploadedVideo.currentTime = 0;
          fetch("/api/tracking/reset", { method: "POST" }).catch(() => {});
        }
        await uploadedVideo.play();
        updateVideoControlButtons(true, true);
        sendNextUploadedVideoFrame();
      } else {
        uploadedVideo.pause();
        updateVideoControlButtons(true, false);
      }
    } else if (videoEngine === "server") {
      const nextPaused = !videoServerPaused;
      videoServerPaused = nextPaused;
      updateVideoControlButtons(true, !nextPaused);
      await fetch("/api/video/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paused: nextPaused }),
      });
    }
  });

  btnVideoRestart.addEventListener("click", async () => {
    if (videoEngine === "browser") {
      uploadedVideo.currentTime = 0;
      await fetch("/api/tracking/reset", { method: "POST" }).catch(() => {});
      await uploadedVideo.play();
      updateVideoControlButtons(true, true);
      sendNextUploadedVideoFrame();
    } else if (videoEngine === "server") {
      videoServerPaused = false;
      updateVideoControlButtons(true, true);
      await fetch("/api/video/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ restart: true }),
      });
    }
  });

  btnVideoStop.addEventListener("click", stopUploadedVideo);

  selVideoSpeed.addEventListener("change", async () => {
    const spd = parseFloat(selVideoSpeed.value) || 1.0;
    if (videoEngine === "browser") {
      uploadedVideo.playbackRate = spd;
    } else if (videoEngine === "server") {
      await fetch("/api/video/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ speed: spd }),
      });
    }
  });

  chkVideoLoop.addEventListener("change", async () => {
    const lp = chkVideoLoop.checked;
    if (videoEngine === "browser") {
      uploadedVideo.loop = lp;
    } else if (videoEngine === "server") {
      await fetch("/api/video/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ loop: lp }),
      });
    }
  });

  uploadedVideo.addEventListener("ended", () => {
    if (videoEngine === "browser" && !uploadedVideo.loop) {
      updateVideoControlButtons(true, false);
      setStatus("Đã phát hết video", "idle");
    }
  });

  rngVideoSeek.addEventListener("pointerdown", () => {
    videoSeeking = true;
  });
  rngVideoSeek.addEventListener("input", () => {
    if (videoEngine === "browser" && uploadedVideo.duration > 0) {
      const target = (parseFloat(rngVideoSeek.value) / 1000.0) * uploadedVideo.duration;
      videoTimeLabel.textContent = `${formatSeconds(target)} / ${formatSeconds(uploadedVideo.duration)}`;
    }
  });
  rngVideoSeek.addEventListener("change", async () => {
    const ratio = parseFloat(rngVideoSeek.value) / 1000.0;
    if (videoEngine === "browser" && uploadedVideo.duration > 0) {
      uploadedVideo.currentTime = ratio * uploadedVideo.duration;
      await fetch("/api/tracking/reset", { method: "POST" }).catch(() => {});
      if (!uploadedVideo.paused) sendNextUploadedVideoFrame();
    } else if (videoEngine === "server") {
      await fetch("/api/video/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seek_ratio: ratio }),
      });
    }
    videoSeeking = false;
  });

  // =========================================================================
  // MODE 2: LOCAL OPENCV / IP WEBCAM (Server VideoCapture + WebSocket)
  // =========================================================================
  async function probeLocalCameras() {
    btnProbeCams.disabled = true;
    try {
      const resp = await fetch("/api/cameras");
      const data = await resp.json();
      if (data.cameras && data.cameras.length > 0) {
        const list = data.cameras.map((c) => c.label).join(", ");
        localSourceInput.value = String(data.cameras[0].index);
        showToast(`Tìm thấy: ${list}`);
      } else {
        showToast("Không tìm thấy webcam OpenCV cục bộ. Bạn có thể nhập URL IP Webcam điện thoại.", true);
      }
    } catch (err) {
      showToast("Không thể quét camera: " + err.message, true);
    } finally {
      btnProbeCams.disabled = false;
    }
  }

  async function startLocalCamera() {
    const source = localSourceInput.value.trim() || "0";
    setStatus("Đang kết nối camera OpenCV...", "warn");
    btnStartLocal.disabled = true;

    try {
      const resp = await fetch("/api/camera/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.running) {
        throw new Error(data.error || "Không mở được camera");
      }

      localRunning = true;
      btnStopLocal.disabled = false;
      browserVideo.classList.add("hidden-el");
      streamImage.classList.remove("hidden-el");
      viewportPlaceholder.classList.add("hidden");
      clearOverlayCanvas();

      localWs = new WebSocket(wsUrl("/ws/local_camera"));
      const resolvedSrc = data.source || source;
      localWs.onopen = () => setStatus(`Đang nhận diện (${resolvedSrc})`, "live");
      localWs.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.type === "frame") {
            streamImage.src = payload.image;
            if (payload.meta) updateDashboard(payload.meta);
          } else if (payload.type === "status" && payload.camera && payload.camera.error) {
            showToast(payload.camera.error, true);
          }
        } catch (_) {}
      };
      localWs.onclose = () => {
        if (localRunning) setStatus("Đã ngắt luồng camera", "warn");
      };
    } catch (err) {
      btnStartLocal.disabled = false;
      setStatus("Lỗi camera OpenCV", "warn");
      showToast(err.message, true);
    }
  }

  async function stopLocalCamera() {
    localRunning = false;
    if (localWs) {
      try {
        localWs.close();
      } catch (_) {}
      localWs = null;
    }
    try {
      await fetch("/api/camera/stop", { method: "POST" });
    } catch (_) {}
    btnStartLocal.disabled = false;
    btnStopLocal.disabled = true;
    if (activeMode === "local") {
      streamImage.classList.add("hidden-el");
      viewportPlaceholder.classList.remove("hidden");
      setStatus("Đã dừng camera", "idle");
    }
  }

  btnProbeCams.addEventListener("click", probeLocalCameras);
  btnStartLocal.addEventListener("click", startLocalCamera);
  btnStopLocal.addEventListener("click", stopLocalCamera);

  // =========================================================================
  // MODE 3: STATIC IMAGE UPLOAD
  // =========================================================================
  async function analyzeUploadedImage() {
    const file = imageFileInput.files && imageFileInput.files[0];
    if (!file) {
      showToast("Vui lòng chọn một file ảnh quả chuối trước.", true);
      return;
    }

    btnAnalyzeUpload.disabled = true;
    setStatus("Đang phân tích ảnh...", "warn");
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await fetch("/api/analyze_image", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Không thể phân tích ảnh");

      browserVideo.classList.add("hidden-el");
      streamImage.classList.remove("hidden-el");
      streamImage.src = data.image;
      viewportPlaceholder.classList.add("hidden");
      clearOverlayCanvas();

      updateDashboard(data.meta);
      if (data.meta && data.meta.fallback_whole_image) {
        showToast("Không tách khung riêng được — đã phân loại toàn khung ảnh (chế độ ảnh cận cảnh).");
      } else {
        showToast(`Phân tích xong: phát hiện ${data.meta.summary.total_bananas} quả chuối.`);
      }
      setStatus("Phân tích hoàn tất", "live");
    } catch (err) {
      showToast(err.message, true);
      setStatus("Lỗi phân tích", "warn");
    } finally {
      btnAnalyzeUpload.disabled = false;
    }
  }

  btnAnalyzeUpload.addEventListener("click", analyzeUploadedImage);
  imageFileInput.addEventListener("change", () => {
    if (imageFileInput.files && imageFileInput.files[0]) {
      analyzeUploadedImage();
    }
  });

  // =========================================================================
  // DASHBOARD RENDERING (KPIs + PER-BANANA CARDS + PROBABILITIES)
  // =========================================================================
  function renderEmptyResults() {
    totalCountBadge.textContent = "0 quả chuối";
    cntUnripe.textContent = "0";
    cntHalfripe.textContent = "0";
    cntRipe.textContent = "0";
    cntOverripe.textContent = "0";
    avgScoreText.textContent = "—";
    avgScoreMarker.style.left = "0%";
    avgScoreMarker.style.opacity = "0.25";
    detectionHint.textContent = "Đang chờ...";
    detectionsList.innerHTML = `
      <div class="empty-state">
        Chưa phát hiện quả chuối nào trong khung hình.<br />
        Hệ thống sẽ tự động bỏ qua khi không có chuối.
      </div>`;
  }

  function updateDashboard(meta) {
    if (!meta) return;

    if (typeof meta.fps === "number") {
      fpsValue.textContent = meta.fps.toFixed(1);
    }
    if (meta.latency_ms && typeof meta.latency_ms.total === "number") {
      latencyValue.textContent = `${Math.round(meta.latency_ms.total)} ms`;
    }
    if (meta.lighting && meta.lighting.message) {
      const st = meta.lighting.status;
      lightingPill.textContent = meta.lighting.message;
      lightingPill.className = "pill " + (st === "good" ? "light-good" : "light-warn");
    }

    const summary = meta.summary || { total_bananas: 0, counts: {}, avg_ripeness_score: null };
    const counts = summary.counts || {};
    totalCountBadge.textContent = `${summary.total_bananas} quả chuối`;
    cntUnripe.textContent = counts["Unripe"] || 0;
    cntHalfripe.textContent = counts["Half-ripe"] || 0;
    cntRipe.textContent = counts["Ripe"] || 0;
    cntOverripe.textContent = counts["Overripe"] || 0;

    if (summary.avg_ripeness_score !== null && summary.avg_ripeness_score !== undefined) {
      avgScoreText.textContent = `${summary.avg_ripeness_score.toFixed(1)}%`;
      avgScoreMarker.style.left = `${Math.min(100, Math.max(0, summary.avg_ripeness_score))}%`;
      avgScoreMarker.style.opacity = "1";
    } else {
      avgScoreText.textContent = "—";
      avgScoreMarker.style.opacity = "0.25";
    }

    const detections = meta.detections || [];
    if (detections.length === 0) {
      detectionHint.textContent = "Không thấy chuối";
      detectionsList.innerHTML = `
        <div class="empty-state">
          Chưa phát hiện quả chuối nào trong khung hình.<br />
          Đưa quả chuối lại gần camera hơn ở nơi đủ sáng.
        </div>`;
      return;
    }

    detectionHint.textContent = `Đang theo dõi ${detections.length} quả`;
    detectionsList.innerHTML = detections
      .map((det) => {
        const probs = det.probabilities || {};
        const probRowsHtml = CLASS_ORDER.map((clsKey) => {
          const pct = Number(probs[clsKey] || 0);
          return `
            <div class="prob-row">
              <span class="prob-label">${CLASS_SHORT_VI[clsKey]}</span>
              <div class="prob-track">
                <div class="prob-fill" style="width:${Math.min(100, pct)}%; background:${CLASS_COLORS[clsKey]};"></div>
              </div>
              <span class="prob-val">${pct.toFixed(1)}%</span>
            </div>`;
        }).join("");

        const uncertainHtml = det.uncertain
          ? `<div class="uncertain-note">Độ tin cậy chưa cao (&lt; 50%) — hãy giữ yên quả chuối hoặc tăng ánh sáng.</div>`
          : "";

        const peelHtml = det.peel_stats
          ? `<div class="peel-telemetry">
               <span>Xanh: <strong>${det.peel_stats.green_pct}%</strong></span>
               <span>Vàng: <strong>${det.peel_stats.yellow_pct}%</strong></span>
               <span>Đốm nâu: <strong>${det.peel_stats.brown_pct}%</strong></span>
             </div>`
          : "";

        return `
          <article class="banana-card" style="--stage-color: ${det.color_hex};">
            <div class="banana-card-head">
              <div class="stage-badge">
                <span class="stage-dot"></span>
                <span>#${det.track_id} ${det.label_vi_full}</span>
              </div>
              <span class="conf-pill">${det.confidence.toFixed(1)}%</span>
            </div>

            ${uncertainHtml}
            ${peelHtml}

            <div class="ripeness-meter" style="padding: 7px 9px;">
              <div class="ripeness-meter-header" style="margin-bottom: 4px;">
                <span>Mức độ chín ước tính</span>
                <strong>${det.ripeness_score.toFixed(1)}%</strong>
              </div>
              <div class="gradient-track" style="height: 7px;">
                <div class="gradient-marker" style="left: ${Math.min(100, Math.max(0, det.ripeness_score))}%; width: 11px; height: 11px;"></div>
              </div>
            </div>

            <div class="prob-bars">${probRowsHtml}</div>

            <div class="advice-box">
              <div><strong>Đánh giá:</strong> ${det.desc}</div>
              <div><strong>Gợi ý:</strong> ${det.tip}</div>
              <div><strong>Thời gian dùng:</strong> ${det.shelf_life}</div>
            </div>
          </article>`;
      })
      .join("");
  }

  // =========================================================================
  // SETTINGS, DETECTION MODE & SAMPLE CAPTURE CONTROLS
  // =========================================================================
  function applyDetectionModeUI(mode, syncServer = true) {
    currentDetectionMode = mode === "focus" ? "focus" : "auto";
    btnModeAuto.classList.toggle("active", currentDetectionMode === "auto");
    btnModeFocus.classList.toggle("active", currentDetectionMode === "focus");
    focusSizeWrap.classList.toggle("hidden-el", currentDetectionMode !== "focus");
    if (syncServer) {
      pushSettings();
      showToast(
        currentDetectionMode === "focus"
          ? "Đã bật Khung ngắm trực tiếp — hãy đặt quả hoặc cả nải chuối vào khung giữa!"
          : "Đã chuyển về chế độ Tự động nhận diện YOLO."
      );
    }
  }

  btnModeAuto.addEventListener("click", () => applyDetectionModeUI("auto", true));
  btnModeFocus.addEventListener("click", () => applyDetectionModeUI("focus", true));

  let settingsDebounce = null;
  function pushSettings() {
    clearTimeout(settingsDebounce);
    settingsDebounce = setTimeout(async () => {
      try {
        const resp = await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            detector_profile: selDetectorProfile.value,
            detection_mode: currentDetectionMode,
            focus_box_ratio: parseFloat(rngFocusRatio.value),
            color_calibration: chkColorCalib.checked,
            use_tta: chkUseTta.checked,
            enhance_lighting: chkEnhanceLight.checked,
            det_conf: parseFloat(rngDetConf.value),
            hold_missing_seconds: parseFloat(rngHoldSec.value),
            ema_alpha: parseFloat(rngEmaAlpha.value),
            mask_background: chkMaskBg.checked,
            auto_orient_horizontal: chkAutoOrient.checked,
            show_masks: chkShowMasks.checked,
          }),
        });
        if (resp.ok) {
          const data = await resp.json();
          if (data.detector_backend) {
            backendPill.innerHTML = `AI: <strong>${data.detector_backend}</strong>`;
          }
        }
      } catch (_) {}
    }, 120);
  }

  selDetectorProfile.addEventListener("change", () => {
    showToast("Đang chuyển mô hình phát hiện...");
    pushSettings();
  });
  chkColorCalib.addEventListener("change", pushSettings);
  chkUseTta.addEventListener("change", pushSettings);
  chkEnhanceLight.addEventListener("change", pushSettings);
  rngFocusRatio.addEventListener("input", () => {
    valFocusRatio.textContent = `${Math.round(parseFloat(rngFocusRatio.value) * 100)}%`;
    pushSettings();
  });
  rngDetConf.addEventListener("input", () => {
    valDetConf.textContent = parseFloat(rngDetConf.value).toFixed(2);
    pushSettings();
  });
  rngHoldSec.addEventListener("input", () => {
    valHoldSec.textContent = `${parseFloat(rngHoldSec.value).toFixed(2)}s`;
    pushSettings();
  });
  rngEmaAlpha.addEventListener("input", () => {
    valEmaAlpha.textContent = parseFloat(rngEmaAlpha.value).toFixed(2);
    pushSettings();
  });
  chkMaskBg.addEventListener("change", pushSettings);
  chkAutoOrient.addEventListener("change", pushSettings);
  chkShowMasks.addEventListener("change", pushSettings);

  btnCaptureSample.addEventListener("click", async () => {
    try {
      const label = sampleLabelSelect.value || null;
      const resp = await fetch("/api/capture_sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label_override: label }),
      });
      const data = await resp.json();
      showToast(data.message || "Đã lưu mẫu.", !data.saved);
    } catch (err) {
      showToast("Lỗi khi lưu mẫu: " + err.message, true);
    }
  });

  btnResetTracking.addEventListener("click", async () => {
    try {
      await fetch("/api/tracking/reset", { method: "POST" });
      showToast("Đã làm mới bộ theo dõi ID & làm mượt.");
    } catch (_) {}
  });

  window.addEventListener("beforeunload", () => {
    stopBrowserCamera();
    stopUploadedVideo();
    if (localWs) {
      try {
        localWs.close();
      } catch (_) {}
    }
  });

  // Boot
  loadSystemInfo();
  refreshBrowserCameras();
})();
