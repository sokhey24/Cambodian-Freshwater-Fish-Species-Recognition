// ---------- Prediction Service ----------
// This module isolates prediction logic so it can be replaced
// by real FastAPI backend calls in a future step.
// Deterministic preview: derives species and confidence from the image bytes
// so the same uploaded image always produces the same preview result.
// This is a preview function only — never a trained-model prediction.
function hashImageData(dataUrl) {
  let hash = 0;
  for (let i = 0; i < dataUrl.length; i++) {
    const char = dataUrl.charCodeAt(i);
    hash = (hash << 5) - hash + char;
    hash = hash & hash;
  }
  return Math.abs(hash);
}

const PredictionService = {
  /**
   * Generate a deterministic preview result for the given image and model.
   * @param {string} imageDataUrl - base64 data URL of the uploaded image
   * @param {string} modelId - selected model id
   * @returns {object} preview result
   */
  predict(imageDataUrl, modelId) {
    const modelNames = {
      yolo26: "YOLO26 Classification",
      yolov8: "YOLOv8 Classification",
      mobilenetv2: "MobileNetV2"
    };
    const hash = hashImageData(imageDataUrl);
    const speciesIndex = hash % SPECIES.length;
    const species = SPECIES[speciesIndex];
    const confidence = ((70 + (hash % 25)) + "." + ((hash * 7) % 10)) + "%";
    return {
      species: species.scientific,
      scientific: species.scientific,
      classId: species.id,
      confidence: confidence,
      model: modelNames[modelId] || "Unknown"
    };
  }
};

// ---------- Sample Prediction History ----------
const SAMPLE_HISTORY = [
  { id: "P001", image: "IMG_001.jpg", species: "Anabas testudineus", scientific: "Anabas testudineus", model: "YOLO26", confidence: "94.2%", time: "2025-01-15 10:32" },
  { id: "P002", image: "IMG_002.jpg", species: "Channa striata", scientific: "Channa striata", model: "MobileNetV2", confidence: "91.7%", time: "2025-01-15 10:28" },
  { id: "P003", image: "IMG_003.jpg", species: "Pangasianodon hypophthalmus", scientific: "Pangasianodon hypophthalmus", model: "YOLOv8", confidence: "88.5%", time: "2025-01-15 10:15" },
  { id: "P004", image: "IMG_004.jpg", species: "Channa micropeltes", scientific: "Channa micropeltes", model: "YOLO26", confidence: "86.3%", time: "2025-01-14 16:45" },
  { id: "P005", image: "IMG_005.jpg", species: "Barbonymus gonionotus", scientific: "Barbonymus gonionotus", model: "MobileNetV2", confidence: "90.1%", time: "2025-01-14 14:20" }
];

// ---------- State ----------
let currentPage = "dashboard";
let selectedModel = "yolo26";
let uploadedImage = null;

// ---------- DOM Ready ----------
document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initSidebar();
  initUpload();
  initModelSelect();
  initPredict();
  initSpeciesSearch();
  renderSpeciesGrid();
  renderDatasetTable();
  renderModelsGrid();
  renderHistoryTable();
  renderSpeciesChart();
});

// ---------- Navigation ----------
function initNavigation() {
  const navItems = document.querySelectorAll(".nav-item");
  navItems.forEach(item => {
    item.addEventListener("click", (e) => {
      e.preventDefault();
      const page = item.getAttribute("data-page");
      navigateTo(page);
    });
  });

  window.addEventListener("hashchange", () => {
    const hash = window.location.hash.replace("#", "") || "dashboard";
    navigateTo(hash);
  });

  const initial = window.location.hash.replace("#", "") || "dashboard";
  navigateTo(initial);
}

function navigateTo(page) {
  const validPages = ["dashboard", "recognition", "species", "dataset", "models", "evaluation", "history", "settings"];
  if (!validPages.includes(page)) page = "dashboard";

  currentPage = page;

  document.querySelectorAll(".nav-item").forEach(item => {
    item.classList.toggle("active", item.getAttribute("data-page") === page);
  });

  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  const target = document.getElementById("page-" + page);
  if (target) target.classList.add("active");

  const titles = {
    dashboard: "Dashboard",
    recognition: "Fish Recognition",
    species: "Species Library",
    dataset: "Dataset Management",
    models: "Model Comparison",
    evaluation: "Evaluation",
    history: "Prediction History",
    settings: "Settings"
  };
  const titleEl = document.getElementById("pageTitle");
  if (titleEl) titleEl.textContent = titles[page] || "Dashboard";

  closeSidebar();

  if (window.location.hash !== "#" + page) {
    history.replaceState(null, null, "#" + page);
  }
}

// ---------- Sidebar ----------
function initSidebar() {
  const toggle = document.getElementById("sidebarToggle");
  const mobileBtn = document.getElementById("mobileMenuBtn");
  const sidebar = document.getElementById("sidebar");

  if (toggle) {
    toggle.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      toggleOverlay(sidebar.classList.contains("open"));
    });
  }
  if (mobileBtn) {
    mobileBtn.addEventListener("click", () => {
      sidebar.classList.add("open");
      toggleOverlay(true);
    });
  }
}

function toggleOverlay(show) {
  let overlay = document.querySelector(".sidebar-overlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.className = "sidebar-overlay";
    document.body.appendChild(overlay);
    overlay.addEventListener("click", closeSidebar);
  }
  overlay.classList.toggle("active", show);
}

function closeSidebar() {
  const sidebar = document.getElementById("sidebar");
  if (sidebar) sidebar.classList.remove("open");
  const overlay = document.querySelector(".sidebar-overlay");
  if (overlay) overlay.classList.remove("active");
}

// ---------- Upload ----------
function initUpload() {
  const zone = document.getElementById("uploadZone");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const clearBtn = document.getElementById("clearImageBtn");

  if (browseBtn) {
    browseBtn.addEventListener("click", () => fileInput.click());
  }
  if (zone) {
    zone.addEventListener("click", (e) => {
      if (e.target === zone || e.target.closest(".upload-content")) {
        fileInput.click();
      }
    });
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    });
    zone.addEventListener("dragleave", () => {
      zone.classList.remove("dragover");
    });
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      const files = e.dataTransfer.files;
      if (files.length > 0) handleFile(files[0]);
    });
  }
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
    });
  }
  if (clearBtn) {
    clearBtn.addEventListener("click", clearImage);
  }
}

function handleFile(file) {
  const validTypes = ["image/jpeg", "image/png", "image/jpg"];
  const maxSize = 10 * 1024 * 1024;

  if (!validTypes.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png)$/i)) {
    showValidation("Invalid file type. Please upload .jpg, .jpeg, or .png", "error");
    return;
  }
  if (file.size > maxSize) {
    showValidation("File too large. Maximum size is 10 MB.", "error");
    return;
  }

  const reader = new FileReader();
  reader.onload = (e) => {
    uploadedImage = e.target.result;
    const preview = document.getElementById("uploadPreview");
    const content = document.getElementById("uploadContent");
    const img = document.getElementById("previewImage");
    img.src = uploadedImage;
    content.hidden = true;
    preview.hidden = false;
    const predictBtn = document.getElementById("predictBtn");
    if (predictBtn) predictBtn.disabled = false;
    showValidation("Image loaded successfully.", "success");
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  uploadedImage = null;
  const preview = document.getElementById("uploadPreview");
  const content = document.getElementById("uploadContent");
  const img = document.getElementById("previewImage");
  const fileInput = document.getElementById("fileInput");
  if (preview) preview.hidden = true;
  if (content) content.hidden = false;
  if (img) img.src = "";
  if (fileInput) fileInput.value = "";
  const predictBtn = document.getElementById("predictBtn");
  if (predictBtn) predictBtn.disabled = true;
  const result = document.getElementById("predictionResult");
  if (result) result.hidden = true;
  showValidation("", "");
}

function showValidation(msg, type) {
  const el = document.getElementById("validationMsg");
  if (!el) return;
  el.textContent = msg;
  el.className = "validation-msg" + (type ? " " + type : "");
}

// ---------- Model Select ----------
function initModelSelect() {
  const select = document.getElementById("modelSelect");
  if (select) {
    select.addEventListener("change", () => {
      selectedModel = select.value;
    });
  }
}

// ---------- Predict ----------
function initPredict() {
  const btn = document.getElementById("predictBtn");
  if (btn) {
    btn.addEventListener("click", runPrediction);
  }
}

function runPrediction() {
  if (!uploadedImage) return;

  const result = PredictionService.predict(uploadedImage, selectedModel);

  document.getElementById("resultSpecies").textContent = result.species;
  document.getElementById("resultScientific").textContent = result.scientific;
  document.getElementById("resultClassId").textContent = result.classId;
  document.getElementById("resultConfidence").textContent = result.confidence;
  document.getElementById("resultModel").textContent = result.model;

  const resultPanel = document.getElementById("predictionResult");
  if (resultPanel) resultPanel.hidden = false;
}

// ---------- Species Search ----------
function initSpeciesSearch() {
  const search = document.getElementById("speciesSearch");
  if (search) {
    search.addEventListener("input", () => {
      renderSpeciesGrid(search.value.toLowerCase().trim());
    });
  }
}

// ---------- Render Species Grid ----------
function renderSpeciesGrid(filter = "") {
  const grid = document.getElementById("speciesGrid");
  if (!grid) return;

  const filtered = SPECIES.filter(s =>
    s.scientific.toLowerCase().includes(filter) ||
    s.name.toLowerCase().includes(filter) ||
    String(s.id).includes(filter)
  );

  grid.innerHTML = filtered.map(s => `
    <div class="species-card">
      <div class="species-img-placeholder">
        <span>Image placeholder — not yet collected</span>
      </div>
      <div class="species-info">
        <div class="species-name">${s.scientific}</div>
        <div class="species-id">Class ID: ${s.id} | Folder: ${s.folder}</div>
        <div class="species-meta">
          <span><strong>Order / Family:</strong> ${s.taxonomy}</span>
          <span><strong>Khmer Name:</strong> <span class="khmer-unverified">មិនទាន់មានការផ្ទែផ្ទាត់ (unverified)</span></span>
          <span><strong>Status:</strong> Pending data collection</span>
        </div>
      </div>
    </div>
  `).join("");

  if (filtered.length === 0) {
    grid.innerHTML = '<p style="color:var(--text-muted);grid-column:1/-1;text-align:center;padding:40px;">No species match your search.</p>';
  }
}

// ---------- Render Dataset Table ----------
function renderDatasetTable() {
  const tbody = document.getElementById("datasetTableBody");
  if (!tbody) return;
  tbody.innerHTML = SPECIES.map(s => `
    <tr>
      <td>${s.id}</td>
      <td><em>${s.scientific}</em></td>
      <td><code>${s.folder}</code></td>
      <td>0</td>
      <td><span class="model-status-badge">Pending</span></td>
    </tr>
  `).join("");
}

// ---------- Render Models Grid ----------
function renderModelsGrid() {
  const grid = document.getElementById("modelsGrid");
  if (!grid) return;
  grid.innerHTML = MODELS.map(m => `
    <div class="model-card">
      <h3>${m.name}</h3>
      <span class="model-status-badge">${m.status}</span>
      <div class="model-metrics">
        <div class="metric-row"><span class="metric-label">Training Status</span><span class="metric-value na">${m.status}</span></div>
        <div class="metric-row"><span class="metric-label">Evaluation</span><span class="metric-value na">Not available</span></div>
        <div class="metric-row"><span class="metric-label">Accuracy</span><span class="metric-value na">${m.accuracy}</span></div>
        <div class="metric-row"><span class="metric-label">Precision</span><span class="metric-value na">${m.precision}</span></div>
        <div class="metric-row"><span class="metric-label">Recall</span><span class="metric-value na">${m.recall}</span></div>
        <div class="metric-row"><span class="metric-label">F1-Score</span><span class="metric-value na">${m.f1}</span></div>
      </div>
    </div>
  `).join("");
}

// ---------- Render History Table ----------
function renderHistoryTable() {
  const tbody = document.getElementById("historyTableBody");
  if (!tbody) return;
  tbody.innerHTML = SAMPLE_HISTORY.map(h => `
    <tr>
      <td>${h.id}</td>
      <td><span class="img-placeholder">${h.image}</span></td>
      <td>${h.species}</td>
      <td><em>${h.scientific}</em></td>
      <td>${h.model}</td>
      <td>${h.confidence}</td>
      <td>${h.time}</td>
    </tr>
  `).join("");
}

// ---------- Species Chart (Canvas) ----------
function renderSpeciesChart() {
  const canvas = document.getElementById("speciesChart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  const labels = SPECIES.map(s => s.scientific.split(" ")[1] || s.scientific);
  const values = [0, 0, 0, 0, 0];
  const colors = ["#2563eb", "#7c3aed", "#16a34a", "#ea580c", "#0891b2"];

  ctx.clearRect(0, 0, w, h);

  const barWidth = 50;
  const gap = 20;
  const startX = 30;
  const maxVal = 10;
  const chartH = h - 60;

  values.forEach((v, i) => {
    const x = startX + i * (barWidth + gap);
    const barH = (v / maxVal) * chartH;
    const y = h - 40 - barH;
    ctx.fillStyle = colors[i];
    ctx.fillRect(x, y, barWidth, barH || 2);
    ctx.fillStyle = "#64748b";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(labels[i], x + barWidth / 2, h - 20);
  });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "12px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("No data collected yet", w / 2, 20);
}

// ---------- Species Data ----------
const SPECIES = [
  { id: 0, name: "anabas_testudineus", scientific: "Anabas testudineus", khmer: null, folder: "anabas_testudineus", taxonomy: "Anabantiformes / Anabantidae" },
  { id: 1, name: "barbonymus_gonionotus", scientific: "Barbonymus gonionotus", khmer: null, folder: "barbonymus_gonionotus", taxonomy: "Cypriniformes / Cyprinidae" },
  { id: 2, name: "channa_micropeltes", scientific: "Channa micropeltes", khmer: null, folder: "channa_micropeltes", taxonomy: "Anabantiformes / Channidae" },
  { id: 3, name: "channa_striata", scientific: "Channa striata", khmer: null, folder: "channa_striata", taxonomy: "Anabantiformes / Channidae" },
  { id: 4, name: "pangasianodon_hypophthalmus", scientific: "Pangasianodon hypophthalmus", khmer: null, folder: "pangasianodon_hypophthalmus", taxonomy: "Siluriformes / Pangasiidae" }
];

const MODELS = [
  { id: "yolo26", name: "YOLO26 Classification", status: "Not started", accuracy: "N/A", precision: "N/A", recall: "N/A", f1: "N/A" },
  { id: "yolov8", name: "YOLOv8 Classification", status: "Not started", accuracy: "N/A", precision: "N/A", recall: "N/A", f1: "N/A" },
  { id: "mobilenetv2", name: "MobileNetV2", status: "Not started", accuracy: "N/A", precision: "N/A", recall: "N/A", f1: "N/A" }
];
