(() => {
  "use strict";

  const pageTitleKeys = {
    home: "nav.home",
    recognition: "nav.recognition",
    species: "nav.species",
    models: "nav.models",
    dashboard: "nav.dashboard",
    studio: "nav.studio"
  };
  const modelNameKeys = {
    mobilenetv2: "models.modelMobileNet",
    yolov8: "models.modelYoloV8",
    yolo26: "models.modelYolo26"
  };
  const modelStatusKeys = {
    loaded: "models.statusLoaded",
    available: "models.statusAvailable",
    not_trained: "models.statusNotTrained",
    error: "models.statusError"
  };
  const state = {
    page: "home",
    species: null,
    speciesError: false,
    selectedSpecies: null,
    models: null,
    modelsError: false,
    comparison: null,
    comparisonError: false,
    dashboard: null,
    dashboardError: false,
    health: null,
    healthChecked: false,
    selectedFile: null,
    previewUrl: null,
    selectedModel: "",
    prediction: null,
    predicting: false,
    search: "",
    messages: {},
    toast: null,
    toastTimer: null
  };

  function element(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function t(key, values) {
    return window.FishI18n.t(key, values);
  }

  function modelName(modelId) {
    return t(modelNameKeys[modelId] || "common.notAvailable");
  }

  function initialize() {
    bindNavigation();
    bindSidebar();
    bindUpload();
    bindPrediction();
    bindSearch();
    bindRefresh();
    bindLanguageSelector();
    bindSpeciesDetails();
    document.addEventListener("fishai:languagechange", renderLocalizedState);
    state.page = pageFromHash();
    showPage(state.page, false);
    renderAll();
    refreshData();
    window.FishTraining.initialize();
  }

  function pageFromHash() {
    const candidate = window.location.hash.slice(1);
    return Object.prototype.hasOwnProperty.call(pageTitleKeys, candidate)
      ? candidate
      : "home";
  }

  function bindNavigation() {
    document.querySelectorAll(".nav-item").forEach(link => {
      link.addEventListener("click", closeSidebar);
    });
    document.querySelectorAll("[href^='#']").forEach(link => {
      link.addEventListener("click", event => {
        const page = link.getAttribute("href").slice(1);
        if (Object.prototype.hasOwnProperty.call(pageTitleKeys, page)) {
          event.preventDefault();
          navigateTo(page);
        }
      });
    });
    window.addEventListener("hashchange", () => {
      showPage(pageFromHash(), false);
    });
  }

  function navigateTo(page) {
    if (!Object.prototype.hasOwnProperty.call(pageTitleKeys, page)) return;
    if (window.location.hash !== `#${page}`) {
      window.location.hash = page;
    } else {
      showPage(page, false);
    }
  }

  function showPage(page, updateHash) {
    if (state.page !== page) closeSpeciesDialog();
    state.page = page;
    document.querySelectorAll(".page").forEach(section => {
      const active = section.id === `page-${page}`;
      section.hidden = !active;
      section.classList.toggle("active", active);
    });
    document.querySelectorAll(".nav-item").forEach(link => {
      const active = link.dataset.page === page;
      link.classList.toggle("active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    const title = element("pageTitle");
    if (title) title.textContent = t(pageTitleKeys[page] || "nav.home");
    closeSidebar();
    if (updateHash && window.location.hash !== `#${page}`) {
      window.history.replaceState(null, "", `#${page}`);
    }
  }

  function bindSidebar() {
    const sidebar = element("sidebar");
    const overlay = element("sidebarOverlay");
    const openButton = element("mobileMenuBtn");
    const closeButton = element("sidebarToggle");
    const setOpen = open => {
      if (sidebar) sidebar.classList.toggle("open", open);
      if (overlay) {
        overlay.hidden = !open;
        overlay.classList.toggle("active", open);
      }
      if (openButton) openButton.setAttribute("aria-expanded", String(open));
    };
    if (openButton) openButton.addEventListener("click", () => setOpen(true));
    if (closeButton) closeButton.addEventListener("click", () => setOpen(false));
    if (overlay) overlay.addEventListener("click", () => setOpen(false));
    document.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        setOpen(false);
        closeSpeciesDialog();
      }
    });
  }

  function closeSidebar() {
    const sidebar = element("sidebar");
    const overlay = element("sidebarOverlay");
    const openButton = element("mobileMenuBtn");
    if (sidebar) sidebar.classList.remove("open");
    if (overlay) {
      overlay.hidden = true;
      overlay.classList.remove("active");
    }
    if (openButton) openButton.setAttribute("aria-expanded", "false");
  }

  function bindUpload() {
    const zone = element("uploadZone");
    const input = element("fileInput");
    const browse = element("browseButton");
    const clear = element("clearImageButton");
    if (!zone || !input) return;

    zone.addEventListener("click", event => {
      if (event.target.closest("button")) return;
      input.click();
    });
    zone.addEventListener("keydown", event => {
      if (event.target !== zone || (event.key !== "Enter" && event.key !== " ")) return;
      event.preventDefault();
      input.click();
    });
    zone.setAttribute("role", "button");
    zone.setAttribute("tabindex", "0");
    if (browse) browse.addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) handleFile(input.files[0]);
    });
    if (clear) clear.addEventListener("click", clearSelectedFile);
    zone.addEventListener("dragover", event => {
      event.preventDefault();
      zone.classList.add("dragover");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", event => {
      event.preventDefault();
      zone.classList.remove("dragover");
      if (event.dataTransfer?.files?.[0]) handleFile(event.dataTransfer.files[0]);
    });
  }

  function handleFile(file) {
    const validExtension = /\.(jpe?g|png)$/i.test(file.name);
    const validMime = ["image/jpeg", "image/jpg", "image/png"].includes(file.type);
    if (!(validExtension && (!file.type || validMime))) {
      setMessage("recognitionMessage", "recognition.invalidFile", "error");
      showToast("error", "recognition.invalidFile");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setMessage("recognitionMessage", "recognition.fileTooLarge", "error");
      showToast("error", "recognition.fileTooLarge");
      return;
    }

    releasePreviewUrl();
    state.selectedFile = file;
    state.previewUrl = URL.createObjectURL(file);
    state.prediction = null;
    const preview = element("previewImage");
    if (preview) preview.src = state.previewUrl;
    const filename = element("selectedFileName");
    if (filename) filename.textContent = file.name;
    const uploadContent = element("uploadContent");
    const uploadPreview = element("uploadPreview");
    if (uploadContent) uploadContent.hidden = true;
    if (uploadPreview) uploadPreview.hidden = false;
    const result = element("predictionResult");
    if (result) result.hidden = true;
    setMessage("recognitionMessage", "recognition.imageSelected", "success");
    updatePredictControls();
  }

  function clearSelectedFile() {
    releasePreviewUrl();
    state.selectedFile = null;
    state.prediction = null;
    const input = element("fileInput");
    if (input) input.value = "";
    const preview = element("previewImage");
    if (preview) preview.removeAttribute("src");
    const filename = element("selectedFileName");
    if (filename) filename.textContent = "";
    const uploadContent = element("uploadContent");
    const uploadPreview = element("uploadPreview");
    if (uploadContent) uploadContent.hidden = false;
    if (uploadPreview) uploadPreview.hidden = true;
    const result = element("predictionResult");
    if (result) result.hidden = true;
    clearMessage("recognitionMessage");
    updatePredictControls();
  }

  function releasePreviewUrl() {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }

  function bindPrediction() {
    const button = element("predictButton");
    const modelSelect = element("modelSelect");
    if (button) button.addEventListener("click", runPrediction);
    if (modelSelect) {
      modelSelect.addEventListener("change", () => {
        state.selectedModel = modelSelect.value;
        state.prediction = null;
        const result = element("predictionResult");
        if (result) result.hidden = true;
        updatePredictControls();
      });
    }
  }

  async function runPrediction() {
    if (!state.selectedFile) {
      setMessage("recognitionMessage", "recognition.invalidFile", "error");
      return;
    }
    if (!state.selectedModel || state.predicting) return;

    state.predicting = true;
    state.prediction = null;
    clearMessage("recognitionMessage");
    updatePredictControls();
    try {
      const topK = Number(element("topKSelect")?.value || 5);
      state.prediction = await window.FishAPI.predict(
        state.selectedFile,
        state.selectedModel,
        topK
      );
      renderPrediction();
      if (state.prediction.sheets_logging === "partial" ||
          state.prediction.sheets_logging === "failed") {
        showToast("error", "recognition.loggingPartial");
      } else {
        showToast("success", "recognition.predictionSucceeded");
      }
    } catch (error) {
      const messageKey = predictionErrorKey(error);
      setMessage("recognitionMessage", messageKey, "error");
      showToast("error", messageKey);
    } finally {
      state.predicting = false;
      updatePredictControls();
    }
  }

  function predictionErrorKey(error) {
    if (error?.status === 503) return "recognition.modelUnavailable";
    if (error?.status === 413) return "recognition.fileTooLargeServer";
    if (error?.status === 400) return "recognition.badRequest";
    if (error?.status === 422) return "recognition.invalidRequest";
    if (!error?.status || error.status >= 500) {
      return error?.status === 0 ? "recognition.offline" : "recognition.serverFailure";
    }
    return "recognition.unexpectedError";
  }

  function updatePredictControls() {
    const button = element("predictButton");
    const spinner = element("predictSpinner");
    const text = element("predictButtonText");
    const loading = element("predictionLoading");
    if (button) {
      button.disabled = state.predicting || !state.selectedFile || !state.selectedModel;
      button.setAttribute("aria-busy", String(state.predicting));
    }
    if (spinner) spinner.hidden = !state.predicting;
    if (text) text.textContent = t("recognition.predict");
    if (loading) loading.hidden = !state.predicting;
  }

  function renderPrediction() {
    const result = element("predictionResult");
    const prediction = state.prediction;
    if (!result || !prediction || !Array.isArray(prediction.predictions)) {
      if (result) result.hidden = true;
      return;
    }
    result.hidden = false;
    const first = prediction.predictions[0];
    const matchingSpecies = Array.isArray(state.species)
      ? state.species.find(species => String(species.class_id) === String(first?.class_id))
      : null;
    const predictionKhmerName = typeof first?.khmer_name === "string"
      ? first.khmer_name.trim()
      : "";
    const fallbackKhmerName = typeof matchingSpecies?.khmer_name === "string"
      ? matchingSpecies.khmer_name.trim()
      : "";
    element("resultKhmerName").textContent =
      predictionKhmerName || fallbackKhmerName || t("common.notAvailable");
    element("resultScientific").textContent = first?.scientific_name || t("common.notAvailable");
    element("resultClassName").textContent = first?.class_name || "";
    element("resultModel").textContent = modelName(prediction.model_id);
    const confidenceList = element("confidenceList");
    if (confidenceList) {
      confidenceList.innerHTML = prediction.predictions.map((item, index) => {
        const percent = toPercent(item.confidence);
        const scientificName = item.scientific_name || item.class_name || "";
        const label = item.khmer_name
          ? `${index + 1}. ${item.khmer_name} — ${scientificName}`
          : `${index + 1}. ${scientificName}`;
        return `
          <div class="confidence-item">
            <div class="confidence-heading">
              <span class="confidence-name">${escapeHtml(label)}</span>
              <span class="confidence-value">${percent.toFixed(1)}%</span>
            </div>
            <div class="confidence-track" role="progressbar"
              aria-label="${escapeHtml(t("recognition.confidence"))}: ${escapeHtml(label)}"
              aria-valuemin="0" aria-valuemax="100" aria-valuenow="${percent}">
              <span class="confidence-fill" style="width:${percent}%"></span>
            </div>
          </div>`;
      }).join("");
    }
  }

  function toPercent(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return 0;
    return Math.max(0, Math.min(100, numeric * 100));
  }

  function bindSearch() {
    const search = element("speciesSearch");
    if (!search) return;
    search.addEventListener("input", () => {
      state.search = search.value.trim().toLocaleLowerCase();
      renderSpecies();
    });
  }

  function bindRefresh() {
    const button = element("refreshButton");
    if (button) button.addEventListener("click", refreshData);
  }

  function bindLanguageSelector() {
    const selector = element("languageSelect");
    if (selector) {
      selector.addEventListener("change", () => {
        window.FishI18n.setLanguage(selector.value);
      });
    }
  }

  function bindSpeciesDetails() {
    const grid = element("speciesGrid");
    if (grid) {
      grid.addEventListener("click", event => {
        const uploadButton = event.target.closest("[data-upload-species-image]");
        if (uploadButton) {
          const input = element(
            `speciesImageInput-${uploadButton.dataset.uploadSpeciesImage}`
          );
          if (input) input.click();
          return;
        }
        const button = event.target.closest("[data-species-id]");
        if (button) loadSpeciesDetails(button.dataset.speciesId);
      });
      grid.addEventListener("change", async event => {
        const input = event.target.closest("[data-species-image-input]");
        const image = input?.files?.[0];
        if (!input || !image) return;

        const speciesId = input.dataset.speciesImageInput;
        try {
          const saved = await window.FishAPI.uploadSpeciesImage(speciesId, image);
          state.species = (state.species || []).map(species =>
            String(species.class_id) === speciesId
              ? { ...species, image_url: saved.image_url }
              : species
          );
          renderSpecies();
          showToast("success", "species.imageUploadSucceeded");
        } catch {
          showToast("error", "species.imageUploadFailed");
        } finally {
          input.value = "";
        }
      });
    }
    const closeButton = element("closeSpeciesDialog");
    if (closeButton) closeButton.addEventListener("click", closeSpeciesDialog);
    const dialog = element("speciesDialog");
    if (dialog) {
      dialog.addEventListener("click", event => {
        if (event.target === dialog) closeSpeciesDialog();
      });
    }
  }

  async function loadSpeciesDetails(speciesId) {
    try {
      state.selectedSpecies = await window.FishAPI.getSpeciesDetail(speciesId);
      renderSpeciesDetails();
      const dialog = element("speciesDialog");
      if (dialog && !dialog.open) dialog.showModal();
    } catch {
      showToast("error", "species.detailUnavailable");
    }
  }

  function closeSpeciesDialog() {
    const dialog = element("speciesDialog");
    if (dialog?.open) dialog.close();
  }

  async function refreshData() {
    const button = element("refreshButton");
    if (button) button.disabled = true;
    const requests = [
      ["health", window.FishAPI.getHealth],
      ["species", window.FishAPI.getSpecies],
      ["models", window.FishAPI.getModels],
      ["comparison", window.FishAPI.getModelComparison],
      ["dashboard", window.FishAPI.getDashboardStatistics]
    ];
    const results = await Promise.allSettled(
      requests.map(([, request]) => request())
    );
    results.forEach((result, index) => {
      const key = requests[index][0];
      if (result.status === "fulfilled") {
        if (key === "health") state.health = result.value;
        if (key === "species") {
          state.species = Array.isArray(result.value) ? result.value : [];
          state.speciesError = false;
        }
        if (key === "models") {
          state.models = Array.isArray(result.value) ? result.value : [];
          state.modelsError = false;
        }
        if (key === "comparison") {
          state.comparison = result.value;
          state.comparisonError = false;
        }
        if (key === "dashboard") {
          state.dashboard = result.value;
          state.dashboardError = false;
        }
      } else {
        if (key === "health") state.health = null;
        if (key === "species") state.speciesError = true;
        if (key === "models") state.modelsError = true;
        if (key === "comparison") state.comparisonError = true;
        if (key === "dashboard") state.dashboardError = true;
      }
    });
    state.healthChecked = true;
    if (state.models) {
      const selectedStillExists = state.models.some(
        model => model.id === state.selectedModel
      );
      if (!selectedStillExists) {
        state.selectedModel = state.models.find(model => model.id === "mobilenetv2")?.id
          || state.models[0]?.id
          || "";
      }
    }
    if (button) button.disabled = false;
    renderAll();
    if (!state.speciesError && Array.isArray(state.species)) {
      window.FishTraining?.setSpecies(state.species);
    }
  }

  function renderAll() {
    renderBackendStatus();
    renderHome();
    renderModelOptions();
    renderSpecies();
    renderModels();
    renderDashboard();
    renderPrediction();
    renderMessages();
    renderToast();
    renderSpeciesDetails();
    showPage(state.page, !window.location.hash);
    updatePredictControls();
  }

  function renderLocalizedState() {
    showPage(state.page, false);
    renderAll();
  }

  function renderBackendStatus() {
    const online = state.health?.status === "ok";
    const statusText = t(
      online ? "backend.online" : state.healthChecked ? "backend.offline" : "backend.checking"
    );
    const sidebarText = element("sidebarStatusText");
    const sidebarDot = element("sidebarStatusDot");
    const topStatus = element("topBackendStatus");
    if (sidebarText) sidebarText.textContent = statusText;
    if (sidebarDot) {
      sidebarDot.classList.toggle("online", online);
      sidebarDot.classList.toggle("offline", state.healthChecked && !online);
      sidebarDot.classList.toggle("checking", !state.healthChecked);
    }
    if (topStatus) {
      topStatus.textContent = statusText;
      topStatus.classList.toggle("online", online);
    }
  }

  function renderHome() {
    setValue("homeSpeciesCount", state.species?.length);
    setValue("homePredictionCount", state.dashboard?.total_predictions);
    setValue("homeModelCount", state.models?.length);
    setValue(
      "homeSystemStatus",
      state.healthChecked
        ? t(state.health?.status === "ok" ? "backend.online" : "backend.offline")
        : t("backend.checking")
    );
    const counts = state.dashboard?.predictions_by_species;
    renderDistribution(
      "homeSpeciesDistribution",
      counts,
      name => name,
      state.dashboardError
    );
  }

  function renderModelOptions() {
    const select = element("modelSelect");
    if (!select) return;
    const selected = state.selectedModel;
    if (!state.models) {
      select.innerHTML = `<option value="">${escapeHtml(t("common.notAvailable"))}</option>`;
      select.disabled = true;
      return;
    }
    select.disabled = state.models.length === 0;
    if (state.models.length === 0) {
      select.innerHTML = `<option value="">${escapeHtml(t("models.noModels"))}</option>`;
      return;
    }
    select.innerHTML = state.models.map(model => `
      <option value="${escapeHtml(model.id)}" ${model.id === selected ? "selected" : ""}>
        ${escapeHtml(modelName(model.id))}
      </option>`).join("");
  }

  function renderSpecies() {
    const grid = element("speciesGrid");
    const message = element("speciesMessage");
    if (!grid || !message) return;
    message.hidden = !state.speciesError;
    message.textContent = state.speciesError ? t("species.unavailable") : "";
    if (!state.species) {
      grid.innerHTML = `<p class="empty-state">${escapeHtml(t(state.speciesError ? "species.unavailable" : "common.loading"))}</p>`;
      return;
    }
    const filtered = state.species.filter(species => {
      const searchable = [
        species.scientific_name,
        species.class_name,
        species.class_id
      ].join(" ").toLocaleLowerCase();
      return searchable.includes(state.search);
    });
    if (filtered.length === 0) {
      grid.innerHTML = `<p class="empty-state">${escapeHtml(t("species.empty"))}</p>`;
      return;
    }
    grid.innerHTML = filtered.map(species => {
      const khmerName = species.khmer_name || t("species.notVerified");
      const taxonomy = species.taxonomy || {};
      const imageContent = species.image_url
        ? `<img class="species-card-image"
            src="${escapeHtml(window.FishAPI.getSpeciesImageUrl(species.class_id))}"
            alt="${escapeHtml(species.scientific_name)}" loading="lazy">`
        : `<div class="species-card-mark" aria-hidden="true">◉</div>`;
      const uploadLabel = species.image_url
        ? t("species.changeImage")
        : t("species.uploadImage");
      return `
        <article class="species-card">
          <div class="species-card-visual">
            ${imageContent}
            <button class="btn btn-ghost btn-small species-image-upload" type="button"
              data-upload-species-image="${escapeHtml(species.class_id)}"
              aria-label="${escapeHtml(uploadLabel)}">${escapeHtml(uploadLabel)}</button>
            <input id="speciesImageInput-${escapeHtml(species.class_id)}"
              data-species-image-input="${escapeHtml(species.class_id)}"
              type="file" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" hidden>
          </div>
          <div class="species-info">
            <p class="species-id">${escapeHtml(t("species.classId"))}: ${escapeHtml(species.class_id)}</p>
            <h3 class="species-name"><i>${escapeHtml(species.scientific_name)}</i></h3>
            <p class="species-class-name">${escapeHtml(species.class_name)}</p>
            <p class="species-khmer"><span>${escapeHtml(t("species.khmerName"))}:</span> ${escapeHtml(khmerName)}</p>
            <button class="btn btn-ghost btn-small" type="button"
              data-species-id="${escapeHtml(species.class_id)}">${escapeHtml(t("common.details"))}</button>
          </div>
        </article>`;
    }).join("");
  }

  function renderSpeciesDetails() {
    const species = state.selectedSpecies;
    if (!species) return;
    const title = element("speciesDialogTitle");
    const body = element("speciesDialogBody");
    if (title) title.textContent = species.scientific_name || t("species.detailTitle");
    if (!body) return;
    const taxonomy = species.taxonomy || {};
    const fields = [
      ["species.classId", species.class_id],
      ["species.className", species.class_name],
      ["species.scientificName", species.scientific_name],
      ["species.khmerName", species.khmer_name || t("species.notVerified")],
      ["species.order", taxonomy.order],
      ["species.family", taxonomy.family],
      ["species.genus", taxonomy.genus]
    ];
    body.innerHTML = fields.map(([label, value]) => `
      <div class="detail-row">
        <span>${escapeHtml(t(label))}</span>
        <strong>${escapeHtml(
          value === null || value === undefined || value === ""
            ? t("common.notAvailable")
            : value
        )}</strong>
      </div>`).join("");
  }

  function renderModels() {
    const grid = element("modelsGrid");
    const message = element("modelsMessage");
    if (!grid || !message) return;
    message.hidden = !state.modelsError;
    message.textContent = state.modelsError ? t("models.unavailable") : "";
    if (!state.models) {
      grid.innerHTML = `<p class="empty-state">${escapeHtml(t(state.modelsError ? "models.unavailable" : "common.loading"))}</p>`;
      return;
    }
    if (state.models.length === 0) {
      grid.innerHTML = `<p class="empty-state">${escapeHtml(t("models.noModels"))}</p>`;
      return;
    }
    const metrics = state.comparison?.models || [];
    grid.innerHTML = state.models.map(model => {
      const row = metrics.find(item => item.model_id === model.id);
      const statusKey = modelStatusKeys[model.status] || "models.statusError";
      const fields = [
        ["models.accuracy", formatPercent(row?.accuracy)],
        ["models.precision", formatPercent(row?.precision)],
        ["models.recall", formatPercent(row?.recall)],
        ["models.f1", formatPercent(row?.f1_score)],
        ["models.latency", formatLatency(row?.inference_latency_ms_per_image)],
        ["models.testSamples", formatCount(row?.test_samples)]
      ];
      const checkpoint = model.checkpoint
        ? model.checkpoint.split(/[\\/]/).pop()
        : t("common.notAvailable");
      return `
        <article class="model-card">
          <div class="model-card-heading">
            <h3>${escapeHtml(modelName(model.id))}</h3>
            <span class="model-status-badge status-${escapeHtml(model.status)}">${escapeHtml(t(statusKey))}</span>
          </div>
          <div class="model-meta">
            <p><span>${escapeHtml(t("models.checkpoint"))}</span><strong>${escapeHtml(checkpoint)}</strong></p>
            <p><span>${escapeHtml(t("models.device"))}</span><strong>${escapeHtml(model.device || t("common.notAvailable"))}</strong></p>
          </div>
          <h4 class="model-metrics-title">${escapeHtml(t("models.metrics"))}</h4>
          ${row ? `<dl class="model-metrics">${fields.map(([label, value]) => `
            <div class="metric-row"><dt>${escapeHtml(t(label))}</dt><dd>${escapeHtml(value)}</dd></div>
          `).join("")}</dl>` : `<p class="empty-state compact">${escapeHtml(t("models.evaluationUnavailable"))}</p>`}
        </article>`;
    }).join("");
  }

  function renderDashboard() {
    const total = state.dashboard?.total_predictions;
    setValue("dashboardTotalPredictions", total);
    setValue("dashboardSpeciesCount", state.species?.length);
    setValue("dashboardLoadedModels", state.health?.models_loaded);
    const source = state.dashboard?.source;
    const sourceKey = source === "google_sheets"
      ? "dashboard.sourceGoogle"
      : source === "excel_fallback"
        ? "dashboard.sourceLocal"
        : "dashboard.sourceUnknown";
    setValue("dashboardSource", source ? t(sourceKey) : "—");
    renderDistribution(
      "dashboardSpeciesDistribution",
      state.dashboard?.predictions_by_species,
      value => value,
      state.dashboardError
    );
    renderDistribution(
      "dashboardModelDistribution",
      state.dashboard?.predictions_by_model,
      modelName,
      state.dashboardError
    );
  }

  function renderDistribution(
    containerId,
    counts,
    nameFormatter = value => value,
    unavailable = false
  ) {
    const container = element(containerId);
    if (!container) return;
    if (!counts || Object.keys(counts).length === 0) {
      const key = unavailable ? "dashboard.unavailable" : "dashboard.emptyDistribution";
      container.innerHTML = `<p class="empty-state">${escapeHtml(t(key))}</p>`;
      return;
    }
    const rows = Object.entries(counts)
      .map(([name, count]) => [name, Number(count)])
      .filter(([, count]) => Number.isFinite(count) && count >= 0)
      .sort((left, right) => right[1] - left[1]);
    const max = Math.max(...rows.map(([, count]) => count), 0);
    if (rows.length === 0 || max === 0) {
      container.innerHTML = `<p class="empty-state">${escapeHtml(t("dashboard.emptyDistribution"))}</p>`;
      return;
    }
    container.innerHTML = rows.map(([name, count]) => {
      const width = max > 0 ? (count / max) * 100 : 0;
      return `
        <div class="distribution-item">
          <div class="distribution-heading">
            <span>${escapeHtml(nameFormatter(name))}</span><strong>${escapeHtml(count)}</strong>
          </div>
          <div class="distribution-track" aria-hidden="true">
            <span style="width:${width}%"></span>
          </div>
        </div>`;
    }).join("");
  }

  function formatPercent(value) {
    const numeric = Number(value);
    return value === null || value === undefined || !Number.isFinite(numeric)
      ? t("common.notAvailable")
      : `${(numeric * 100).toFixed(1)}%`;
  }

  function formatLatency(value) {
    const numeric = Number(value);
    return value === null || value === undefined || !Number.isFinite(numeric)
      ? t("common.notAvailable")
      : t("models.milliseconds", { value: numeric.toFixed(2) });
  }

  function formatCount(value) {
    const numeric = Number(value);
    return value === null || value === undefined || !Number.isFinite(numeric)
      ? t("common.notAvailable")
      : new Intl.NumberFormat(window.FishI18n.getLanguage()).format(numeric);
  }

  function setValue(id, value) {
    const target = element(id);
    if (!target) return;
    target.textContent = value === null || value === undefined
      ? "—"
      : String(value);
  }

  function setMessage(id, key, type) {
    state.messages[id] = { key, type };
    renderMessage(id);
  }

  function clearMessage(id) {
    delete state.messages[id];
    renderMessage(id);
  }

  function renderMessage(id) {
    const target = element(id);
    if (!target) return;
    const message = state.messages[id];
    target.hidden = !message;
    target.textContent = message ? t(message.key) : "";
    target.classList.toggle("error", message?.type === "error");
    target.classList.toggle("success", message?.type === "success");
  }

  function renderMessages() {
    Object.keys(state.messages).forEach(renderMessage);
  }

  function showToast(type, key) {
    state.toast = { type, key };
    if (state.toastTimer) window.clearTimeout(state.toastTimer);
    renderToast();
    state.toastTimer = window.setTimeout(() => {
      state.toast = null;
      renderToast();
    }, 5000);
  }

  function renderToast() {
    const region = element("toastRegion");
    if (!region) return;
    if (!state.toast) {
      region.replaceChildren();
      return;
    }
    const toast = document.createElement("div");
    toast.className = `toast toast-${state.toast.type}`;
    toast.setAttribute("role", state.toast.type === "error" ? "alert" : "status");
    const heading = document.createElement("strong");
    heading.textContent = t(state.toast.type === "error" ? "toast.errorTitle" : "toast.successTitle");
    const message = document.createElement("span");
    message.textContent = t(state.toast.key);
    const close = document.createElement("button");
    close.type = "button";
    close.className = "toast-close";
    close.setAttribute("aria-label", t("toast.dismiss"));
    close.textContent = "×";
    close.addEventListener("click", () => {
      state.toast = null;
      if (state.toastTimer) window.clearTimeout(state.toastTimer);
      renderToast();
    });
    toast.append(heading, message, close);
    region.replaceChildren(toast);
  }

  window.FishApp = Object.freeze({ refreshData });

  document.addEventListener("DOMContentLoaded", async () => {
    await window.FishI18n.ready;
    initialize();
  }, { once: true });

  window.addEventListener("beforeunload", releasePreviewUrl);
})();
