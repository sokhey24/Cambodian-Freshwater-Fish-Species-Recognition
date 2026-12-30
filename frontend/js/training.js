(() => {
  "use strict";

  const state = {
    initialized: false,
    species: [],
    selectedFiles: [],
    previewUrls: [],
    uploading: false,
    job: null,
    quickTestPresetApplied: false,
    pollTimer: null,
    pollInFlight: false,
    stats: null,
    statsError: false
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

  function initialize() {
    if (state.initialized) return;
    state.initialized = true;
    bindDatasetForm();
    bindFileDropZone();
    bindTrainingForm();
    const refresh = element("refreshDatasetStats");
    if (refresh) refresh.addEventListener("click", refreshStats);
    document.addEventListener("fishai:languagechange", renderLocalizedState);
    loadSpecies();
    refreshStats();
    renderTrainingStatus();
    resumeActiveJob();
  }

  function bindDatasetForm() {
    const form = element("datasetForm");
    const metadataOnly = element("metadataOnlyButton");
    const clearForm = element("clearDatasetFormButton");
    const fileInput = element("datasetFiles");
    if (form) form.addEventListener("submit", submitDataset);
    if (metadataOnly) metadataOnly.addEventListener("click", saveMetadataOnly);
    if (clearForm) clearForm.addEventListener("click", clearDatasetForm);
    if (fileInput) {
      fileInput.addEventListener("change", () => {
        addFiles(fileInput.files);
        fileInput.value = "";
      });
    }
    [
      "datasetKhmerName",
      "datasetHabitat",
      "datasetDescription",
      "datasetSource",
      "datasetLicense",
      "datasetLocation",
      "datasetNotes"
    ].forEach(id => {
      const input = element(id);
      if (input) input.addEventListener("input", renderDatasetControls);
    });
    const select = element("datasetSpeciesSelect");
    if (select) {
      select.addEventListener("change", () => {
        populateMetadata(select.value);
        renderDatasetControls();
      });
    }
    const previews = element("datasetPreviews");
    if (previews) {
      previews.addEventListener("click", event => {
        const button = event.target.closest("[data-remove-file]");
        if (button) removeFile(Number(button.dataset.removeFile));
      });
    }
  }

  function bindFileDropZone() {
    const zone = element("datasetDropZone");
    const input = element("datasetFiles");
    const browse = element("datasetBrowseButton");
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
    if (browse) browse.addEventListener("click", () => input.click());
    zone.addEventListener("dragover", event => {
      event.preventDefault();
      zone.classList.add("dragover");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", event => {
      event.preventDefault();
      zone.classList.remove("dragover");
      if (event.dataTransfer?.files) addFiles(event.dataTransfer.files);
    });
  }

  function addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    const accepted = [];
    let rejected = 0;
    for (const file of incoming) {
      const validExtension = /\.(jpe?g|png)$/i.test(file.name);
      const validMime = ["image/jpeg", "image/jpg", "image/png"].includes(file.type);
      if (!validExtension || (file.type && !validMime) || file.size > 10 * 1024 * 1024) {
        rejected += 1;
        continue;
      }
      const duplicate = [...state.selectedFiles, ...accepted].some(existing => (
        existing.name === file.name &&
        existing.size === file.size &&
        existing.lastModified === file.lastModified
      ));
      if (!duplicate) accepted.push(file);
    }
    state.selectedFiles.push(...accepted);
    renderPreviews();
    renderDatasetControls();
    if (rejected) {
      showMessage(
        "datasetMessage",
        rejected === incoming.length ? "studio.filesRejected" : "studio.filesPartiallyRejected",
        "error",
        rejected === incoming.length ? undefined : { count: rejected }
      );
    } else if (accepted.length) {
      showMessage("datasetMessage", "studio.filesSelected", "success", {
        count: state.selectedFiles.length
      });
    }
  }

  function removeFile(index) {
    if (!Number.isInteger(index) || index < 0 || index >= state.selectedFiles.length) return;
    URL.revokeObjectURL(state.previewUrls[index]);
    state.selectedFiles.splice(index, 1);
    state.previewUrls.splice(index, 1);
    renderPreviews();
    renderDatasetControls();
  }

  function clearFiles() {
    state.previewUrls.forEach(url => URL.revokeObjectURL(url));
    state.previewUrls = [];
    state.selectedFiles = [];
    const input = element("datasetFiles");
    if (input) input.value = "";
    renderPreviews();
    renderDatasetControls();
  }

  function clearDatasetForm() {
    if (state.uploading) return;
    clearFiles();
    [
      "datasetKhmerName",
      "datasetHabitat",
      "datasetDescription",
      "datasetSource",
      "datasetLicense",
      "datasetLocation",
      "datasetNotes"
    ].forEach(id => {
      const input = element(id);
      if (input) input.value = "";
    });
    clearMessage("datasetMessage");
    renderDatasetControls();
  }

  function renderPreviews() {
    const browse = element("datasetBrowseButton");
    if (browse) {
      browse.textContent = t(
        state.selectedFiles.length ? "studio.addMoreImages" : "studio.chooseImages"
      );
    }
    const container = element("datasetPreviews");
    if (!container) return;
    container.replaceChildren();
    state.selectedFiles.forEach((file, index) => {
      const figure = document.createElement("figure");
      figure.className = "dataset-preview-card";
      const image = document.createElement("img");
      if (!state.previewUrls[index]) state.previewUrls[index] = URL.createObjectURL(file);
      image.src = state.previewUrls[index];
      image.alt = t("studio.previewAlt");
      const caption = document.createElement("figcaption");
      caption.textContent = file.name;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "btn btn-ghost btn-small";
      remove.dataset.removeFile = String(index);
      remove.textContent = t("studio.removeImage");
      remove.setAttribute("aria-label", t("studio.removeNamedImage", { name: file.name }));
      figure.append(image, caption, remove);
      container.append(figure);
    });
  }

  async function loadSpecies() {
    try {
      const species = await window.FishAPI.getSpecies();
      setSpecies(Array.isArray(species) ? species : []);
    } catch {
      const select = element("datasetSpeciesSelect");
      if (select) {
        select.innerHTML = `<option value="">${escapeHtml(t("studio.speciesUnavailable"))}</option>`;
        select.disabled = true;
      }
    }
  }

  function setSpecies(species) {
    if (!Array.isArray(species)) return;
    state.species = species;
    const select = element("datasetSpeciesSelect");
    if (!select) return;
    const previousValue = select.value;
    const hadSelection = Boolean(select.value);
    const selected = previousValue || String(species[0]?.class_id ?? "");
    if (!species.length) {
      select.innerHTML = `<option value="">${escapeHtml(t("studio.speciesUnavailable"))}</option>`;
      select.disabled = true;
      return;
    }
    select.disabled = false;
    select.innerHTML = species.map(item => `
      <option value="${escapeHtml(item.class_id)}">
        ${escapeHtml(item.class_name)} · ${escapeHtml(item.scientific_name)}
      </option>`).join("");
    select.value = species.some(item => String(item.class_id) === selected)
      ? selected
      : String(species[0].class_id);
    if (!hadSelection || previousValue !== select.value) {
      populateMetadata(select.value);
    }
    renderStats();
    renderDatasetControls();
  }

  function populateMetadata(speciesId) {
    const species = state.species.find(item => String(item.class_id) === String(speciesId));
    if (!species) return;
    const values = {
      datasetKhmerName: species.khmer_name || "",
      datasetHabitat: species.habitat || "",
      datasetDescription: species.description || "",
      datasetNotes: species.notes || ""
    };
    Object.entries(values).forEach(([id, value]) => {
      const input = element(id);
      if (input) input.value = value;
    });
  }

  async function refreshStats() {
    const button = element("refreshDatasetStats");
    if (button) button.disabled = true;
    try {
      state.stats = await window.FishAPI.getDatasetStats();
      state.statsError = false;
    } catch {
      state.stats = null;
      state.statsError = true;
    } finally {
      if (button) button.disabled = false;
      renderStats();
      renderDatasetControls();
      renderTrainingStatus();
    }
  }

  function renderStats() {
    const body = element("datasetCounts");
    const total = element("datasetTotal");
    const readiness = element("datasetReadiness");
    const readinessText = element("datasetReadinessText");
    if (!body) return;
    if (!state.stats) {
      body.innerHTML = `<tr><td colspan="3">${escapeHtml(t(
        state.statsError ? "studio.statsUnavailable" : "common.loading"
      ))}</td></tr>`;
      if (total) total.textContent = "—";
      if (readinessText) readinessText.textContent = t("studio.readinessUnknown");
      if (readiness) readiness.classList.remove("ready");
      return;
    }
    const counts = state.stats.per_class || {};
    const entries = state.species.map(item => [
      item.class_name,
      Number(counts[item.class_name] || 0)
    ]);
    body.innerHTML = entries.map(([name, count]) => `
      <tr>
        <td>${escapeHtml(name)}</td>
        <td>${escapeHtml(count)}</td>
        <td>${escapeHtml(t("studio.minimumImagesValue", { count: 10 }))}</td>
      </tr>`).join("");
    if (total) total.textContent = new Intl.NumberFormat(
      window.FishI18n.getLanguage()
    ).format(Number(state.stats.total_images || 0));
    const ready = state.stats.ready_for_training === true;
    if (readinessText) {
      readinessText.textContent = t(ready ? "studio.readyToTrain" : "studio.datasetNotReady");
    }
    if (readiness) readiness.classList.toggle("ready", ready);
  }

  function renderDatasetControls() {
    const submit = element("datasetSubmitButton");
    const metadata = element("metadataOnlyButton");
    const clear = element("clearDatasetFormButton");
    if (submit) submit.disabled = state.uploading;
    if (metadata) metadata.disabled = state.uploading;
    if (clear) {
      const hasMetadata = [
        "datasetKhmerName",
        "datasetHabitat",
        "datasetDescription",
        "datasetSource",
        "datasetLicense",
        "datasetLocation",
        "datasetNotes"
      ].some(id => Boolean(element(id)?.value.trim()));
      clear.disabled = state.uploading || (!hasMetadata && state.selectedFiles.length === 0);
    }
  }

  async function submitDataset(event) {
    event.preventDefault();
    if (state.uploading) return;
    const speciesId = element("datasetSpeciesSelect")?.value;
    const species = state.species.find(item => String(item.class_id) === speciesId);
    if (!species) {
      showMessage("datasetMessage", "studio.selectSpecies", "error");
      return;
    }
    if (!state.selectedFiles.length) {
      showMessage("datasetMessage", "studio.chooseAtLeastOneImage", "error");
      return;
    }
    const formData = new FormData();
    formData.append("class_name", species.class_name);
    state.selectedFiles.forEach(file => formData.append("files", file));
    appendOptionalFields(formData, [
      ["khmer_name", "datasetKhmerName"],
      ["habitat", "datasetHabitat"],
      ["description", "datasetDescription"],
      ["source", "datasetSource"],
      ["license", "datasetLicense"],
      ["location", "datasetLocation"],
      ["notes", "datasetNotes"]
    ]);

    state.uploading = true;
    renderDatasetControls();
    const spinner = element("datasetSpinner");
    if (spinner) spinner.hidden = false;
    try {
      const result = await window.FishAPI.uploadDatasetImages(formData);
      if (result.rejected_files?.length) {
        showMessage("datasetMessage", "studio.uploadPartial", "error", {
          saved: result.saved_count,
          rejected: result.rejected_files.length
        });
      } else {
        showMessage("datasetMessage", "studio.uploadSucceeded", "success", {
          count: result.saved_count
        });
      }
      clearFiles();
      await refreshStats();
      await refreshAppData();
    } catch (error) {
      showMessage("datasetMessage", uploadErrorKey(error), "error");
    } finally {
      state.uploading = false;
      if (spinner) spinner.hidden = true;
      renderDatasetControls();
    }
  }

  async function saveMetadataOnly() {
    if (state.uploading) return;
    const speciesId = element("datasetSpeciesSelect")?.value;
    const species = state.species.find(item => String(item.class_id) === speciesId);
    if (!species) {
      showMessage("datasetMessage", "studio.selectSpecies", "error");
      return;
    }
    const provenance = ["datasetSource", "datasetLicense", "datasetLocation"]
      .some(id => Boolean(element(id)?.value.trim()));
    if (provenance) {
      showMessage("datasetMessage", "studio.provenanceNeedsImages", "error");
      return;
    }
    const payload = {};
    [
      ["khmer_name", "datasetKhmerName"],
      ["habitat", "datasetHabitat"],
      ["description", "datasetDescription"],
      ["notes", "datasetNotes"]
    ].forEach(([key, id]) => {
      const value = element(id)?.value.trim();
      if (value) payload[key] = value;
    });
    if (!Object.keys(payload).length) {
      showMessage("datasetMessage", "studio.noMetadata", "error");
      return;
    }
    state.uploading = true;
    renderDatasetControls();
    try {
      await window.FishAPI.updateSpeciesInfo(species.class_id, payload);
      showMessage("datasetMessage", "studio.metadataSaved", "success");
      await refreshAppData();
    } catch (error) {
      showMessage("datasetMessage", uploadErrorKey(error), "error");
    } finally {
      state.uploading = false;
      renderDatasetControls();
    }
  }

  function appendOptionalFields(formData, fields) {
    fields.forEach(([key, id]) => {
      const value = element(id)?.value.trim();
      if (value) formData.append(key, value);
    });
  }

  function uploadErrorKey(error) {
    if (error?.status === 413) return "studio.fileTooLarge";
    if (error?.status === 409) return "studio.trainingConflict";
    if (error?.status === 400) return "studio.uploadRejected";
    if (error?.status === 422) return "studio.invalidForm";
    if (error?.status === 503) return "studio.backendUnavailable";
    if (error?.status === 0) return "studio.offline";
    return "studio.serverError";
  }

  function bindTrainingForm() {
    const form = element("trainingForm");
    const cancel = element("cancelTrainingButton");
    const quickTestPreset = element("quickTestPresetButton");
    if (form) form.addEventListener("submit", startTraining);
    if (cancel) cancel.addEventListener("click", cancelTraining);
    if (quickTestPreset) {
      quickTestPreset.addEventListener("click", applyQuickTestPreset);
    }
  }

  function applyQuickTestPreset() {
    element("trainingEpochs").value = "2";
    element("trainingBatchSize").value = "16";
    element("trainingImageSize").value = "160";
    element("trainingAmp").checked = true;
    state.quickTestPresetApplied = true;
  }

  async function startTraining(event) {
    event.preventDefault();
    if (isJobActive()) return;
    const config = {
      model_id: element("trainingModel").value,
      epochs: Number(element("trainingEpochs").value),
      batch_size: Number(element("trainingBatchSize").value),
      img_size: Number(element("trainingImageSize").value),
      use_amp: element("trainingAmp").checked,
      skip_prepare_if_unchanged: element("trainingReuseSplit").checked,
      quick_test: state.quickTestPresetApplied,
      seed: 42,
      min_images_per_class: 10
    };
    if (!element("trainingForm").reportValidity()) return;
    try {
      state.job = await window.FishAPI.startTraining(config);
      showMessage("trainingMessage", "studio.trainingStarted", "success");
      renderTrainingStatus();
      if (isJobActive()) beginPolling();
      else handleTerminalJob();
    } catch (error) {
      showMessage("trainingMessage", trainingErrorKey(error), "error");
      renderTrainingStatus();
    }
  }

  function beginPolling() {
    stopPolling();
    state.pollTimer = window.setInterval(pollJob, 2000);
    pollJob();
  }

  async function resumeActiveJob() {
    try {
      const jobs = await window.FishAPI.getTrainingJobs();
      const activeJob = Array.isArray(jobs)
        ? jobs.find(job => ["queued", "running", "cancelling"].includes(job?.status))
        : null;
      if (!activeJob) return;
      state.job = activeJob;
      renderTrainingStatus();
      beginPolling();
    } catch {
      showMessage("trainingMessage", "studio.statusUnavailable", "error");
    }
  }

  async function pollJob() {
    if (!state.job?.job_id || state.pollInFlight || !isJobActive()) return;
    state.pollInFlight = true;
    try {
      state.job = await window.FishAPI.getTrainingStatus(state.job.job_id);
      clearMessage("trainingMessage");
      renderTrainingStatus();
      if (!isJobActive()) {
        stopPolling();
        await handleTerminalJob();
      }
    } catch {
      showMessage("trainingMessage", "studio.statusUnavailable", "error");
    } finally {
      state.pollInFlight = false;
    }
  }

  async function cancelTraining() {
    if (!state.job?.job_id || !isJobActive()) return;
    try {
      state.job = await window.FishAPI.cancelTraining(state.job.job_id);
      renderTrainingStatus();
      if (!isJobActive()) stopPolling();
    } catch (error) {
      showMessage("trainingMessage", trainingErrorKey(error), "error");
    }
  }

  function isJobActive() {
    return ["queued", "running", "cancelling"].includes(state.job?.status);
  }

  function stopPolling() {
    if (state.pollTimer !== null) window.clearInterval(state.pollTimer);
    state.pollTimer = null;
  }

  async function handleTerminalJob() {
    if (!state.job) return;
    if (state.job.status === "succeeded") {
      showMessage("trainingMessage", "studio.trainingSucceeded", "success");
      await refreshStats();
      await refreshAppData();
    } else if (state.job.status === "failed") {
      showMessage("trainingMessage", "studio.trainingFailed", "error");
      const detail = sanitizeErrorDetail(state.job.error);
      const message = element("trainingMessage");
      if (detail && message) message.textContent = `${message.textContent} ${detail}`;
    } else if (state.job.status === "cancelled") {
      showMessage("trainingMessage", "studio.trainingCancelled", "success");
    }
  }

  function sanitizeErrorDetail(error) {
    if (typeof error !== "string") return "";
    return error.replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, 1000);
  }

  function trainingErrorKey(error) {
    if (error?.status === 400) return "studio.datasetNotReady";
    if (error?.status === 409) return "studio.trainingConflict";
    if (error?.status === 422) return "studio.invalidTrainingConfig";
    if (error?.status === 503) return "studio.backendUnavailable";
    if (error?.status === 0) return "studio.offline";
    return "studio.serverError";
  }

  function renderTrainingStatus() {
    const job = state.job;
    const step = element("trainingCurrentStep");
    const percent = element("trainingPercent");
    const track = element("trainingProgressTrack");
    const fill = element("trainingProgressFill");
    const start = element("startTrainingButton");
    const cancel = element("cancelTrainingButton");
    const value = Number(job?.progress_percent || 0);
    const active = isJobActive();
    if (step) step.textContent = currentStepText(job);
    if (percent) percent.textContent = t("common.percent", { value });
    if (track) track.setAttribute("aria-valuenow", String(value));
    if (fill) fill.style.width = `${Math.max(0, Math.min(100, value))}%`;
    if (start) {
      start.disabled = active || state.stats?.ready_for_training !== true;
    }
    if (cancel) cancel.disabled = !active || job?.status === "cancelling";
    renderSteps(job, value);
    renderLogs(job?.logs_tail || []);
  }

  function currentStepText(job) {
    if (!job) return t("studio.trainingIdle");
    if (job.status === "queued") return t("studio.statusQueued");
    if (job.status === "cancelling") return t("studio.statusCancelling");
    if (job.status === "succeeded") return t("studio.trainingSucceeded");
    if (job.status === "failed") return t("studio.trainingFailed");
    if (job.status === "cancelled") return t("studio.trainingCancelled");
    const current = String(job.current_step || "").toLowerCase();
    if (current.includes("validat")) return t("studio.stepValidate");
    if (current.includes("split")) return t("studio.stepSplit");
    if (current.includes("train")) return t("studio.stepTrain");
    if (current.includes("evaluat") || current.includes("reload")) {
      return t("studio.stepEvaluate");
    }
    return t("studio.statusRunning");
  }

  function renderSteps(job, value) {
    const items = document.querySelectorAll("#trainingSteps [data-step]");
    const current = String(job?.current_step || "").toLowerCase();
    const activeIndex = current.includes("validat") ? 0
      : current.includes("split") ? 1
        : current.includes("train") ? 2
          : current.includes("evaluat") || current.includes("reload") ? 3
            : value < 20 ? 0 : value < 35 ? 1 : value < 85 ? 2 : 3;
    items.forEach((item, index) => {
      const done = job?.status === "succeeded" || index < activeIndex;
      item.classList.toggle("complete", Boolean(done));
      item.classList.toggle("current", Boolean(job && isJobActive() && index === activeIndex));
    });
  }

  function renderLogs(logs) {
    const consoleElement = element("trainingLogs");
    if (!consoleElement) return;
    consoleElement.textContent = Array.isArray(logs) && logs.length
      ? logs.join("\n")
      : t("studio.logsEmpty");
    consoleElement.scrollTop = consoleElement.scrollHeight;
  }

  function renderLocalizedState() {
    renderPreviews();
    renderStats();
    renderTrainingStatus();
  }

  function showMessage(id, key, type, values) {
    const target = element(id);
    if (!target) return;
    target.hidden = false;
    target.textContent = t(key, values);
    target.classList.toggle("error", type === "error");
    target.classList.toggle("success", type === "success");
  }

  function clearMessage(id) {
    const target = element(id);
    if (!target) return;
    target.hidden = true;
    target.textContent = "";
    target.classList.remove("error", "success");
  }

  async function refreshAppData() {
    if (window.FishApp?.refreshData) await window.FishApp.refreshData();
  }

  window.FishTraining = Object.freeze({
    initialize,
    setSpecies
  });
})();
