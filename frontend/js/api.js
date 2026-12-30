(() => {
  "use strict";

  class FishAPIError extends Error {
    constructor(message, status = 0, code = "api_error") {
      super(message);
      this.name = "FishAPIError";
      this.status = status;
      this.code = code;
    }
  }

  function getBaseUrl() {
    const configured = window.FISH_API_BASE_URL || "http://127.0.0.1:8000";
    return configured.replace(/\/+$/, "");
  }

  async function request(path, options = {}) {
    let response;
    try {
      response = await fetch(`${getBaseUrl()}${path}`, options);
    } catch (error) {
      throw new FishAPIError(
        error instanceof Error ? error.message : "Network request failed.",
        0,
        "network_error"
      );
    }

    const contentType = response.headers.get("content-type") || "";
    let payload = null;
    if (contentType.includes("application/json")) {
      try {
        payload = await response.json();
      } catch {
        throw new FishAPIError("The server returned invalid JSON.", response.status);
      }
    }
    if (!response.ok) {
      const detail = payload && typeof payload.detail === "string"
        ? payload.detail
        : payload && typeof payload.message === "string"
          ? payload.message
          : "";
      throw new FishAPIError(detail, response.status, payload?.error || "api_error");
    }
    if (payload === null) {
      throw new FishAPIError("The server response was empty.", response.status);
    }
    return payload;
  }

  window.FishAPI = Object.freeze({
    FishAPIError,
    getHealth: () => request("/api/health"),
    getSpecies: () => request("/api/species"),
    getSpeciesDetail: speciesId =>
      request(`/api/species/${encodeURIComponent(speciesId)}`),
    getSpeciesImageUrl: speciesId =>
      `${getBaseUrl()}/api/species/${encodeURIComponent(speciesId)}/image`,
    uploadSpeciesImage: (speciesId, image) => {
      const form = new FormData();
      form.append("image", image);
      return request(`/api/species/${encodeURIComponent(speciesId)}/image`, {
        method: "POST",
        body: form
      });
    },
    getModels: () => request("/api/models"),
    getModelComparison: () => request("/api/models/comparison"),
    getDashboardStatistics: () => request("/api/dashboard/statistics"),
    getDatasetStats: () => request("/api/dataset/stats"),
    uploadDatasetImages: formData => request("/api/dataset/upload", {
      method: "POST",
      body: formData
    }),
    updateSpeciesInfo: (speciesId, payload) => request(
      `/api/species/${encodeURIComponent(speciesId)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      }
    ),
    startTraining: config => request("/api/training/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config)
    }),
    getTrainingJobs: () => request("/api/training/jobs"),
    getTrainingStatus: jobId => request(
      `/api/training/status/${encodeURIComponent(jobId)}`
    ),
    cancelTraining: jobId => request(
      `/api/training/cancel/${encodeURIComponent(jobId)}`,
      { method: "POST" }
    ),
    predict: (image, modelId, topK = 5) => {
      const form = new FormData();
      form.append("image", image);
      form.append("model_id", modelId);
      form.append("top_k", String(topK));
      return request("/api/recognition/predict", {
        method: "POST",
        body: form
      });
    }
  });
})();
