const form = document.querySelector("#messageForm");
const input = document.querySelector("#messageInput");
const clearButton = document.querySelector("#clearButton");
const analyzeButton = document.querySelector("#analyzeButton");
const statusEl = document.querySelector("#status");
const resultBadge = document.querySelector("#resultBadge");
const spamScore = document.querySelector("#spamScore");
const hamScore = document.querySelector("#hamScore");
const confidenceScore = document.querySelector("#confidenceScore");
const spamMeter = document.querySelector("#spamMeter");
const sampleButtons = document.querySelectorAll(".samples button");
const datasetTag = document.querySelector("#datasetTag");
const modelName = document.querySelector("#modelName");
const modelTag = document.querySelector("#modelTag");
const accuracyValue = document.querySelector("#accuracyValue");
const f1Value = document.querySelector("#f1Value");
const totalRowsValue = document.querySelector("#totalRowsValue");
const testRowsValue = document.querySelector("#testRowsValue");
const spamCaughtValue = document.querySelector("#spamCaughtValue");
const spamMissedValue = document.querySelector("#spamMissedValue");
const hamCorrectValue = document.querySelector("#hamCorrectValue");
const falseAlarmValue = document.querySelector("#falseAlarmValue");
let modelAvailable = false;

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function number(value) {
  return Number.isFinite(value) ? value.toLocaleString() : "--";
}

function setStatus(text, state) {
  statusEl.textContent = text;
  statusEl.className = `status status-${state}`;
}

function setBusy(isBusy) {
  analyzeButton.disabled = isBusy || !modelAvailable;
  analyzeButton.textContent = isBusy ? "Analyse" : "Analyser";
}

function setModelAvailable(isAvailable) {
  modelAvailable = isAvailable;
  analyzeButton.disabled = !modelAvailable;
  analyzeButton.title = isAvailable ? "" : "Entraînez le modèle avant la prédiction";
}

function renderModelInfo(payload) {
  datasetTag.textContent = payload.dataset || "UCI SMS Spam Collection";
  modelName.textContent = payload.algorithm || "Naive Bayes";
  modelTag.textContent = payload.algorithm || "Naive Bayes";

  const metrics = payload.metrics || {};
  const confusion = metrics.confusion || {};

  accuracyValue.textContent = Number.isFinite(metrics.accuracy)
    ? percent(metrics.accuracy)
    : "--%";
  f1Value.textContent = Number.isFinite(metrics.f1) ? percent(metrics.f1) : "--%";
  totalRowsValue.textContent = number(metrics.total_rows);
  testRowsValue.textContent = number(metrics.test_rows);

  spamCaughtValue.textContent = number(confusion["1->1"]);
  spamMissedValue.textContent = number(confusion["1->0"]);
  hamCorrectValue.textContent = number(confusion["0->0"]);
  falseAlarmValue.textContent = number(confusion["0->1"]);
}

function renderResult(result) {
  const isSpam = result.label === "spam";
  resultBadge.textContent = isSpam ? "Spam" : "Non-spam";
  resultBadge.className = `result-badge ${isSpam ? "spam" : "ham"}`;

  spamScore.textContent = percent(result.spam_probability);
  hamScore.textContent = percent(result.ham_probability);
  confidenceScore.textContent = percent(result.confidence);
  spamMeter.style.width = percent(result.spam_probability);
  spamMeter.style.backgroundColor = isSpam ? "#c2410c" : "#15803d";
}

function renderError(message) {
  resultBadge.textContent = "Erreur";
  resultBadge.className = "result-badge spam";
  spamScore.textContent = "--%";
  hamScore.textContent = "--%";
  confidenceScore.textContent = "--%";
  spamMeter.style.width = "0%";
  setStatus(message, "error");
}

async function checkModel() {
  try {
    const response = await fetch("/api/model");
    const payload = await response.json();
    if (response.ok) {
      renderModelInfo(payload);
      setModelAvailable(true);
      setStatus("Modèle entraîné", "ready");
    } else if (payload.status === "model_missing") {
      renderModelInfo(payload);
      setModelAvailable(false);
      setStatus("Entraînement requis", "error");
    } else {
      setModelAvailable(false);
      setStatus(payload.status === "setup_required" ? "Configuration requise" : "Erreur modèle", "error");
    }
  } catch {
    setModelAvailable(false);
    setStatus("Serveur hors ligne", "error");
  }
}

async function analyze(message) {
  setBusy(true);
  setStatus("Analyse", "loading");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.train || payload.setup || payload.error || "Prediction failed");
    }
    renderResult(payload);
    setStatus("Modèle entraîné", "ready");
  } catch (error) {
    renderError(error.message);
  } finally {
    setBusy(false);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  analyze(input.value);
});

clearButton.addEventListener("click", () => {
  input.value = "";
  input.focus();
});

sampleButtons.forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.dataset.message;
    analyze(input.value);
  });
});

checkModel();
