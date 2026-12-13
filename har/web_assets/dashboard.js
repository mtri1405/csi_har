const forms = [...document.querySelectorAll("form")];
const receiverPorts = ["#rx1", "#rx2"].map(selector => document.querySelector(selector));
const activityLabel = document.querySelector("#activity-label");
const locationInput = document.querySelector("#location");
const trainTarget = document.querySelector("#train-target");
const sessions = document.querySelector("#sessions");
const sessionSearch = document.querySelector("#session-search");
const selectSessions = document.querySelector("#select-sessions");
const clearSessions = document.querySelector("#clear-sessions");
const sessionCount = document.querySelector("#session-count");
const models = document.querySelector("#models");
const primaryModel = "CSI-Activity-4.joblib";
const calibrate = document.querySelector("#calibrate");
const stop = document.querySelector("#stop");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
const refreshDevices = document.querySelector("#refresh-devices");
const usbStatus = document.querySelector("#usb-status");
const percentages = new Intl.NumberFormat("vi", { style: "percent", maximumFractionDigits: 1 });
const tasks = { record: "Thu dữ liệu", train: "Huấn luyện", predict: "Dự đoán", watch: "Quan sát CSI" };
const targetNames = { presence: "Hiện diện", group: "Nhóm", activity: "Hoạt động", location: "Vùng vị trí" };
const csiTasks = ["record", "predict", "watch"];
const csiNode = document.querySelector("#csi-node");
const csiStatus = document.querySelector("#csi-status");
const csiFrame = document.querySelector("#csi-frame");
const csiHistory = document.querySelector("#csi-history");
const csiSpectrum = document.querySelector("#csi-spectrum");
const nodeColors = { 1: "#116858", 2: "#205bb2" };
let csi;
let state;
let requestError = "";
let submitting = false;
let revision = 0;
let displayedSessions;
let displayedModels;
let latestTrainingJob;
let displayedResult;
let scanning = false;

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

function updateFiles(data) {
  const choices = data.sessions.filter(session =>
    trainTarget.value !== "location" || session.location || session.label === "empty");
  const sessionKey = JSON.stringify(choices);
  if (sessionKey !== displayedSessions) {
    const previous = new Map([...sessions.querySelectorAll("input")].map(input => [input.value, input.checked]));
    sessions.replaceChildren(...choices.map(({name, label: activity, location}) => {
      const input = document.createElement("input");
      input.type = "checkbox";
      input.name = "sessions";
      input.value = name;
      input.checked = previous.get(name) ?? false;
      const label = document.createElement("label");
      label.append(input, document.createTextNode(`${name} (${activity}${location ? " · " + location : ""})`));
      return label;
    }));
    if (!choices.length) sessions.append(element("small", "Chưa có phiên phù hợp."));
    displayedSessions = sessionKey;
  }
  const modelKey = JSON.stringify(data.models);
  if (modelKey !== displayedModels) {
    const selected = models.value;
    models.replaceChildren(...data.models.map(name => new Option(name, name)));
    if (data.models.includes(selected)) models.value = selected;
    else if (data.models.includes(primaryModel)) models.value = primaryModel;
    if (!data.models.length) models.add(new Option("Chưa có mô hình", ""));
    displayedModels = modelKey;
  }
  const trainedModel = data.job?.result?.model;
  if (data.job?.kind === "train" && data.job.state === "done" && trainedModel
      && latestTrainingJob !== trainedModel && data.models.includes(trainedModel)) {
    models.value = trainedModel;
    latestTrainingJob = trainedModel;
  }
  if (data.job?.kind === "train" && data.job.state === "running") latestTrainingJob = undefined;
}

function renderSessionSelection() {
  const query = sessionSearch.value.trim().toLowerCase();
  let selected = 0;
  let visible = 0;
  let canSelect = false;
  for (const label of sessions.querySelectorAll("label")) {
    const input = label.firstElementChild;
    label.hidden = !label.textContent.toLowerCase().includes(query);
    if (input.checked) selected++;
    if (!label.hidden) {
      visible++;
      if (!input.checked) canSelect = true;
    }
  }
  const count = `${selected} đã chọn · ${visible} đang hiển thị`;
  if (sessionCount.textContent !== count) sessionCount.textContent = count;
  selectSessions.disabled = !canSelect;
  clearSessions.disabled = !selected;
  return selected;
}

function showResult(job) {
  const output = job?.result;
  const prediction = job?.prediction;
  const key = JSON.stringify([output, prediction]);
  if (key === displayedResult) return;
  displayedResult = key;
  result.replaceChildren();
  if (prediction) {
    const target = targetNames[prediction.target];
    const line = element("p", target ? `${target} dự đoán gần nhất ` : "Dự đoán gần nhất ");
    line.append(element("strong", prediction.label),
      document.createTextNode(" · " + percentages.format(prediction.confidence)));
    result.append(line);
  }
  if (output?.session) {
    result.append(element("p", `Đã lưu ${output.frames} khung CSI vào data/sessions/serial/${output.session}. ${output.usable_windows} cửa sổ 2 giây hợp lệ.`));
  }
  if (output?.model) {
    result.append(
      element("p", `Đã lưu artifacts/serial/${output.model}.`),
      element("p", `Balanced accuracy: ${percentages.format(output.balanced_accuracy)} · ${output.training_windows} cửa sổ huấn luyện · ${output.held_out_windows} cửa sổ đánh giá`)
    );
    const table = document.createElement("table");
    table.createCaption().textContent = "Ma trận nhầm lẫn · hàng là nhãn thật, cột là nhãn dự đoán";
    const header = table.createTHead().insertRow();
    header.append(element("th", "Nhãn"));
    for (const label of output.labels) header.append(element("th", label));
    const body = table.createTBody();
    output.confusion_matrix.forEach((counts, index) => {
      const row = body.insertRow();
      const label = element("th", output.labels[index]);
      label.scope = "row";
      row.append(label, ...counts.map(count => element("td", count)));
    });
    result.append(table);
  }
  if (output?.windows !== undefined) {
    result.append(element("p", `Đã dự đoán ${output.windows} cửa sổ CSI.`));
  }
}

function render() {
  if (state) updateFiles(state);
  const job = state?.job;
  const busy = ["running", "stopping"].includes(job?.state);
  const [rx1, rx2] = receiverPorts.map(select => select.value);
  const ready = rx1 && rx2 && rx1 !== rx2;
  for (const select of receiverPorts) select.disabled = busy || submitting;
  for (const form of forms) {
    form.querySelector("button:not([type=button])").disabled = !state || busy || submitting
      || (csiTasks.includes(form.dataset.task) && !ready);
  }
  const selectedSessions = renderSessionSelection();
  document.querySelector("#train").disabled ||= !selectedSessions;
  document.querySelector("#predict").disabled ||= !models.value;
  calibrate.disabled = busy || submitting;
  refreshDevices.disabled = scanning || busy || submitting;
  stop.hidden = !busy || !csiTasks.includes(job?.kind);
  stop.disabled = submitting || job?.state === "stopping";
  const statuses = { running: "đang chạy", stopping: "đang dừng", stopped: "đã dừng", done: "hoàn tất", error: "gặp lỗi" };
  let message = state ? "Sẵn sàng." : "Đang kết nối…";
  if (job) {
    message = `${tasks[job.kind]} ${statuses[job.state]} · ${job.elapsed} giây`;
    if (job.state === "running" && job.kind === "predict" && job.calibration_remaining > 0) {
      message = `Đang hiệu chỉnh · Còn ${job.calibration_remaining} giây. Hãy giữ khu vực đo trống (empty).`;
    } else if (job.state === "running" && (job.kind === "record" || (job.kind === "predict" && !job.prediction))) {
      message += job.kind === "record" ? " · Đang đọc serial" : " · Đang chờ cửa sổ CSI từ cả hai RX";
    }
  }
  if (status.textContent !== message) status.textContent = message;
  const detail = requestError || job?.error || "";
  if (error.textContent !== detail) error.textContent = detail;
  error.hidden = !detail;
  showResult(job);
}

function drawChart(canvas, minX, maxX, ticks, series, maxGap) {
  const { width, height } = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const left = 34, right = width - 16, top = 12, bottom = height - 26;
  const x = value => left + (value - minX) / (maxX - minX) * (right - left);
  const y = value => bottom - value / 192 * (bottom - top);
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#476077";
  ctx.strokeStyle = "#d4dfea";
  ctx.textAlign = "right";
  for (const value of [0, 48, 96, 144, 192]) {
    const row = y(value);
    ctx.fillText(value, left - 6, row + 4);
    ctx.beginPath();
    ctx.moveTo(left, row);
    ctx.lineTo(right, row);
    ctx.stroke();
  }
  ctx.textAlign = "center";
  for (const [value, label] of ticks) ctx.fillText(label, x(value), bottom + 17);
  for (const { color, points } of series) {
    ctx.fillStyle = ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let previous = -Infinity;
    for (const [time, value] of points) {
      if (time < minX || time > maxX) continue;
      if (time - previous > maxGap) ctx.moveTo(x(time), y(value));
      else ctx.lineTo(x(time), y(value));
      previous = time;
    }
    ctx.stroke();
    for (const [time, value] of points) {
      if (time >= minX && time <= maxX) ctx.fillRect(x(time) - 1, y(value) - 1, 2, 2);
    }
  }
}

function renderCsi() {
  const nodes = csi?.nodes ?? {};
  const job = state?.job;
  const active = csiTasks.includes(job?.kind) && job.state === "running";
  const selected = nodes[csiNode.value]?.latest;
  const end = Math.max(10, csi?.elapsed ?? 0);
  const start = end - 10;
  const ticks = [0, 2, 4, 6, 8, 10].map(offset => [start + offset, `${Math.round(start + offset)} s`]);
  const receivers = [1, 2].map(id => {
    const data = nodes[id];
    if (!data) return `RX${id} chưa có khung`;
    const stopped = active && csi.elapsed - data.latest.seconds > 2 ? " · mất tín hiệu" : "";
    return `RX${id} ${data.frames} khung · bỏ ${data.latest.queue_dropped} do queue đầy${stopped}`;
  });
  csiStatus.textContent = (active || Object.keys(nodes).length) ? receivers.join(" | ") : "Chưa có khung CSI.";
  csiFrame.textContent = selected
    ? `Khung gần nhất · ${selected.seconds.toFixed(1)} s · RSSI ${selected.rssi} dBm · Kênh ${selected.channel}`
    : "Chưa có khung CSI cho node đã chọn.";
  drawChart(csiHistory, start, end, ticks, Object.entries(nodes).map(([node, data]) =>
    ({ color: nodeColors[node], points: data.history })), 0.4);
  const points = selected ? csi.bins.map((bin, index) => [bin, selected.amplitudes[index]])
    .sort((a, b) => a[0] - b[0]) : [];
  drawChart(csiSpectrum, -26, 26, [-26, -13, 0, 13, 26].map(bin => [bin, bin]),
    [{ color: nodeColors[csiNode.value], points }], 1);
}

async function api(path, data) {
  const options = data === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  };
  const response = await fetch("/api/" + path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

async function submit(task, data) {
  if (submitting) return;
  submitting = true;
  revision++;
  requestError = "";
  render();
  try {
    state = await api(task, data);
  } catch (failure) {
    requestError = failure.message;
  } finally {
    submitting = false;
    render();
  }
}

async function scanDevices() {
  scanning = true;
  usbStatus.textContent = "Đang quét cổng USB…";
  render();
  try {
    const options = await api("ports");
    for (const select of receiverPorts) {
      const serial = select.value;
      select.replaceChildren(new Option(options.ports.length ? "Chọn cổng USB" : "Chưa có cổng USB", ""),
        ...options.ports.map(({device, description}) =>
          new Option(description ? `${device} · ${description}` : device, device)));
      if (options.ports.some(port => port.device === serial)) select.value = serial;
    }
    usbStatus.textContent = options.error
      || (!options.ports.length ? "Kết nối ESP32 qua USB rồi quét lại." : "");
  } catch {
    usbStatus.textContent = "Không đọc được danh sách cổng USB.";
  } finally {
    scanning = false;
    render();
  }
}

for (const form of forms) {
  form.addEventListener("submit", event => {
    event.preventDefault();
    const task = form.dataset.task;
    const values = new FormData(form);
    const data = Object.fromEntries(values);
    if (task === "train") {
      data.sessions = values.getAll("sessions");
    } else if (csiTasks.includes(task)) {
      data.ports = receiverPorts.map(select => select.value);
    }
    if (task === "record") data.seconds = Number(data.seconds);
    if (task === "predict") data.calibrate = data.calibrate === "true";
    submit(task, data);
  });
}
sessions.addEventListener("change", render);
sessionSearch.addEventListener("input", render);
selectSessions.addEventListener("click", () => {
  for (const input of sessions.querySelectorAll("label:not([hidden]) input")) input.checked = true;
  render();
});
clearSessions.addEventListener("click", () => {
  for (const input of sessions.querySelectorAll("input:checked")) input.checked = false;
  render();
});
trainTarget.addEventListener("change", render);
for (const select of receiverPorts) select.addEventListener("change", render);
activityLabel.addEventListener("change", () => {
  locationInput.disabled = activityLabel.value === "empty";
  if (locationInput.disabled) locationInput.value = "";
});
stop.addEventListener("click", () => submit("stop", {}));
refreshDevices.addEventListener("click", scanDevices);
csiNode.addEventListener("change", renderCsi);
window.addEventListener("resize", renderCsi);

async function refreshCsi() {
  const before = revision;
  try {
    const next = await api("csi");
    if (before === revision && !submitting) {
      csi = next;
      renderCsi();
    }
  } catch {
    csiStatus.textContent = "Không tải được dữ liệu CSI.";
  } finally {
    setTimeout(refreshCsi, 250);
  }
}

async function refresh() {
  const before = revision;
  if (!submitting) {
    try {
      const next = await api("state");
      if (before === revision) {
        state = next;
        if (requestError === "Mất kết nối với HAR.") requestError = "";
      }
    } catch {
      if (before === revision) requestError = "Mất kết nối với HAR.";
    }
    render();
  }
  setTimeout(refresh, 1000);
}

render();
renderCsi();
refresh();
refreshCsi();
scanDevices();
