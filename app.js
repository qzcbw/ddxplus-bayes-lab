"use strict";

const model = window.DDX_MODEL;
if (!model) {
  document.querySelector("#model-error").hidden = false;
} else {
  start(model);
}

function start({ alpha, nTrain, labels, totals, features, positive, case: sample, test }) {
  const diseaseNames = {
    "Acute pulmonary edema": "急性肺水肿",
    "Anemia": "贫血",
    "Bronchiolitis": "细支气管炎",
    "Bronchitis": "支气管炎",
    "Bronchospasm / acute asthma exacerbation": "支气管痉挛 / 哮喘急性发作",
    "Guillain-Barré syndrome": "吉兰-巴雷综合征",
    "HIV (initial infection)": "HIV 初期感染",
    "Influenza": "流感",
    "Localized edema": "局部水肿",
    "Myasthenia gravis": "重症肌无力",
    "Panic attack": "惊恐发作",
    "Pneumonia": "肺炎",
    "Pulmonary embolism": "肺栓塞",
    "Pulmonary neoplasm": "肺部肿瘤",
    "URTI": "上呼吸道感染",
    "Viral pharyngitis": "病毒性咽炎",
  };
  const evidenceNames = {
    E_28: "重症肌无力家族史",
    E_38: "下颌疼痛或无力",
    E_52: "复视",
    E_63: "言语构音困难",
    E_65: "吞咽困难",
    E_66: "呼吸困难",
    E_84: "双侧肢体无力",
    E_90: "疲劳或压力使肌无力加重",
    E_91: "发热",
    E_123: "慢性阻塞性肺病史",
    E_172: "抬起眼睑困难",
    E_201: "咳嗽",
  };
  const evidenceName = key => evidenceNames[key] ?? features[key];
  const diseaseName = index => diseaseNames[labels[index]] ?? labels[index];
  const number = new Intl.NumberFormat("zh-CN");
  const pct = p => {
    if (p > 0.999999) return ">99.9999%";
    if (p > 0 && p < 0.000001) return "<0.0001%";
    return (100 * p).toFixed(p < 0.001 ? 4 : 2) + "%";
  };
  const $ = selector => document.querySelector(selector);
  const stages = {
    prior: [],
    initial: sample.sequence.slice(0, 1),
    second: sample.sequence.slice(0, 2),
    all: sample.sequence,
  };
  const stageButtons = [...document.querySelectorAll("[data-stage]")];
  const prior = totals.map(count => (count + alpha) / (nTrain + alpha * labels.length));
  const logPrior = prior.map(Math.log);
  let observations = new Map();
  let editable = [...sample.sequence];
  let showAll = false;

  function append(parent, name, content, className) {
    const child = document.createElement(name);
    if (content !== undefined) child.textContent = content;
    if (className) child.className = className;
    parent.append(child);
    return child;
  }

  function likelihood(key, value, disease) {
    const p = (positive[key][disease] + alpha) / (totals[disease] + 2 * alpha);
    return value === 1 ? p : 1 - p;
  }

  function infer() {
    // Eliminate hidden leaves analytically: each missing CPT sums to 1.
    const scores = logPrior.map((logPriorValue, disease) => {
      let score = logPriorValue;
      for (const [key, value] of observations) score += Math.log(likelihood(key, value, disease));
      return score;
    });
    const peak = Math.max(...scores);
    const weights = scores.map(score => Math.exp(score - peak));
    const sum = weights.reduce((total, weight) => total + weight, 0);
    const order = labels.map((_, index) => index).sort((i, j) => scores[j] - scores[i]);
    return { scores, order, posterior: weights.map(weight => weight / sum), logZ: peak + Math.log(sum) };
  }

  function renderEvidence() {
    const list = $("#evidence-list");
    list.replaceChildren();
    for (const key of editable) {
      const row = append(list, "div", undefined, "evidence-row");
      const label = append(row, "label", evidenceName(key));
      label.htmlFor = "state-" + key;
      append(label, "small", key);
      const select = append(row, "select");
      select.id = label.htmlFor;
      for (const [value, title] of [["", "未观测"], ["1", "是"], ["0", "否"]]) {
        append(select, "option", title).value = value;
      }
      select.value = String(observations.get(key) ?? "");
      select.dataset.value = select.value;
      select.addEventListener("change", () => {
        select.dataset.value = select.value;
        if (select.value === "") observations.delete(key);
        else observations.set(key, Number(select.value));
        renderResults();
      });
    }
  }

  function renderResults() {
    const { scores, order, posterior, logZ } = infer();
    const hidden = Object.keys(features).length - observations.size;
    $("#model-status").textContent = `已观测 ${observations.size} 项 · 消去 ${hidden} 项未观测证据`;
    for (const button of stageButtons) {
      const keys = stages[button.dataset.stage];
      button.setAttribute("aria-pressed", keys.length === observations.size && keys.every(key => observations.get(key) === 1));
    }

    const ranking = $("#ranking");
    ranking.replaceChildren();
    const displayed = showAll ? order : order.slice(0, 5);
    for (const [rank, index] of displayed.entries()) {
      const row = append(ranking, "li");
      append(row, "span", rank + 1, "rank");
      const name = append(row, "span", diseaseName(index), "disease");
      if (labels[index] !== diseaseName(index)) append(name, "small", labels[index]);
      append(row, "span", pct(posterior[index]), "probability");
      const track = append(row, "div", undefined, "track");
      track.setAttribute("aria-hidden", "true");
      append(track, "div", undefined, "fill").style.width = 100 * posterior[index] + "%";
      const marker = append(track, "div", undefined, "marker");
      marker.style.left = 100 * prior[index] + "%";
      marker.title = "先验 " + pct(prior[index]);
    }

    const last = Array.from(observations).at(-1);
    $("#trace-info").textContent = `未观测项对 0 与 1 求和，因子权重为 1。归一化分母 Z = ${Math.exp(logZ).toExponential(6)}`;
    $("#trace-conditional").textContent = last ? `${evidenceName(last[0])}＝${last[1] ? "是" : "否"}的似然` : "观测似然";
    const rows = $("#trace-rows");
    rows.replaceChildren();
    const traceLabels = new Set([...order.slice(0, 3), sample.label]);
    for (const index of traceLabels) {
      const row = append(rows, "tr");
      append(row, "td", diseaseName(index));
      append(row, "td", number.format(totals[index]));
      append(row, "td", pct(prior[index]));
      append(row, "td", last ? pct(likelihood(...last, index)) : "—");
      append(row, "td", Math.exp(scores[index]).toExponential(6));
    }
  }

  function preset(stage) {
    observations = new Map(stages[stage].map(key => [key, 1]));
    editable = [...sample.sequence];
    $("#search").value = "";
    $("#input-message").textContent = "";
    renderEvidence();
    renderResults();
  }

  $("#n-train").textContent = number.format(nTrain);
  $("#n-labels").textContent = labels.length;
  $("#n-features").textContent = Object.keys(features).length;
  $("#case-meta").textContent = `test.csv 第 ${sample.row} 条 · ${sample.age} 岁 · ${sample.sex === "F" ? "女" : "男"} · 合成病例`;
  $("#case-label").textContent = `${diseaseName(sample.label)}（${labels[sample.label]}）。标签仅用于核对。`;
  $("#test-notes").textContent = `完整留出集共 ${number.format(test.n)} 条。Top-k 表示原始疾病标签进入模型前 k 名的比例。`;
  for (const [stage, caption] of [["initial", "仅首条二元证据"], ["all", "全部已记录的二元阳性证据"]]) {
    const row = append($("#metrics"), "tr");
    append(row, "td", caption);
    for (const count of test.correct[stage]) {
      append(row, "td", `${pct(count / test.n)}（${number.format(count)} 条）`);
    }
  }

  const suggestions = new Map();
  for (const key of Object.keys(features)) {
    const item = `${key}　${evidenceName(key)}`;
    append($("#feature-options"), "option").value = item;
    suggestions.set(item, key);
  }
  $("#add-evidence").addEventListener("submit", event => {
    event.preventDefault();
    const search = $("#search");
    const value = search.value.trim();
    const key = suggestions.get(value) ?? value.toUpperCase();
    const message = $("#input-message");
    if (!Object.hasOwn(features, key)) {
      message.textContent = "请选择建议项，或输入完整的二元证据编号。";
      return;
    }
    if (!editable.includes(key)) editable.push(key);
    observations.set(key, 1);
    search.value = "";
    message.textContent = "";
    renderEvidence();
    renderResults();
    $(`#state-${key}`).focus();
  });
  for (const button of stageButtons) button.addEventListener("click", () => preset(button.dataset.stage));
  $("#clear").addEventListener("click", () => preset("prior"));
  $("#toggle-ranking").addEventListener("click", event => {
    showAll = !showAll;
    event.currentTarget.setAttribute("aria-expanded", showAll);
    event.currentTarget.textContent = showAll ? "收起为前 5 类" : `查看全部 ${labels.length} 类`;
    renderResults();
  });
  preset("initial");
}
